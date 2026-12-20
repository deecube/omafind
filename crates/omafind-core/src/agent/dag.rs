//! Concurrent wave DAG executor for structured zero-PII cloud/local query plans.

use crate::ai::{build_web_deidentify_clues, search_tavily, WebSource};
use crate::config::OmafindConfig;
use crate::db::{DocumentHit, MessageHit};
use crate::ipc::{DaemonRequest, DaemonResponse};
use crate::planner::{ExecutionPlan, PlanStep, PlanTool};
use crate::redact::redact_secrets;
use crate::vault::AiCredentials;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;
use tokio::task::JoinSet;

use super::context::normalize_doc_body_for_llm;
use super::memory::hydrate_thread_into_hit;
use super::tools::{
    exec_search_contacts, run_mail_triage_query, search_documents_with_recovery,
    search_messages_with_recovery,
};
use super::types::{ipc_call_resilient, truncate_chars, AgentEvent, PlanStepStatus};

#[derive(Default)]
pub(crate) struct DagExecutionOutput {
    pub docs: Vec<DocumentHit>,
    pub messages: Vec<MessageHit>,
    pub web_sources: Vec<WebSource>,
    pub web_images: Vec<String>,
    pub extra_evidence: Vec<String>,
    pub hydrated_threads: Vec<String>,
    pub hydrated_docs: Vec<String>,
    pub attempted_web: bool,
}

#[derive(Clone, Default)]
struct DagStepRecord {
    top_thread_id: Option<String>,
    top_path: Option<String>,
    /// Matched chunk `start_line` for `top_path` (and sibling paths) so `ReadDocument` can jump
    /// directly to the relevant section instead of always reading line 1 frontmatter.
    path_start_lines: HashMap<String, usize>,
    clues: Vec<String>,
}

#[derive(Default)]
struct DagStepOutcome {
    step_id: String,
    summary: String,
    elapsed_ms: u64,
    ok: bool,
    record: DagStepRecord,
    docs: Vec<DocumentHit>,
    messages: Vec<MessageHit>,
    web_sources: Vec<WebSource>,
    web_images: Vec<String>,
    extra_evidence: Option<String>,
    hydrated_thread_id: Option<String>,
    hydrated_doc_path: Option<String>,
}

fn resolve_dag_string(
    raw: &str,
    records: &HashMap<String, DagStepRecord>,
    fallback_thread_id: Option<&str>,
    fallback_path: Option<&str>,
) -> Option<String> {
    let mut out = raw.to_string();
    let mut changed_missing = false;

    for (sid, rec) in records {
        let tid_ref = format!("${sid}.top_thread_id");
        if out.contains(&tid_ref) {
            if let Some(ref tid) = rec.top_thread_id {
                out = out.replace(&tid_ref, tid);
            } else if let Some(fb) = fallback_thread_id {
                out = out.replace(&tid_ref, fb);
            } else {
                changed_missing = true;
            }
        }
        let path_ref = format!("${sid}.top_path");
        if out.contains(&path_ref) {
            if let Some(ref p) = rec.top_path {
                out = out.replace(&path_ref, p);
            } else if let Some(fb) = fallback_path {
                out = out.replace(&path_ref, fb);
            } else {
                changed_missing = true;
            }
        }
        let deid_ref = format!("${sid}.deidentified_query");
        if out.contains(&deid_ref) {
            out = out.replace(&deid_ref, "").trim().to_string();
        }
    }

    if changed_missing
        || out.contains(".top_thread_id")
        || out.contains(".top_path")
        || out.contains(".deidentified_query")
    {
        return None;
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
async fn run_single_dag_step(
    step: PlanStep,
    original_query: String,
    own_email: String,
    tavily_key: Option<String>,
    web_max_results: usize,
    allow_web: bool,
    wants_images: bool,
    records: HashMap<String, DagStepRecord>,
    fallback_thread_id: Option<String>,
    fallback_path: Option<String>,
    base_clues: Vec<String>,
) -> DagStepOutcome {
    let t0 = Instant::now();
    let empty_out = |summary: &str, ok: bool| DagStepOutcome {
        step_id: step.id.clone(),
        summary: summary.to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        ok,
        ..Default::default()
    };

    match step.tool {
        PlanTool::SearchMessages => {
            let q = step
                .args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let sender = step
                .args
                .get("sender")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"));
            let connector = step
                .args
                .get("connector")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| matches!(*s, "email" | "whatsapp"));
            let limit = step
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .clamp(1, 8) as usize;

            let hits = match search_messages_with_recovery(
                q,
                sender,
                connector,
                limit,
                &original_query,
            )
            .await
            {
                Ok(h) => h,
                Err(err) => return empty_out(&truncate_chars(&err, 48), false),
            };
            let count = hits.len();
            let top_thread_id = hits.first().map(|m| m.thread_id.clone());
            let clues = build_web_deidentify_clues(&[], &hits);
            DagStepOutcome {
                step_id: step.id,
                summary: format!("{count} message(s)"),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ok: true,
                record: DagStepRecord {
                    top_thread_id,
                    top_path: None,
                    clues,
                    ..Default::default()
                },
                messages: hits,
                ..Default::default()
            }
        }
        PlanTool::GetThread => {
            let raw_tid = step
                .args
                .get("thread_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let Some(thread_id) = resolve_dag_string(
                raw_tid,
                &records,
                fallback_thread_id.as_deref(),
                fallback_path.as_deref(),
            )
            .filter(|s| !s.is_empty()) else {
                return empty_out("no thread to hydrate", true);
            };
            let max_messages = step
                .args
                .get("max_messages")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 10) as usize;
            match ipc_call_resilient(&DaemonRequest::GetThread {
                thread_id: thread_id.clone(),
                allow_private: true,
                max_messages,
            })
            .await
            {
                Ok(DaemonResponse::ThreadMessages {
                    messages: thread, ..
                }) if !thread.is_empty() => {
                    let latest = thread.last().unwrap();
                    let mut synth_hit = MessageHit {
                        id: latest.id.clone(),
                        connector: latest.connector.clone(),
                        chat_or_folder: latest.chat_or_folder.clone(),
                        thread_id: thread_id.clone(),
                        sender: latest.sender.clone(),
                        subject: latest.subject.clone(),
                        sent_at: latest.sent_at,
                        sensitivity: latest.sensitivity.clone(),
                        snippet: latest.body_text.clone(),
                        attachments: latest.attachments.clone(),
                        score: 100.0,
                        archived: latest.archived,
                        mail_category: String::new(),
                    };
                    hydrate_thread_into_hit(&mut synth_hit, &thread, &own_email);
                    let clues = build_web_deidentify_clues(&[], std::slice::from_ref(&synth_hit));
                    DagStepOutcome {
                        step_id: step.id,
                        summary: format!("{} msg hydrated", thread.len()),
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ok: true,
                        record: DagStepRecord {
                            top_thread_id: Some(thread_id.clone()),
                            top_path: None,
                            clues,
                            ..Default::default()
                        },
                        messages: vec![synth_hit],
                        hydrated_thread_id: Some(thread_id),
                        ..Default::default()
                    }
                }
                _ => empty_out("thread unavailable", false),
            }
        }
        PlanTool::SearchDocuments => {
            let q = step
                .args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let path_prefix = step
                .args
                .get("path_prefix")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"));
            let limit = step
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .clamp(1, 8) as usize;

            let hits = search_documents_with_recovery(q, path_prefix, true, limit)
                .await
                .unwrap_or_default();
            let count = hits.len();
            let top_path = hits.first().map(|d| d.path.clone());
            let mut path_start_lines = HashMap::new();
            for d in &hits {
                path_start_lines
                    .entry(d.path.clone())
                    .or_insert(d.start_line.max(1));
            }
            let clues = build_web_deidentify_clues(&hits, &[]);
            DagStepOutcome {
                step_id: step.id,
                summary: format!("{count} doc(s)"),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ok: true,
                record: DagStepRecord {
                    top_thread_id: None,
                    top_path,
                    path_start_lines,
                    clues,
                },
                docs: hits,
                ..Default::default()
            }
        }
        PlanTool::ReadDocument => {
            let raw_path = step
                .args
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let Some(path) = resolve_dag_string(
                raw_path,
                &records,
                fallback_thread_id.as_deref(),
                fallback_path.as_deref(),
            )
            .filter(|s| !s.is_empty()) else {
                return empty_out("no file to read", true);
            };
            let explicit_start = step
                .args
                .get("start_line")
                .and_then(Value::as_u64)
                .map(|n| n.max(1) as usize);
            let matched_start = records
                .values()
                .find_map(|rec| rec.path_start_lines.get(&path).copied())
                .filter(|&line| line > 1);
            let start_line = match (explicit_start, matched_start) {
                (Some(s), _) if s > 1 => Some(s),
                (_, Some(m)) => Some(m.saturating_sub(4).max(1)),
                (other, None) => other,
            };
            match ipc_call_resilient(&DaemonRequest::ReadDocument {
                path: path.clone(),
                start_line,
                max_chars: Some(3200),
                allow_private: true,
                wrap_untrusted: false,
            })
            .await
            {
                Ok(DaemonResponse::DocumentContent(doc)) => {
                    let normalized = normalize_doc_body_for_llm(&doc.source_type, &doc.content);
                    let excerpt = truncate_chars(&normalized, 2600);
                    let hit = DocumentHit {
                        path: doc.path.clone(),
                        title: std::path::Path::new(&doc.path)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&doc.path)
                            .to_string(),
                        source_type: doc.source_type,
                        sensitivity: doc.sensitivity,
                        start_line: doc.start_line,
                        end_line: doc.end_line,
                        snippet: excerpt,
                        score: 98.0,
                    };
                    let hydrated_path = doc.path.clone();
                    DagStepOutcome {
                        step_id: step.id,
                        summary: format!("L{}-{}", doc.start_line, doc.end_line),
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ok: true,
                        record: DagStepRecord {
                            top_thread_id: None,
                            top_path: Some(doc.path),
                            clues: Vec::new(),
                            ..Default::default()
                        },
                        docs: vec![hit],
                        hydrated_doc_path: Some(hydrated_path),
                        ..Default::default()
                    }
                }
                Ok(DaemonResponse::Error { message }) | Err(message) => {
                    empty_out(&truncate_chars(&message, 32), false)
                }
                _ => empty_out("read failed", false),
            }
        }
        PlanTool::SearchContacts => {
            let q = step
                .args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let res = exec_search_contacts(q, 4).await;
            let extra = (res.ok && !res.active_contacts.is_empty())
                .then(|| format!("[Step {} · Contacts]\n{}", step.id, res.observation));
            DagStepOutcome {
                step_id: step.id,
                summary: res.ui_summary,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ok: res.ok,
                extra_evidence: extra,
                ..Default::default()
            }
        }
        PlanTool::SearchWeb => {
            if !allow_web {
                return empty_out("local-only (skipped)", true);
            }
            let Some(ref key) = tavily_key else {
                return empty_out("no web key", false);
            };
            let raw_q = step
                .args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let uses_local_ref =
                raw_q.contains(".deidentified_query") || !step.depends_on.is_empty();
            let resolved_q = resolve_dag_string(
                raw_q,
                &records,
                fallback_thread_id.as_deref(),
                fallback_path.as_deref(),
            )
            .unwrap_or_else(|| raw_q.to_string());

            let mut all_clues = base_clues;
            for dep in &step.depends_on {
                if let Some(rec) = records.get(dep) {
                    all_clues.extend(rec.clues.iter().cloned());
                }
            }
            let deid_input = if uses_local_ref && !original_query.trim().is_empty() {
                if resolved_q.trim().is_empty() {
                    original_query.clone()
                } else {
                    format!("{original_query} {resolved_q}")
                }
            } else {
                resolved_q.clone()
            };
            // Fail-closed PII guard: if this web query depends on private local clues or refs,
            // NEVER fall back to sending raw text to Tavily when de-identification fails.
            let has_private_context = uses_local_ref || !all_clues.is_empty();
            let public_q = match ipc_call_resilient(&DaemonRequest::DeidentifyForWeb {
                query: deid_input,
                snippets: all_clues.clone(),
            })
            .await
            {
                Ok(DaemonResponse::DeidentifiedQuery { public_query })
                    if !public_query.trim().is_empty() =>
                {
                    public_query
                }
                _ if has_private_context => {
                    return empty_out("de-identification blocked", false);
                }
                _ => redact_secrets(&resolved_q),
            };
            if public_q.trim().is_empty() {
                return empty_out("empty public query", false);
            }
            match search_tavily(key, &public_q, web_max_results, wants_images).await {
                Ok(mut res) => {
                    let is_staging_url = |u: &str| {
                        let l = u.to_ascii_lowercase();
                        l.contains("-preview.")
                            || l.contains("s3-hosting-tf-development")
                            || l.contains("staging.")
                    };
                    let quality_hits = res
                        .sources
                        .iter()
                        .filter(|s| !is_staging_url(&s.url))
                        .count();
                    if quality_hits <= 1 {
                        let short: Vec<&str> = public_q.split_whitespace().take(5).collect();
                        let broadened = short.join(" ");
                        let broadened =
                            (broadened != public_q && !broadened.is_empty()).then_some(broadened);
                        if let Some(bq) = broadened {
                            if let Ok(extra) =
                                search_tavily(key, &bq, web_max_results, wants_images).await
                            {
                                for src in extra.sources {
                                    if !res.sources.iter().any(|e| e.url == src.url) {
                                        res.sources.push(src);
                                    }
                                }
                                for img_u in extra.images {
                                    if res.images.len() < 4 && !res.images.contains(&img_u) {
                                        res.images.push(img_u);
                                    }
                                }
                            }
                        }
                    }
                    if res.sources.iter().any(|s| !is_staging_url(&s.url)) {
                        res.sources.retain(|s| !is_staging_url(&s.url));
                    }
                    res.sources.truncate(web_max_results.clamp(1, 8));
                    let count = res.sources.len();
                    let img_cnt = res.images.len();
                    let summary = if img_cnt > 0 {
                        format!("{count} web · {img_cnt} img")
                    } else {
                        format!("{count} web result(s)")
                    };
                    DagStepOutcome {
                        step_id: step.id,
                        summary,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ok: true,
                        web_sources: res.sources,
                        web_images: res.images,
                        ..Default::default()
                    }
                }
                Err(e) => empty_out(&format!("web err: {}", truncate_chars(&e, 24)), false),
            }
        }
        PlanTool::MailTriage => {
            let mode = step
                .args
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("digest");
            let default_days = if mode == "await_reply" { 30 } else { 7 };
            let since_days = step
                .args
                .get("since_days")
                .and_then(Value::as_u64)
                .unwrap_or(default_days)
                .clamp(1, 365) as u32;
            let limit = step
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .clamp(1, 12) as usize;
            match run_mail_triage_query(mode, since_days, limit).await {
                Ok((text, summary, hits)) => DagStepOutcome {
                    step_id: step.id.clone(),
                    summary,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    ok: true,
                    messages: hits,
                    extra_evidence: Some(format!(
                        "[Step {} · Mail Triage ({mode})]\n{text}",
                        step.id
                    )),
                    ..Default::default()
                },
                Err(e) => empty_out(&format!("triage err: {}", truncate_chars(&e, 24)), false),
            }
        }
    }
}

/// Executes a validated `ExecutionPlan` DAG in concurrent async waves (independent steps run in
/// parallel via `tokio::task::JoinSet`; dependent steps wait for prerequisites and resolve `$sN.*` bindings).
/// Round-robin interleaves web source lists across parallel `search_web` steps while deduplicating
/// by URL, guaranteeing that every web step contributes top-ranked results to synthesis prompts.
pub fn interleave_web_buckets(buckets: &[Vec<WebSource>]) -> Vec<WebSource> {
    let mut out: Vec<WebSource> = Vec::new();
    let max_bucket = buckets.iter().map(Vec::len).max().unwrap_or(0);
    for rank in 0..max_bucket {
        for bucket in buckets {
            if let Some(w) = bucket.get(rank) {
                if !out.iter().any(|e| e.url == w.url) {
                    out.push(w.clone());
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_plan_dag<F>(
    plan: &ExecutionPlan,
    original_query: &str,
    cfg: &OmafindConfig,
    ai_creds: &AiCredentials,
    allow_web: bool,
    wants_images: bool,
    initial_docs: &[DocumentHit],
    initial_messages: &[MessageHit],
    initial_web_sources: &[WebSource],
    on_event: &mut F,
) -> DagExecutionOutput
where
    F: FnMut(AgentEvent) + Send,
{
    let mut output = DagExecutionOutput::default();
    if plan.steps.is_empty() {
        return output;
    }

    let mut records: HashMap<String, DagStepRecord> = HashMap::new();
    let mut pending: Vec<PlanStep> = plan.steps.clone();
    let mut fallback_thread_id = initial_messages.first().map(|m| m.thread_id.clone());
    let mut fallback_path = initial_docs.first().map(|d| d.path.clone());
    let mut running_clues = build_web_deidentify_clues(initial_docs, initial_messages);
    let has_pre_web = !initial_web_sources.is_empty();

    for _wave in 0..6 {
        if pending.is_empty() {
            break;
        }
        let mut ready = Vec::new();
        let mut deferred = Vec::new();
        for s in pending.drain(..) {
            if s.depends_on.iter().all(|dep| records.contains_key(dep)) {
                ready.push(s);
            } else {
                deferred.push(s);
            }
        }
        pending = deferred;
        if ready.is_empty() {
            break;
        }

        let mut running_steps: HashMap<String, Instant> = HashMap::new();
        let mut join_set = JoinSet::new();
        for step in ready {
            if step.tool == PlanTool::SearchWeb && has_pre_web {
                on_event(AgentEvent::PlanStepUpdated {
                    step_id: step.id.clone(),
                    status: PlanStepStatus::Skipped,
                    summary: Some("already fetched".into()),
                    elapsed_ms: Some(0),
                });
                records.insert(step.id.clone(), DagStepRecord::default());
                continue;
            }
            if step.tool == PlanTool::SearchWeb {
                output.attempted_web = true;
            }
            running_steps.insert(step.id.clone(), Instant::now());
            on_event(AgentEvent::PlanStepUpdated {
                step_id: step.id.clone(),
                status: PlanStepStatus::Running,
                summary: None,
                elapsed_ms: None,
            });

            let orig_q = original_query.to_string();
            let own_email = cfg.connectors.own_emails_csv();
            let tavily_key = ai_creds.tavily_api_key.clone();
            let web_max = cfg.ai.web_search_max_results;
            let rec_snap = records.clone();
            let fb_tid = fallback_thread_id.clone();
            let fb_path = fallback_path.clone();
            let clues_snap = running_clues.clone();

            let step_id_timeout = step.id.clone();
            let step_timeout = if step.tool == PlanTool::SearchWeb {
                // Allow enough headroom for `DeidentifyForWeb` + up to 2 Tavily calls.
                std::time::Duration::from_secs(45)
            } else {
                std::time::Duration::from_secs(18)
            };
            join_set.spawn(async move {
                let t0 = Instant::now();
                match tokio::time::timeout(
                    step_timeout,
                    run_single_dag_step(
                        step,
                        orig_q,
                        own_email,
                        tavily_key,
                        web_max,
                        allow_web,
                        wants_images,
                        rec_snap,
                        fb_tid,
                        fb_path,
                        clues_snap,
                    ),
                )
                .await
                {
                    Ok(out) => out,
                    Err(_) => DagStepOutcome {
                        step_id: step_id_timeout,
                        summary: "timed out".into(),
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ok: false,
                        ..Default::default()
                    },
                }
            });
        }

        let mut wave_results: Vec<DagStepOutcome> = Vec::new();
        while let Some(joined) = join_set.join_next().await {
            if let Ok(res) = joined {
                running_steps.remove(&res.step_id);
                wave_results.push(res);
            }
        }
        // Any task that panicked/aborted still gets a terminal Failed event + empty record so UI
        // plan cards never spin forever and dependent waves don't deadlock.
        for (step_id, started) in running_steps {
            on_event(AgentEvent::PlanStepUpdated {
                step_id: step_id.clone(),
                status: PlanStepStatus::Failed,
                summary: Some("step aborted".into()),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
            });
            records.insert(step_id, DagStepRecord::default());
        }
        // Sort deterministically by step_id so wave merges are reproducible across runs.
        wave_results.sort_by(|a, b| a.step_id.cmp(&b.step_id));
        let mut wave_web_buckets: Vec<Vec<WebSource>> = Vec::new();
        for res in wave_results {
            let is_skipped = res.summary.contains("skipped")
                || res.summary.starts_with("no thread")
                || res.summary.starts_with("no file");
            let status = if is_skipped {
                PlanStepStatus::Skipped
            } else if res.ok {
                PlanStepStatus::Completed
            } else {
                PlanStepStatus::Failed
            };
            on_event(AgentEvent::PlanStepUpdated {
                step_id: res.step_id.clone(),
                status,
                summary: Some(res.summary),
                elapsed_ms: Some(res.elapsed_ms),
            });
            if fallback_thread_id.is_none() {
                fallback_thread_id = res.record.top_thread_id.clone();
            }
            if fallback_path.is_none() {
                fallback_path = res.record.top_path.clone();
            }
            running_clues.extend(res.record.clues.iter().cloned());
            records.insert(res.step_id, res.record);

            output.docs.extend(res.docs);
            output.messages.extend(res.messages);
            if !res.web_sources.is_empty() {
                wave_web_buckets.push(res.web_sources);
            }
            for img_u in res.web_images {
                if output.web_images.len() < 3 && !output.web_images.contains(&img_u) {
                    output.web_images.push(img_u);
                }
            }
            if let Some(ev) = res.extra_evidence {
                output.extra_evidence.push(ev);
            }
            if let Some(ht) = res.hydrated_thread_id {
                output.hydrated_threads.push(ht);
            }
            if let Some(hd) = res.hydrated_doc_path {
                output.hydrated_docs.push(hd);
            }
        }
        // Round-robin interleave web results across parallel `search_web` steps so downstream
        // synthesis always sees top results from EVERY web step (not only the first step).
        for w in interleave_web_buckets(&wave_web_buckets) {
            if !output.web_sources.iter().any(|e| e.url == w.url) {
                output.web_sources.push(w);
            }
        }
    }

    // Mark any leftover steps whose upstream panicked/failed cleanly as Skipped.
    for leftover in pending {
        on_event(AgentEvent::PlanStepUpdated {
            step_id: leftover.id,
            status: PlanStepStatus::Skipped,
            summary: Some("upstream step failed".into()),
            elapsed_ms: Some(0),
        });
    }

    // Axum-inspired External Goal-Holder + ESPA FusedSearch recovery gate:
    // deterministically verify that every explicitly named filename in the user's query was
    // retrieved AND hydrated; if any named file was missed or left unhydrated, fetch it in one
    // bounded parallel batch before local synthesis.
    let explicit_files = crate::planner::extract_explicit_filenames(original_query);
    if !explicit_files.is_empty() {
        let mut missing_files = Vec::new();
        for fname in explicit_files {
            let fl = fname.to_ascii_lowercase();
            let already_hydrated = output.hydrated_docs.iter().any(|p| {
                p.to_ascii_lowercase().ends_with(&fl)
                    || std::path::Path::new(p)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(&fname))
            });
            if !already_hydrated {
                missing_files.push(fname);
            }
        }
        if !missing_files.is_empty() {
            let mut rec_set = JoinSet::new();
            for fname in missing_files.into_iter().take(3) {
                let existing_match = output
                    .docs
                    .iter()
                    .find(|d| {
                        std::path::Path::new(&d.path)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.eq_ignore_ascii_case(&fname))
                    })
                    .map(|d| (d.path.clone(), d.start_line));
                rec_set.spawn(async move {
                    let target = if let Some(pair) = existing_match {
                        Some(pair)
                    } else {
                        let hits = search_documents_with_recovery(&fname, None, true, 3)
                            .await
                            .unwrap_or_default();
                        hits.into_iter()
                            .find(|d| {
                                std::path::Path::new(&d.path)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.eq_ignore_ascii_case(&fname))
                            })
                            .map(|d| (d.path, d.start_line))
                    };
                    let (path, start_line) = target?;
                    let read_start = Some(start_line.saturating_sub(4).max(1));
                    let resp = ipc_call_resilient(&DaemonRequest::ReadDocument {
                        path: path.clone(),
                        start_line: read_start,
                        max_chars: Some(3200),
                        allow_private: true,
                        wrap_untrusted: false,
                    })
                    .await
                    .ok()?;
                    let DaemonResponse::DocumentContent(doc) = resp else {
                        return None;
                    };
                    let normalized = normalize_doc_body_for_llm(&doc.source_type, &doc.content);
                    let excerpt = truncate_chars(&normalized, 2600);
                    let title = std::path::Path::new(&doc.path)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&doc.path)
                        .to_string();
                    Some(DocumentHit {
                        path: doc.path,
                        title,
                        source_type: doc.source_type,
                        sensitivity: doc.sensitivity,
                        start_line: doc.start_line,
                        end_line: doc.end_line,
                        snippet: excerpt,
                        score: 99.0,
                    })
                });
            }
            while let Some(Ok(Some(hit))) = rec_set.join_next().await {
                if !output.hydrated_docs.contains(&hit.path) {
                    output.hydrated_docs.push(hit.path.clone());
                }
                output.docs.insert(0, hit);
            }
        }
    }

    output
}
