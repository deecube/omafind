//! TLS connection setup and IMAP authentication.

use async_imap::Session;
use futures::TryStreamExt;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::vault::EmailCredentials;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use std::sync::Arc;
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;

pub(crate) type ImapSession = Session<TlsStream<TcpStream>>;

fn build_tls_connector() -> TlsConnector {
    let mut root_store = RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let cfg = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();
    TlsConnector::from(Arc::new(cfg))
}

pub(crate) async fn connect_imap_session(
    host: &str,
    port: u16,
    username: &str,
    password: &str,
) -> Result<ImapSession, String> {
    if host.trim().is_empty() {
        return Err("IMAP host is not configured.".into());
    }
    let host_trim = host.trim();
    let tcp = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        TcpStream::connect((host_trim, port)),
    )
    .await
    .map_err(|_| format!("Timed out connecting to IMAP server {host_trim}:{port}"))?
    .map_err(|e| format!("Failed connecting to IMAP server {host_trim}:{port}: {e}"))?;

    let server_name = ServerName::try_from(host_trim.to_string())
        .map_err(|_| format!("Invalid IMAP hostname '{host}'"))?;
    let tls = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        build_tls_connector().connect(server_name, tcp),
    )
    .await
    .map_err(|_| "IMAP TLS handshake timed out".to_string())?
    .map_err(|e| format!("IMAP TLS handshake failed: {e}"))?;

    let mut client = async_imap::Client::new(tls);
    let _greeting = tokio::time::timeout(std::time::Duration::from_secs(15), client.read_response())
        .await
        .map_err(|_| "Timed out waiting for IMAP greeting".to_string())?
        .transpose()
        .map_err(|e| format!("Failed reading IMAP greeting: {e}"))?
        .ok_or_else(|| "IMAP server closed connection before greeting".to_string())?;

    tokio::time::timeout(
        std::time::Duration::from_secs(20),
        client.login(username.trim(), password),
    )
    .await
    .map_err(|_| "IMAP login timed out".to_string())?
    .map_err(|(e, _)| format!("IMAP login failed: {e}"))
}

pub async fn verify_imap_login(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
) -> Result<Vec<String>, String> {
    let mut session = connect_imap_session(
        &cfg.imap_host,
        cfg.imap_port,
        cfg.imap_username(),
        &creds.imap_password,
    )
    .await?;

    let folders_stream = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        session.list(None, Some("*")),
    )
    .await
    .map_err(|_| "IMAP LIST timed out".to_string())?
    .map_err(|e| format!("IMAP LIST failed: {e}"))?;
    let folders: Vec<_> = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        folders_stream.try_collect(),
    )
    .await
    .map_err(|_| "IMAP LIST stream timed out".to_string())?
    .map_err(|e| format!("IMAP LIST stream failed: {e}"))?;
    let names: Vec<String> = folders
        .into_iter()
        .map(|f| f.name().to_string())
        .take(12)
        .collect();
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), session.logout()).await;
    Ok(names)
}
