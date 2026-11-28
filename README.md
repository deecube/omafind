# omafind

**Spotlight, AI Web Search, and On-Screen Context for [Omarchy Linux](https://omarchy.org/)** — powered by [Vicinae](https://vicinae.com/), styled to match Omarchy's sharp design language, and synced automatically with `omarchy theme set` and `omarchy font set`.

---

## Features

* **Unified Spotlight + AI Web Search (`SUPER + SPACE`):**
  * Instant app/file/clipboard/calculator launcher (Vicinae) with Omarchy's `0px` sharp corners, `2px` accent borders, `0.95` surface opacity, and active Omarchy font.
  * Root fallback searches the web with **Tavily** and streams a cited Markdown answer right inside a full-width Siri-style `<Detail>` panel via Vicinae AI (**Antigravity**, **Groq**, **OpenAI**, **Ollama**, etc.) or a direct Groq key.
  * Multi-turn follow-up conversations, 3-column `<Grid>` image gallery (`Ctrl + I`), source snippets (`Ctrl + S`), and persistent local chat history (`AI Search History` / `Ctrl + H`).
* **On-Demand Screen Context (`SUPER + ALT + A` → `Ask Screen`):**
  * Captures active Hyprland window info, primary selection / clipboard, and in-memory window OCR (`grim` → `tesseract`) *only* when triggered — zero background recording and no temp screenshots saved to disk.
  * **Privacy gates:** Automatically blocks capture on password managers (`1password`, `bitwarden`, `keepassxc`), polkit/pinentry prompts, and private/incognito browsers, and redacts API keys/tokens before any prompt leaves the machine.
* **Dynamic Omarchy Sync & CLI (`omafind`):**
  * Automatically re-themes Vicinae on `omarchy theme set` and updates fonts on `omarchy font set`.
  * `omafind doctor` verifies `vicinae.service`, extension commands, AI models, hooks, context tools, and Hyprland bindings.

---

## Quick Install (One Command)

```bash
git clone https://github.com/deecube/omafind.git
cd omafind
./install.sh
```

Or run the CLI directly:

```bash
./bin/omafind install
```

### Options

* `--dry-run` — Preview every action without modifying files or packages.
* `--keep-shortcuts` — Keep existing `SUPER + SPACE`, `SUPER + ALT + SPACE`, and `SUPER + CTRL + A` Hyprland bindings untouched.
* `--skip-extension` — Skip building `extension/` locally (e.g. if installing **AI Web Search** from the Vicinae Store).

---

## Post-Install Setup

1. Press **`SUPER + SPACE`** → **`Ctrl + ,`** → **Extensions** → **AI Web Search** and enter your **Tavily API Key** (`tvly-...`).
2. Under **AI** in Vicinae Settings, add your model provider (e.g. **Antigravity**, **Groq**, **OpenAI**, or **Ollama**), or paste a **Groq API Key** (`gsk_...`) directly in the extension preferences.
3. Run diagnostics anytime:
   ```bash
   omafind doctor
   ```

---

## Shortcuts & Commands

| Shortcut / Command | Action |
| :--- | :--- |
| `SUPER + SPACE` | Launch Vicinae / Spotlight & AI Web Search fallback |
| `SUPER + ALT + A` | **Ask Screen** (captures active window, terminal/browser context, selection, clipboard & OCR) |
| `SUPER + ALT + SPACE` | Open the Omarchy system menu |
| `omafind doctor` | Verify service, extension, AI models, hooks, and tools |
| `omafind update` | Rebuild extension, re-render theme, restart Vicinae |
| `omafind context --json` | Inspect captured on-demand context payload |
| `omafind uninstall` | Cleanly remove hooks, template, bindings, and reset theme |

Inside `AI Web Search` / `Ask Screen`:
* `Enter` — Ask a follow-up question
* `Ctrl + I` — Browse images (`<Grid>`)
* `Ctrl + S` — Browse full source snippets
* `Ctrl + H` — Browse/resume/delete saved chat history
* `Ctrl + R` — Regenerate answer
* `Ctrl + N` — Start a new search

---

## Architecture

```text
omafind/
├── bin/omafind              # CLI: install, update, doctor, context, ask-screen, uninstall
├── extension/               # Vicinae TypeScript extension (ask, history, screen)
├── integration/             # Hyprland bindings, themed/vicinae.toml.tpl, theme/font hooks
├── scripts/export-store.sh  # Exports extension/ cleanly to vicinaehq/extensions
└── PKGBUILD                 # Arch/AUR packaging definition
```

---

## Uninstall

```bash
omafind uninstall   # or ./uninstall.sh
```

Cleanly removes the managed Hyprland bindings block, `theme-set` and `font-set` hooks, theme template, and CLI symlink, and resets Vicinae's theme back to `vicinae-dark` / `vicinae-light` while keeping your personal API settings and chat history intact.
