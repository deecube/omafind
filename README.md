# omafind

Brings a macOS Spotlight / Siri AI experience to [Omarchy Linux](https://omarchy.org/) using [Vicinae](https://vicinae.com/), styled to match Omarchy's sharp design language and synced dynamically with `omarchy theme set`.

## What This Sets Up

- **Vicinae (`vicinae-bin`):** Installed from AUR and managed as a `systemd --user` service (`vicinae.service`).
- **Omarchy UI alignment:**
  - `0px` sharp corners (`rounding: 0`), `2px` accent border (`border_width: 2`), `shadow_size: 0`
  - `opacity: 0.95`, `material: "none"`, `blur: false`
  - Uses your active Omarchy font (`omarchy font current`, defaulting to `JetBrainsMono Nerd Font`)
- **Dynamic theme syncing:** Installs `themed/vicinae.toml.tpl` into `~/.config/omarchy/themed/` plus a `theme-set` hook (`20-vicinae-sync`) so Vicinae automatically updates whenever you run `omarchy theme set <theme>`.
- **Hyprland shortcuts** (`~/.config/hypr/bindings.lua`):
  - `SUPER + SPACE` → Vicinae (`vicinae toggle`)
  - `SUPER + ALT + SPACE` → Omarchy menu (`{ menu = "root" }`)
- **AI Web Search fallback:** Configures `@deecube/ai-web-search:ask` as the primary fallback in `~/.config/vicinae/settings.json` (paired with the [AI Web Search](https://github.com/deecube/vicinae-ai-search) extension).

## Quick Install

```bash
git clone https://github.com/deecube/omafind.git
cd omafind
./install.sh
```

### Options

- `--dry-run` — Print planned actions without modifying any files or packages.
- `--keep-shortcuts` — Keep your existing `SUPER + SPACE` and `SUPER + ALT + SPACE` Hyprland bindings untouched.
- `--skip-extension` — Skip building/checking for the local `vicinae-ai-search` extension (e.g. if you installed **AI Web Search** from the Vicinae Store).

## Post-Install Setup

1. Install **AI Web Search** from the Vicinae Store (or clone and build `vicinae-ai-search` right next to this repo before running `./install.sh`).
2. Press `SUPER + SPACE` → `Ctrl + ,` → **Extensions** → **AI Web Search** and set your **Tavily API Key**.
3. Configure your LLM under **AI** in Vicinae Settings (e.g. **Antigravity**, **Groq**, **OpenAI**, or **Ollama**), or set a **Groq API Key** directly in **AI Web Search** preferences.

## Uninstall

```bash
./uninstall.sh
```

Removes the Hyprland binding block, the `theme-set` hook, and the Omarchy theme template while leaving your personal Vicinae data and chat history intact.
