#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=false
KEEP_SHORTCUTS=false
SKIP_EXTENSION=false

usage() {
  cat <<USAGE
Usage: $0 [options]

Install and configure Vicinae with Omarchy styling, theme sync, Hyprland bindings,
and AI Web Search integration.

Options:
  --dry-run         Show planned changes without modifying the system
  --keep-shortcuts  Do not modify ~/.config/hypr/bindings.lua
  --skip-extension  Skip building a sibling ../vicinae-ai-search checkout
  -h, --help        Show this help message
USAGE
}

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=true ;;
    --keep-shortcuts) KEEP_SHORTCUTS=true ;;
    --skip-extension) SKIP_EXTENSION=true ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

log() { printf '[omafind] %s\n' "$*"; }

run() {
  if $DRY_RUN; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing required command: $1" >&2
    exit 1
  }
}

require_cmd omarchy
require_cmd python3
require_cmd systemctl

# 1. Install Vicinae from AUR if missing
if pacman -Q vicinae >/dev/null 2>&1 || pacman -Q vicinae-bin >/dev/null 2>&1; then
  log "Vicinae is already installed."
else
  log "Installing vicinae-bin via omarchy pkg aur add..."
  run omarchy pkg aur add vicinae-bin
fi

# 2. Install Omarchy theme template and theme-set hook
THEMED_DIR="$HOME/.config/omarchy/themed"
log "Installing Omarchy theme template -> $THEMED_DIR/vicinae.toml.tpl"
run mkdir -p "$THEMED_DIR"
run cp -f "$ROOT_DIR/themed/vicinae.toml.tpl" "$THEMED_DIR/vicinae.toml.tpl"

log "Installing theme-set hook -> ~/.config/omarchy/hooks/theme-set.d/20-vicinae-sync"
run omarchy hook install theme-set "$ROOT_DIR/hooks/20-vicinae-sync"

# 3. Render current Omarchy theme immediately so Vicinae picks it up right away
COLORS_TOML="$HOME/.local/state/omarchy/current/theme/colors.toml"
STATE_THEME="$HOME/.local/state/omarchy/current/theme/vicinae.toml"
VICINAE_THEME="$HOME/.local/share/vicinae/themes/omarchy.toml"

if [[ -f $COLORS_TOML ]]; then
  log "Rendering active Omarchy theme for Vicinae..."
  if $DRY_RUN; then
    printf '[dry-run] render %s -> %s and %s\n' "$THEMED_DIR/vicinae.toml.tpl" "$STATE_THEME" "$VICINAE_THEME"
  else
    python3 - "$ROOT_DIR/themed/vicinae.toml.tpl" "$COLORS_TOML" "$STATE_THEME" "$VICINAE_THEME" <<'PY'
import pathlib, subprocess, sys

tpl_path, colors_path, state_out, vic_out = map(pathlib.Path, sys.argv[1:5])
out = subprocess.check_output(
    ["omarchy-theme-color", "--file", str(colors_path), "--all"], text=True
)
colors = {}
for line in out.splitlines():
    if "\t" in line:
        k, v = line.split("\t", 1)
        colors[k] = v

rendered = tpl_path.read_text()
for k, v in colors.items():
    rendered = rendered.replace("{{ " + k + " }}", v)

state_out.parent.mkdir(parents=True, exist_ok=True)
vic_out.parent.mkdir(parents=True, exist_ok=True)
state_out.write_text(rendered)
vic_out.write_text(rendered)
PY
  fi
fi

# 4. Merge Omarchy styling into ~/.config/vicinae/settings.json without clobbering providers/keys
VICINAE_SETTINGS="$HOME/.config/vicinae/settings.json"
ACTIVE_FONT="$(omarchy font current 2>/dev/null || echo 'JetBrainsMono Nerd Font')"
log "Merging Omarchy UI settings into $VICINAE_SETTINGS (font: $ACTIVE_FONT)..."

if $DRY_RUN; then
  printf '[dry-run] backup and merge %s into %s\n' "$ROOT_DIR/config/settings.omarchy.json" "$VICINAE_SETTINGS"
else
  mkdir -p "$(dirname "$VICINAE_SETTINGS")"
  if [[ -f $VICINAE_SETTINGS ]]; then
    cp -f "$VICINAE_SETTINGS" "${VICINAE_SETTINGS}.bak.$(date +%s)"
  fi

  python3 - "$VICINAE_SETTINGS" "$ROOT_DIR/config/settings.omarchy.json" "$ACTIVE_FONT" <<'PY'
import json, pathlib, re, sys

target_path = pathlib.Path(sys.argv[1])
overlay_path = pathlib.Path(sys.argv[2])
font_family = sys.argv[3].strip() or "JetBrainsMono Nerd Font"

def load_jsonc(path: pathlib.Path) -> dict:
    if not path.exists():
        return {}
    lines = []
    for line in path.read_text().splitlines():
        if re.match(r"^\s*//", line):
            continue
        lines.append(line)
    raw = "\n".join(lines).strip()
    return json.loads(raw) if raw else {}

def deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out

current = load_jsonc(target_path)
overlay = json.loads(overlay_path.read_text())
overlay.setdefault("font", {}).setdefault("normal", {})["family"] = font_family

existing_fallbacks = current.get("fallbacks")
if isinstance(existing_fallbacks, list) and existing_fallbacks:
    merged_fallbacks = list(existing_fallbacks)
    if "@deecube/ai-web-search:ask" not in merged_fallbacks:
        merged_fallbacks.insert(0, "@deecube/ai-web-search:ask")
    overlay["fallbacks"] = merged_fallbacks

merged = deep_merge(current, overlay)
merged.setdefault("$schema", "https://vicinae.com/schemas/config.json")
target_path.write_text(json.dumps(merged, indent=3) + "\n")
PY
fi

# 5. Enable and start Vicinae daemon
log "Enabling vicinae.service..."
run systemctl --user daemon-reload
run systemctl --user enable --now vicinae.service
if ! $DRY_RUN && command -v vicinae >/dev/null 2>&1; then
  vicinae theme set omarchy >/dev/null 2>&1 || true
fi

# 6. Build local sibling extension if present
if ! $SKIP_EXTENSION; then
  SIBLING_EXT="$(dirname "$ROOT_DIR")/vicinae-ai-search"
  if [[ -f "$SIBLING_EXT/package.json" ]]; then
    log "Building local AI Web Search extension from $SIBLING_EXT..."
    if $DRY_RUN; then
      printf '[dry-run] (cd %s && npm install && npm run build)\n' "$SIBLING_EXT"
    else
      (cd "$SIBLING_EXT" && npm install && npm run build)
      systemctl --user restart vicinae.service
    fi
  else
    log "Note: install 'AI Web Search' from the Vicinae Store, or clone vicinae-ai-search and run 'npm install && npm run build'."
  fi
fi

# 7. Update Hyprland bindings
BINDINGS_FILE="$HOME/.config/hypr/bindings.lua"
START_MARK="-- >>> omafind >>>"
END_MARK="-- <<< omafind <<<"

if ! $KEEP_SHORTCUTS && [[ -f $BINDINGS_FILE ]]; then
  if grep -Fq -e "$START_MARK" "$BINDINGS_FILE" || grep -Fq -e "vicinae toggle" "$BINDINGS_FILE"; then
    log "Hyprland bindings already contain Vicinae shortcuts; skipping."
  else
    log "Updating $BINDINGS_FILE (SUPER+SPACE -> Vicinae, SUPER+ALT+SPACE -> Omarchy menu)..."
    if $DRY_RUN; then
      printf '[dry-run] backup and append Vicinae rebinds to %s\n' "$BINDINGS_FILE"
    else
      cp -f "$BINDINGS_FILE" "${BINDINGS_FILE}.bak.$(date +%s)"
      cat >>"$BINDINGS_FILE" <<EOF

$START_MARK
o.rebind("SUPER + SPACE", "Vicinae", "vicinae toggle")
o.rebind("SUPER + ALT + SPACE", "Omarchy menu", { menu = "root" })
$END_MARK
EOF
      if command -v hyprctl >/dev/null 2>&1; then
        hyprctl reload >/dev/null
        hyprctl configerrors || true
      fi
    fi
  fi
fi

log "Done! Press SUPER + SPACE to launch Vicinae."
