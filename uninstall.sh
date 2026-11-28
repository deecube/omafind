#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=false
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=true ;;
    -h|--help)
      echo "Usage: $0 [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '[omafind] %s\n' "$*"; }

remove_file() {
  local f="$1"
  if [[ -e $f || -L $f ]]; then
    if $DRY_RUN; then
      printf '[dry-run] rm -f %s\n' "$f"
    else
      rm -f "$f"
      log "Removed $f"
    fi
  fi
}

remove_file "$HOME/.config/omarchy/themed/vicinae.toml.tpl"
remove_file "$HOME/.config/omarchy/hooks/theme-set.d/20-vicinae-sync"
remove_file "$HOME/.local/share/vicinae/themes/omarchy.toml"

BINDINGS_FILE="$HOME/.config/hypr/bindings.lua"
START_MARK="-- >>> omafind >>>"
END_MARK="-- <<< omafind <<<"

if [[ -f $BINDINGS_FILE ]] && grep -Fq -e "$START_MARK" "$BINDINGS_FILE"; then
  if $DRY_RUN; then
    printf '[dry-run] remove managed block from %s\n' "$BINDINGS_FILE"
  else
    cp -f "$BINDINGS_FILE" "${BINDINGS_FILE}.bak.$(date +%s)"
    python3 - "$BINDINGS_FILE" "$START_MARK" "$END_MARK" <<'PY'
import pathlib, sys

path = pathlib.Path(sys.argv[1])
start_mark, end_mark = sys.argv[2], sys.argv[3]
lines = path.read_text().splitlines()
out = []
skip = False
for line in lines:
    if line.strip() == start_mark:
        skip = True
        continue
    if skip and line.strip() == end_mark:
        skip = False
        continue
    if not skip:
        out.append(line)

while out and out[-1] == "":
    out.pop()
path.write_text("\n".join(out) + "\n")
PY
    log "Removed Hyprland bindings block from $BINDINGS_FILE"
    if command -v hyprctl >/dev/null 2>&1; then
      hyprctl reload >/dev/null || true
    fi
  fi
fi

log "Uninstall complete. Personal Vicinae settings and chat history were preserved."
