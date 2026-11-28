[meta]
name = "Omarchy"
description = "Dynamic theme synced from Omarchy ({{ mode }})"
variant = "{{ mode }}"
inherits = "vicinae-{{ mode }}"

[colors.core]
accent = "{{ accent }}"
accent_foreground = "{{ background }}"
background = "{{ background }}"
foreground = "{{ foreground }}"
secondary_background = "{{ dark_background }}"
border = "{{ accent }}"

[colors.main_window]
border = "{{ accent }}"
footer = { background = "{{ dark_background }}" }

[colors.settings_window]
border = "{{ accent }}"

[colors.accents]
blue = "{{ blue }}"
green = "{{ green }}"
magenta = "{{ magenta }}"
orange = "{{ orange }}"
red = "{{ red }}"
yellow = "{{ yellow }}"
cyan = "{{ cyan }}"
purple = "{{ purple }}"

[colors.shortcut]
border = "colors.core.border"

[colors.text]
default = "{{ foreground }}"
muted = "{{ dark_foreground }}"
danger = "{{ red }}"
success = "{{ green }}"
placeholder = "{{ muted }}"
selection = { background = "{{ selection_background }}", foreground = "{{ selection_foreground }}" }

[colors.text.links]
default = "{{ accent }}"
visited = "{{ magenta }}"

[colors.input]
border = "{{ muted }}"
border_focus = "{{ accent }}"
border_error = "{{ red }}"

[colors.button.primary]
background = "{{ lighter_background }}"
foreground = "{{ bright_foreground }}"
hover = { background = "{{ selection_background }}" }
focus = { outline = "{{ accent }}" }

[colors.list.item.hover]
foreground = "{{ bright_foreground }}"
secondary_foreground = "{{ foreground }}"

[colors.list.item.selection]
background = "{{ selection_background }}"
foreground = "{{ accent }}"
secondary_background = "{{ selection_background }}"
secondary_foreground = "{{ foreground }}"

[colors.grid.item]
background = "{{ dark_background }}"
hover = { outline = "{{ muted }}" }
selection = { outline = "{{ accent }}" }

[colors.scrollbars]
background = "{{ muted }}"

[colors.loading]
bar = "{{ accent }}"
spinner = "{{ foreground }}"
