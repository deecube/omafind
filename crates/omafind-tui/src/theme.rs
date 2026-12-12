//! Live Omarchy true-color theme palette loader (`~/.config/omarchy/current/theme/colors.toml`).
//! Falls back gracefully to a refined Tokyo Night palette if no Omarchy theme file exists.

use omafind_core::paths::home_dir;
use ratatui::style::Color;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct ThemePalette {
    pub bg: Color,
    pub bg_dark: Color,
    pub bg_surface: Color,
    pub bg_selection: Color,
    pub border_muted: Color,
    pub accent: Color,
    pub fg: Color,
    pub fg_bright: Color,
    pub fg_dim: Color,
    pub green: Color,
    pub yellow: Color,
    pub orange: Color,
    pub red: Color,
    pub cyan: Color,
    pub magenta: Color,
}

impl Default for ThemePalette {
    fn default() -> Self {
        Self {
            bg: Color::Rgb(0x1a, 0x1b, 0x26),
            bg_dark: Color::Rgb(0x13, 0x14, 0x1c),
            bg_surface: Color::Rgb(0x24, 0x28, 0x3b),
            bg_selection: Color::Rgb(0x29, 0x2e, 0x42),
            border_muted: Color::Rgb(0x41, 0x48, 0x68),
            accent: Color::Rgb(0x7a, 0xa2, 0xf7),
            fg: Color::Rgb(0xa9, 0xb1, 0xd6),
            fg_bright: Color::Rgb(0xc0, 0xca, 0xf5),
            fg_dim: Color::Rgb(0x56, 0x5f, 0x89),
            green: Color::Rgb(0x9e, 0xce, 0x6a),
            yellow: Color::Rgb(0xe0, 0xaf, 0x68),
            orange: Color::Rgb(0xeb, 0x92, 0x7b),
            red: Color::Rgb(0xf7, 0x76, 0x8e),
            cyan: Color::Rgb(0x44, 0x9d, 0xab),
            magenta: Color::Rgb(0xad, 0x8e, 0xe6),
        }
    }
}

impl ThemePalette {
    /// Loads the active Omarchy desktop palette from `~/.config/omarchy/current/theme/colors.toml`
    /// or `~/.local/state/omarchy/current/theme/colors.toml`.
    pub fn load_live() -> Self {
        let home = home_dir();
        for path in [
            home.join(".config/omarchy/current/theme/colors.toml"),
            home.join(".local/state/omarchy/current/theme/colors.toml"),
        ] {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                return Self::parse_colors_toml(&raw);
            }
        }
        Self::default()
    }

    pub fn parse_colors_toml(raw: &str) -> Self {
        let mut map: HashMap<String, Color> = HashMap::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if let Some(color) = parse_hex_rgb(val) {
                map.insert(key, color);
            }
        }

        let d = Self::default();
        let pick = |keys: &[&str], fallback: Color| -> Color {
            keys.iter()
                .find_map(|k| map.get(*k).copied())
                .unwrap_or(fallback)
        };

        Self {
            bg: pick(&["background"], d.bg),
            bg_dark: pick(&["dark_background", "darker_background", "background"], d.bg_dark),
            bg_surface: pick(&["lighter_background", "selection", "color0"], d.bg_surface),
            bg_selection: pick(&["selection", "lighter_background"], d.bg_selection),
            border_muted: pick(&["muted", "dark_foreground", "color8"], d.border_muted),
            accent: pick(&["accent", "blue", "color4"], d.accent),
            fg: pick(&["foreground", "color7"], d.fg),
            fg_bright: pick(&["bright_foreground", "light_foreground", "foreground"], d.fg_bright),
            fg_dim: pick(&["dark_foreground", "muted", "color8"], d.fg_dim),
            green: pick(&["green", "color2"], d.green),
            yellow: pick(&["yellow", "color3"], d.yellow),
            orange: pick(&["orange", "bright_yellow", "yellow"], d.orange),
            red: pick(&["red", "color1"], d.red),
            cyan: pick(&["cyan", "color6"], d.cyan),
            magenta: pick(&["magenta", "color5"], d.magenta),
        }
    }

    pub fn lerp(a: Color, b: Color, t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        match (a, b) {
            (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
                let mix = |x: u8, y: u8| -> u8 {
                    (x as f32 + (y as f32 - x as f32) * t)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                Color::Rgb(mix(r1, r2), mix(g1, g2), mix(b1, b2))
            }
            _ => b,
        }
    }
}

fn parse_hex_rgb(raw: &str) -> Option<Color> {
    let hex = raw.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(Color::Rgb(r, g, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_omarchy_colors_toml() {
        let sample = r##"
mode = "dark"
accent = "#7aa2f7"
selection = "#292e42"
muted = "#414868"
background = "#1a1b26"
lighter_background = "#24283b"
foreground = "#a9b1d6"
bright_foreground = "#c0caf5"
dark_foreground = "#565f89"
green = "#9ece6a"
"##;
        let pal = ThemePalette::parse_colors_toml(sample);
        assert_eq!(pal.accent, Color::Rgb(0x7a, 0xa2, 0xf7));
        assert_eq!(pal.bg_surface, Color::Rgb(0x24, 0x28, 0x3b));
        assert_eq!(pal.bg_selection, Color::Rgb(0x29, 0x2e, 0x42));
        assert_eq!(pal.fg_bright, Color::Rgb(0xc0, 0xca, 0xf5));
        assert_eq!(pal.green, Color::Rgb(0x9e, 0xce, 0x6a));
    }
}
