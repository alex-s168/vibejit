use egui::{Color32, CornerRadius, FontFamily, FontId, Margin, Stroke, Style, TextStyle, Visuals};

// Graphite dark-mode palette
pub const BG_VOID: Color32 = Color32::from_rgb(13, 15, 20);
pub const BG_SURFACE: Color32 = Color32::from_rgb(20, 23, 30);
pub const BG_PANEL: Color32 = Color32::from_rgb(26, 30, 39);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(33, 38, 50);
pub const BG_HOVER: Color32 = Color32::from_rgb(42, 48, 63);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(45, 52, 68);
pub const BORDER_BRIGHT: Color32 = Color32::from_rgb(72, 83, 107);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(232, 236, 244);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(154, 165, 186);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(104, 115, 136);

// Node & semantic accents
pub const ACCENT_BASE: Color32 = Color32::from_rgb(148, 163, 184); // slate
pub const ACCENT_AUTO: Color32 = Color32::from_rgb(56, 189, 248); // cyan-blue
pub const ACCENT_AGENT: Color32 = Color32::from_rgb(167, 139, 250); // violet
pub const ACCENT_BEST: Color32 = Color32::from_rgb(52, 211, 153); // emerald
pub const ACCENT_BEST_CYAN: Color32 = Color32::from_rgb(34, 211, 238); // cyan
pub const ACCENT_FAIL: Color32 = Color32::from_rgb(214, 92, 96); // muted red
pub const ACCENT_FAIL_BG: Color32 = Color32::from_rgb(54, 25, 28);
pub const ACCENT_WARN: Color32 = Color32::from_rgb(251, 191, 36); // amber

pub fn apply_dark_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_VOID;
    visuals.window_fill = BG_SURFACE;
    visuals.extreme_bg_color = BG_VOID;
    visuals.faint_bg_color = BG_PANEL;
    visuals.code_bg_color = Color32::from_rgb(16, 19, 26);

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_BRIGHT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = Color32::from_rgb(46, 58, 82);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_AUTO);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 189, 248, 48);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_AUTO);

    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);

    let mut style = Style {
        visuals,
        ..Style::default()
    };

    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10);

    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(18.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Body,
        FontId::new(13.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(12.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(11.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(12.0, FontFamily::Monospace),
    );

    ctx.set_style(style);
}

pub fn badge(ui: &mut egui::Ui, text: &str, color: Color32, bg_alpha: u8) {
    let bg = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), bg_alpha);
    let border = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 110);
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(11.0)
                    .strong()
                    .color(color),
            );
        });
}

pub fn stage_color(stage: &str) -> Color32 {
    let s = stage.to_lowercase();
    if s.contains("agent") {
        ACCENT_AGENT
    } else if s.contains("mega") {
        ACCENT_BEST_CYAN
    } else if s.contains("base") {
        ACCENT_BASE
    } else if s.contains("auto") {
        ACCENT_AUTO
    } else {
        TEXT_SECONDARY
    }
}

pub fn speedup_color(speedup: f64) -> Color32 {
    if speedup >= 10.0 {
        ACCENT_BEST
    } else if speedup >= 3.0 {
        ACCENT_BEST_CYAN
    } else if speedup >= 1.5 {
        ACCENT_AUTO
    } else if speedup >= 1.01 {
        TEXT_PRIMARY
    } else {
        ACCENT_WARN
    }
}
