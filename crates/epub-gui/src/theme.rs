use eframe::egui::{self, Color32, Margin, Rounding, Stroke};

/// Trello-inspired design tokens supporting both Trello Dark and Trello Light themes.
#[derive(Debug, Clone, Copy)]
pub struct TrelloTheme {
    pub dark: bool,
    pub board_bg: Color32,
    pub column_bg: Color32,
    pub card_bg: Color32,
    pub card_border: Color32,
    pub input_bg: Color32,
    pub header_bg: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub accent_blue: Color32,
    pub cta_blue: Color32,
    pub label_green: Color32,
    pub label_purple: Color32,
    pub label_yellow: Color32,
    pub label_red: Color32,
}

impl TrelloTheme {
    pub fn from_dark_mode(dark: bool) -> Self {
        if dark {
            Self {
                dark: true,
                board_bg: Color32::from_rgb(0x1D, 0x21, 0x25),
                column_bg: Color32::from_rgb(0x10, 0x12, 0x04),
                card_bg: Color32::from_rgb(0x22, 0x27, 0x2B),
                card_border: Color32::from_rgb(0x2C, 0x33, 0x3A),
                input_bg: Color32::from_rgb(0x16, 0x1A, 0x1D),
                header_bg: Color32::from_rgb(0x16, 0x1A, 0x1D),
                text_primary: Color32::from_rgb(0xB6, 0xC2, 0xCF),
                text_secondary: Color32::from_rgb(0x9F, 0xAD, 0xBC),
                text_muted: Color32::from_rgb(0x73, 0x84, 0x96),
                accent_blue: Color32::from_rgb(0x57, 0x9D, 0xFF),
                cta_blue: Color32::from_rgb(0x0C, 0x66, 0xE4),
                label_green: Color32::from_rgb(0x4B, 0xCE, 0x97),
                label_purple: Color32::from_rgb(0x9F, 0x8F, 0xEF),
                label_yellow: Color32::from_rgb(0xF5, 0xCD, 0x47),
                label_red: Color32::from_rgb(0xF8, 0x71, 0x68),
            }
        } else {
            Self {
                dark: false,
                board_bg: Color32::from_rgb(0xF1, 0xF2, 0xF4),
                column_bg: Color32::from_rgb(0xEB, 0xEC, 0xF0),
                card_bg: Color32::WHITE,
                card_border: Color32::from_rgb(0xDF, 0xE1, 0xE6),
                input_bg: Color32::from_rgb(0xFA, 0xFB, 0xFC),
                header_bg: Color32::WHITE,
                text_primary: Color32::from_rgb(0x17, 0x2B, 0x4D),
                text_secondary: Color32::from_rgb(0x44, 0x54, 0x6F),
                text_muted: Color32::from_rgb(0x62, 0x6F, 0x86),
                accent_blue: Color32::from_rgb(0x0C, 0x66, 0xE4),
                cta_blue: Color32::from_rgb(0x0C, 0x66, 0xE4),
                label_green: Color32::from_rgb(0x21, 0x6E, 0x4E),
                label_purple: Color32::from_rgb(0x5E, 0x4D, 0xB2),
                label_yellow: Color32::from_rgb(0x94, 0x6F, 0x00),
                label_red: Color32::from_rgb(0xAE, 0x2E, 0x24),
            }
        }
    }

    pub fn apply_visuals(&self, ctx: &egui::Context) {
        let mut visuals = if self.dark {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        };
        visuals.panel_fill = self.board_bg;
        visuals.window_fill = self.card_bg;
        visuals.extreme_bg_color = self.input_bg;
        visuals.faint_bg_color = self.column_bg;
        visuals.override_text_color = Some(self.text_primary);
        visuals.selection.bg_fill = self.cta_blue;
        visuals.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);

        visuals.widgets.noninteractive.bg_fill = self.card_bg;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, self.card_border);
        visuals.widgets.noninteractive.rounding = Rounding::same(8.0);

        visuals.widgets.inactive.bg_fill = self.input_bg;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, self.card_border);
        visuals.widgets.inactive.rounding = Rounding::same(6.0);

        visuals.widgets.hovered.bg_fill = if self.dark {
            Color32::from_rgb(0x2C, 0x33, 0x3A)
        } else {
            Color32::from_rgb(0xDC, 0xDF, 0xE4)
        };
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, self.accent_blue);
        visuals.widgets.hovered.rounding = Rounding::same(6.0);

        visuals.widgets.active.bg_fill = self.cta_blue;
        visuals.widgets.active.rounding = Rounding::same(6.0);

        ctx.set_visuals(visuals);

        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 6.0);
        ctx.set_style(style);
    }

    pub fn column_frame(&self) -> egui::Frame {
        egui::Frame::none()
            .fill(self.column_bg)
            .stroke(Stroke::new(1.0_f32, self.card_border))
            .rounding(Rounding::same(12.0))
            .inner_margin(Margin::same(12.0))
    }

    pub fn card_frame(&self, selected: bool) -> egui::Frame {
        let stroke = if selected {
            Stroke::new(2.0_f32, self.accent_blue)
        } else {
            Stroke::new(1.0_f32, self.card_border)
        };
        egui::Frame::none()
            .fill(self.card_bg)
            .stroke(stroke)
            .rounding(Rounding::same(8.0))
            .inner_margin(Margin::same(14.0))
    }

    pub fn primary_button<'a>(&self, text: impl Into<egui::WidgetText>) -> egui::Button<'a> {
        egui::Button::new(text.into().color(Color32::WHITE))
            .fill(self.cta_blue)
            .rounding(Rounding::same(6.0))
    }

    pub fn secondary_button<'a>(&self, text: impl Into<egui::WidgetText>) -> egui::Button<'a> {
        let fill = if self.dark {
            Color32::from_rgb(0x2C, 0x33, 0x3A)
        } else {
            Color32::from_rgb(0xE4, 0xE6, 0xEA)
        };
        egui::Button::new(text.into().color(self.text_primary))
            .fill(fill)
            .rounding(Rounding::same(6.0))
    }

    pub fn danger_button<'a>(&self, text: impl Into<egui::WidgetText>) -> egui::Button<'a> {
        egui::Button::new(text.into().color(Color32::WHITE))
            .fill(Color32::from_rgb(0xC9, 0x37, 0x2C))
            .rounding(Rounding::same(6.0))
    }

    pub fn pill(&self, ui: &mut egui::Ui, text: &str, accent: Color32) {
        let bg = if self.dark {
            accent.linear_multiply(0.22)
        } else {
            accent.linear_multiply(0.16)
        };
        egui::Frame::none()
            .fill(bg)
            .rounding(Rounding::same(4.0))
            .inner_margin(Margin::symmetric(8.0, 3.0))
            .show(ui, |ui| {
                ui.label(egui::RichText::new(text).size(11.5).strong().color(accent));
            });
    }

    pub fn status_pill(&self, ui: &mut egui::Ui, status: &str) {
        let lower = status.to_ascii_lowercase();
        let accent = if lower.contains("done") || lower.contains("selesai") || lower.contains("pass")
        {
            self.label_green
        } else if lower.contains("fail") || lower.contains("error") {
            self.label_red
        } else if lower.contains("running") || lower.contains("translating") {
            self.accent_blue
        } else if lower.contains("pending") {
            self.label_yellow
        } else {
            self.text_secondary
        };
        self.pill(ui, status, accent);
    }
}
