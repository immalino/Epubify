#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod state;
mod theme;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

use eframe::egui;
use epub_core::config::mask_key;
use epub_core::{
    compute_file_hash, create_translator, parse_structured_payload, BilingualOrder, ChannelCallback,
    CheckpointManager, OnChapterFailure, OutputMode, ProficiencyLevel, Provider, RotateStrategy,
    SegmentGranularity, TranslateOptions, TranslationEvent, TranslationRunner,
};
use state::{ActiveTab, AppState};
use theme::TrelloTheme;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt().init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1120.0, 760.0])
            .with_min_inner_size([860.0, 580.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Epubify",
        options,
        Box::new(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            Ok(Box::new(EpubifyApp::new()))
        }),
    )
}

enum WorkerMessage {
    Event(TranslationEvent),
    ConnectionCheck(std::result::Result<String, String>),
}

struct EpubifyApp {
    state: AppState,
    runtime: tokio::runtime::Runtime,
    tx: Sender<WorkerMessage>,
    rx: Receiver<WorkerMessage>,
    cover_texture: Option<egui::TextureHandle>,
    cover_loaded_for: Option<PathBuf>,
}

impl EpubifyApp {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("create tokio runtime");

        Self {
            state: AppState::default(),
            runtime,
            tx,
            rx,
            cover_texture: None,
            cover_loaded_for: None,
        }
    }

    fn poll_worker_messages(&mut self, ctx: &egui::Context) {
        let mut received_any = false;
        while let Ok(msg) = self.rx.try_recv() {
            received_any = true;
            match msg {
                WorkerMessage::Event(ev) => self.state.apply_event(ev),
                WorkerMessage::ConnectionCheck(res) => match res {
                    Ok(ok_msg) => self.state.connection_status = Some(format!("OK: {ok_msg}")),
                    Err(err_msg) => {
                        self.state.connection_status = Some(format!("ERROR: {err_msg}"))
                    }
                },
            }
        }
        if received_any || self.state.is_running {
            ctx.request_repaint();
        }
    }

    fn ensure_cover_texture(&mut self, ctx: &egui::Context) {
        if self.cover_loaded_for == self.state.epub_path {
            return;
        }
        self.cover_loaded_for = self.state.epub_path.clone();
        self.cover_texture = None;

        let Some(inspection) = &self.state.inspection else {
            return;
        };
        let Some(bytes) = &inspection.cover_bytes else {
            return;
        };

        if let Ok(img) = image::load_from_memory(bytes) {
            let rgba = img.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            self.cover_texture =
                Some(ctx.load_texture("epub_cover", color_image, egui::TextureOptions::LINEAR));
        }
    }

    fn open_epub_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("EPUB", &["epub"])
            .pick_file()
        {
            match TranslationRunner::inspect_epub(&path) {
                Ok(inspection) => {
                    self.state.load_epub_inspection(path, inspection);
                    self.state.push_log("EPUB berhasil dimuat.");
                }
                Err(e) => {
                    self.state
                        .push_log(format!("[ERROR] Gagal membuka EPUB: {e}"));
                }
            }
        }
    }

    fn active_checkpoint(&self) -> Option<CheckpointManager> {
        let epub_path = self.state.epub_path.as_ref()?;
        let epub_hash = compute_file_hash(epub_path).ok()?;
        let glossary = self.state.to_glossary();
        let glossary_hash = if glossary.is_empty() && glossary.notes.is_empty() {
            "none".to_string()
        } else {
            glossary.hash()
        };
        Some(CheckpointManager::new(
            epub_hash,
            &self.state.config.model,
            glossary_hash,
            Some(&self.state.config.checkpoint_dir),
        ))
    }

    fn start_translation(&mut self, ctx: &egui::Context) {
        let Some(input_path) = self.state.epub_path.clone() else {
            self.state
                .push_log("[WARN] Pilih file EPUB terlebih dahulu.");
            return;
        };
        let output_path = self.state.output_path.clone();
        let config = self.state.config.clone();
        let glossary_obj = self.state.to_glossary();
        let glossary = if glossary_obj.is_empty() && glossary_obj.notes.is_empty() {
            None
        } else {
            Some(glossary_obj)
        };

        let stop_flag = Arc::new(AtomicBool::new(false));
        self.state.stop_flag = Some(stop_flag.clone());
        self.state.is_running = true;
        self.state.is_paused = false;

        let options = TranslateOptions {
            chapter_filter: self.state.selected_chapter_filter(),
            resume: self.state.resume_enabled,
            retry_failed: self.state.retry_failed_enabled,
            run_validation: true,
            run_calibre: false,
            stop_flag: Some(stop_flag),
        };

        let tx_worker = self.tx.clone();
        let ctx_clone = ctx.clone();

        self.runtime.spawn(async move {
            let (ev_tx, ev_rx) = mpsc::channel();
            let fwd_tx = tx_worker.clone();
            let fwd_ctx = ctx_clone.clone();
            std::thread::spawn(move || {
                while let Ok(ev) = ev_rx.recv() {
                    let _ = fwd_tx.send(WorkerMessage::Event(ev));
                    fwd_ctx.request_repaint();
                }
            });

            let translator = create_translator(&config, glossary.clone());
            let callback = ChannelCallback::new(ev_tx);
            if let Err(e) = TranslationRunner::translate_book(
                &input_path,
                output_path.as_deref(),
                &config,
                glossary.as_ref(),
                translator.as_ref(),
                options,
                &callback,
            )
            .await
            {
                let _ = tx_worker.send(WorkerMessage::Event(TranslationEvent::Log {
                    level: "ERROR".to_string(),
                    message: format!("Translasi berhenti: {e}"),
                }));
                let _ = tx_worker.send(WorkerMessage::Event(TranslationEvent::Complete {
                    output_path: None,
                    elapsed_seconds: 0.0,
                    failed_chapters: 1,
                }));
                ctx_clone.request_repaint();
            }
        });
    }

    fn test_provider_connection(&mut self, ctx: &egui::Context) {
        let config = self.state.config.clone();
        let tx = self.tx.clone();
        let ctx_clone = ctx.clone();
        self.state.connection_status = Some("Menguji koneksi...".to_string());

        self.runtime.spawn(async move {
            let translator = create_translator(&config, None);
            let res = translator
                .test_connection()
                .await
                .map(|_| format!("Terhubung ke {} ({})", config.provider, config.model))
                .map_err(|e| e.to_string());
            let _ = tx.send(WorkerMessage::ConnectionCheck(res));
            ctx_clone.request_repaint();
        });
    }
}

impl eframe::App for EpubifyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker_messages(ctx);
        self.ensure_cover_texture(ctx);

        let theme = TrelloTheme::from_dark_mode(self.state.dark_mode);
        theme.apply_visuals(ctx);

        let header_frame = egui::Frame::none()
            .fill(theme.header_bg)
            .stroke(egui::Stroke::new(1.0_f32, theme.card_border))
            .inner_margin(egui::Margin::symmetric(16.0, 10.0));

        egui::TopBottomPanel::top("top_nav")
            .frame(header_frame)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    egui::Frame::none()
                        .fill(theme.cta_blue)
                        .rounding(egui::Rounding::same(6.0))
                        .inner_margin(egui::Margin::symmetric(10.0, 4.0))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("EPUBIFY")
                                    .size(14.0)
                                    .strong()
                                    .color(egui::Color32::WHITE),
                            );
                        });
                    ui.add_space(6.0);

                    let tabs = [
                        (ActiveTab::Translate, "Penerjemahan"),
                        (ActiveTab::Bilingual, "Editor Bilingual"),
                        (ActiveTab::Glossary, "Glosarium"),
                        (ActiveTab::Settings, "Pengaturan & API"),
                        (ActiveTab::Validator, "Validasi EPUB"),
                    ];
                    for (tab, label) in tabs {
                        let active = self.state.active_tab == tab;
                        let btn = if active {
                            theme.primary_button(label)
                        } else {
                            theme.secondary_button(label)
                        };
                        if ui.add(btn).clicked() {
                            self.state.active_tab = tab;
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let label = if self.state.dark_mode {
                            "Mode Terang"
                        } else {
                            "Mode Gelap"
                        };
                        if ui.add(theme.secondary_button(label)).clicked() {
                            self.state.dark_mode = !self.state.dark_mode;
                        }
                    });
                });
            });

        let central_frame = egui::Frame::none()
            .fill(theme.board_bg)
            .inner_margin(egui::Margin::same(16.0));

        egui::CentralPanel::default()
            .frame(central_frame)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("main_board_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.state.active_tab {
                        ActiveTab::Translate => self.render_tab_translate(ui, ctx, &theme),
                        ActiveTab::Bilingual => self.render_tab_bilingual(ui, &theme),
                        ActiveTab::Glossary => self.render_tab_glossary(ui, &theme),
                        ActiveTab::Settings => self.render_tab_settings(ui, ctx, &theme),
                        ActiveTab::Validator => self.render_tab_validator(ui, &theme),
                    });
            });
    }
}

impl EpubifyApp {
    fn render_tab_translate(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, theme: &TrelloTheme) {
        // 1. Book Overview Card
        theme.card_frame(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(tex) = &self.cover_texture {
                    ui.image((tex.id(), egui::vec2(72.0, 106.0)));
                    ui.add_space(8.0);
                }
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        if ui.add(theme.primary_button("Pilih File EPUB...")).clicked() {
                            self.open_epub_file();
                        }
                        if let Some(p) = &self.state.epub_path {
                            ui.label(
                                egui::RichText::new(p.display().to_string())
                                    .color(theme.text_secondary),
                            );
                        } else {
                            ui.label(
                                egui::RichText::new("Belum ada file EPUB dipilih.")
                                    .color(theme.text_muted),
                            );
                        }
                    });

                    if let Some(info) = &self.state.inspection {
                        ui.add_space(6.0);
                        ui.label(egui::RichText::new(&info.title).size(18.0).strong());
                        ui.label(
                            egui::RichText::new(format!("Penulis: {}", info.creator))
                                .color(theme.text_secondary),
                        );
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            theme.pill(ui, &format!("Bahasa: {}", info.language), theme.accent_blue);
                            theme.pill(
                                ui,
                                &format!("{} Bab", info.chapters.len()),
                                theme.label_green,
                            );
                            theme.pill(
                                ui,
                                &format!("{} Segmen", info.total_segments),
                                theme.label_purple,
                            );
                            theme.pill(
                                ui,
                                &format!("{} Karakter", info.total_chars),
                                theme.label_yellow,
                            );
                        });
                    }
                });
            });
        });

        ui.add_space(12.0);

        // 2. Mode Output Board (3 Trello Cards)
        theme.column_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Mode Output Buku").size(15.0).strong());
                ui.label(
                    egui::RichText::new("Pilih gaya hasil EPUB yang ingin dibuat")
                        .color(theme.text_muted),
                );
            });
            ui.add_space(6.0);
            self.render_mode_selector(ui, theme);
        });

        ui.add_space(12.0);

        // 3. Two-Column Trello Board: Daftar Bab | Aksi & Progres
        ui.columns(2, |cols| {
            cols[0].vertical(|ui| {
                theme.column_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Daftar Bab").size(15.0).strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(theme.secondary_button("Hapus Pilihan")).clicked() {
                                self.state.select_all_chapters(false);
                            }
                            if ui.add(theme.secondary_button("Pilih Semua")).clicked() {
                                self.state.select_all_chapters(true);
                            }
                        });
                    });

                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.state.resume_enabled, "Resume Checkpoint");
                        ui.checkbox(&mut self.state.retry_failed_enabled, "Retry Failed");
                    });

                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .id_salt("chapters_scroll")
                        .max_height(280.0)
                        .show(ui, |ui| {
                            for ch in &mut self.state.chapters {
                                theme.card_frame(ch.selected).show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut ch.selected, "");
                                        ui.vertical(|ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{}. {}",
                                                    ch.index, ch.href
                                                ))
                                                .strong(),
                                            );
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{} segmen  |  {} karakter",
                                                    ch.segment_count, ch.char_count
                                                ))
                                                .size(11.5)
                                                .color(theme.text_muted),
                                            );
                                        });
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                theme.status_pill(ui, &ch.status);
                                            },
                                        );
                                    });
                                });
                                ui.add_space(4.0);
                            }
                        });
                });
            });

            cols[1].vertical(|ui| {
                theme.column_frame().show(ui, |ui| {
                    ui.label(egui::RichText::new("Aksi & Progres").size(15.0).strong());
                    ui.add_space(4.0);

                    theme.card_frame(false).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    !self.state.is_running,
                                    theme.secondary_button("Dry Run"),
                                )
                                .clicked()
                            {
                                if let Some(path) = &self.state.epub_path {
                                    let filter = self.state.selected_chapter_filter();
                                    match TranslationRunner::dry_run(
                                        path,
                                        &self.state.config,
                                        filter.as_deref(),
                                    ) {
                                        Ok(stats) => {
                                            self.state.dry_run_summary = Some(format!(
                                                "{} bab | {} segmen | {} kata | ~{} token | {} batch API",
                                                stats.total_chapters,
                                                stats.total_segments,
                                                stats.total_words,
                                                stats.estimated_tokens,
                                                stats.total_batches
                                            ));
                                        }
                                        Err(e) => {
                                            self.state
                                                .push_log(format!("[ERROR] Dry run gagal: {e}"));
                                        }
                                    }
                                }
                            }

                            if ui
                                .add_enabled(
                                    !self.state.is_running,
                                    theme.primary_button("Mulai Translasi"),
                                )
                                .clicked()
                            {
                                self.start_translation(ctx);
                            }

                            if ui
                                .add_enabled(
                                    self.state.is_running,
                                    theme.danger_button("Stop"),
                                )
                                .clicked()
                            {
                                if let Some(flag) = &self.state.stop_flag {
                                    flag.store(true, Ordering::Relaxed);
                                }
                            }
                        });

                        if let Some(dry) = &self.state.dry_run_summary {
                            ui.add_space(6.0);
                            theme.pill(ui, dry, theme.accent_blue);
                        }

                        ui.add_space(8.0);
                        ui.add(
                            egui::ProgressBar::new(self.state.chapter_progress).text(format!(
                                "Progres Bab: {:.0}%",
                                self.state.chapter_progress * 100.0
                            )),
                        );
                        ui.add_space(4.0);
                        ui.add(
                            egui::ProgressBar::new(self.state.batch_progress).text(format!(
                                "Progres Batch: {:.0}%",
                                self.state.batch_progress * 100.0
                            )),
                        );
                    });

                    ui.add_space(8.0);
                    theme.card_frame(false).show(ui, |ui| {
                        ui.label(egui::RichText::new("Log Aktivitas").strong());
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical()
                            .id_salt("logs_scroll")
                            .max_height(155.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in &self.state.logs {
                                    ui.label(
                                        egui::RichText::new(line)
                                            .size(12.0)
                                            .color(theme.text_secondary),
                                    );
                                }
                            });
                    });
                });
            });
        });
    }

    fn render_mode_selector(&mut self, ui: &mut egui::Ui, theme: &TrelloTheme) {
        ui.columns(3, |cols| {
            // Card 1: Full Translation
            let m1_selected = self.state.config.output_mode == OutputMode::FullTranslation;
            theme.card_frame(m1_selected).show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    theme.pill(ui, "Mode 1", theme.accent_blue);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.radio_value(
                            &mut self.state.config.output_mode,
                            OutputMode::FullTranslation,
                            if m1_selected { "Aktif" } else { "Pilih" },
                        );
                    });
                });
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Full Terjemahan").size(14.5).strong());
                ui.label(
                    egui::RichText::new(
                        "Mengganti seluruh teks asli dengan hasil terjemahan yang alami.",
                    )
                    .size(12.0)
                    .color(theme.text_secondary),
                );
            });

            // Card 2: Bilingual
            let m2_selected = self.state.config.output_mode == OutputMode::Bilingual;
            theme.card_frame(m2_selected).show(&mut cols[1], |ui| {
                ui.horizontal(|ui| {
                    theme.pill(ui, "Mode 2", theme.label_green);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.radio_value(
                            &mut self.state.config.output_mode,
                            OutputMode::Bilingual,
                            if m2_selected { "Aktif" } else { "Pilih" },
                        );
                    });
                });
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new("Terjemahan + Asli (Bilingual)")
                        .size(14.5)
                        .strong(),
                );
                ui.label(
                    egui::RichText::new("Menampilkan teks asli dan terjemahan berdampingan.")
                        .size(12.0)
                        .color(theme.text_secondary),
                );
                if m2_selected {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new("Urutan:").size(12.0).strong());
                    ui.horizontal(|ui| {
                        ui.radio_value(
                            &mut self.state.config.bilingual_order,
                            BilingualOrder::OriginalFirst,
                            "Asli -> Terjemahan",
                        );
                        ui.radio_value(
                            &mut self.state.config.bilingual_order,
                            BilingualOrder::TranslationFirst,
                            "Terjemahan -> Asli",
                        );
                    });
                    ui.label(egui::RichText::new("Peletakan:").size(12.0).strong());
                    ui.horizontal(|ui| {
                        ui.radio_value(
                            &mut self.state.config.granularity,
                            SegmentGranularity::PerParagraph,
                            "Per Paragraf",
                        );
                        ui.radio_value(
                            &mut self.state.config.granularity,
                            SegmentGranularity::PerSentence,
                            "Per Kalimat",
                        );
                    });
                }
            });

            // Card 3: Language Learning
            let m3_selected = self.state.config.output_mode == OutputMode::LanguageLearning;
            theme.card_frame(m3_selected).show(&mut cols[2], |ui| {
                ui.horizontal(|ui| {
                    theme.pill(ui, "Mode 3", theme.label_purple);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.radio_value(
                            &mut self.state.config.output_mode,
                            OutputMode::LanguageLearning,
                            if m3_selected { "Aktif" } else { "Pilih" },
                        );
                    });
                });
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Mode Belajar Bahasa").size(14.5).strong());
                ui.label(
                    egui::RichText::new(
                        "Teks asli + terjemahan + catatan kosakata/grammar sesuai level Anda.",
                    )
                    .size(12.0)
                    .color(theme.text_secondary),
                );
                if m3_selected {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new("Penjelasan per:").size(12.0).strong());
                    ui.horizontal(|ui| {
                        ui.radio_value(
                            &mut self.state.config.granularity,
                            SegmentGranularity::PerSentence,
                            "Kalimat",
                        );
                        ui.radio_value(
                            &mut self.state.config.granularity,
                            SegmentGranularity::PerParagraph,
                            "Paragraf",
                        );
                    });
                    ui.label(egui::RichText::new("Tingkat Kemahiran:").size(12.0).strong());
                    ui.horizontal_wrapped(|ui| {
                        ui.radio_value(
                            &mut self.state.config.proficiency_level,
                            ProficiencyLevel::Beginner,
                            "Pemula",
                        );
                        ui.radio_value(
                            &mut self.state.config.proficiency_level,
                            ProficiencyLevel::Intermediate,
                            "Menengah",
                        );
                        ui.radio_value(
                            &mut self.state.config.proficiency_level,
                            ProficiencyLevel::Advanced,
                            "Mahir",
                        );
                    });
                }
            });
        });
    }

    fn render_tab_bilingual(&mut self, ui: &mut egui::Ui, theme: &TrelloTheme) {
        if self.state.chapters.is_empty() {
            theme.card_frame(false).show(ui, |ui| {
                ui.label("Buka file EPUB di tab Penerjemahan terlebih dahulu.");
            });
            return;
        }

        theme.column_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let current_href = self
                    .state
                    .chapters
                    .get(self.state.selected_bilingual_chapter)
                    .map(|c| c.href.clone())
                    .unwrap_or_default();

                let mut next_idx = self.state.selected_bilingual_chapter;
                egui::ComboBox::from_label("Bab")
                    .selected_text(current_href)
                    .show_ui(ui, |ui| {
                        for (idx, ch) in self.state.chapters.iter().enumerate() {
                            ui.selectable_value(
                                &mut next_idx,
                                idx,
                                format!("{}. {}", ch.index, ch.href),
                            );
                        }
                    });

                if ui.add(theme.secondary_button("Muat Bab")).clicked()
                    || next_idx != self.state.selected_bilingual_chapter
                {
                    if let Some(cm) = self.active_checkpoint() {
                        if let Err(e) = self.state.load_bilingual_chapter(next_idx, &cm) {
                            self.state.bilingual_status_msg = Some(format!("Error: {e}"));
                        }
                    }
                }

                ui.label("Cari:");
                ui.text_edit_singleline(&mut self.state.bilingual_search);

                if ui
                    .add(theme.primary_button("Simpan Perubahan ke Cache"))
                    .clicked()
                {
                    if let Some(mut cm) = self.active_checkpoint() {
                        match self.state.save_bilingual_edits_to_checkpoint(&mut cm) {
                            Ok(()) => {
                                self.state.bilingual_status_msg =
                                    Some("Perubahan disimpan ke checkpoint.".to_string());
                            }
                            Err(e) => {
                                self.state.bilingual_status_msg =
                                    Some(format!("Gagal simpan: {e}"));
                            }
                        }
                    }
                }
            });

            if let Some(msg) = &self.state.bilingual_status_msg {
                ui.add_space(4.0);
                theme.pill(ui, msg, theme.accent_blue);
            }

            ui.add_space(8.0);
            let indices = self.state.filtered_bilingual_indices();
            egui::ScrollArea::vertical()
                .id_salt("bilingual_scroll")
                .max_height(460.0)
                .show(ui, |ui| {
                    for idx in indices {
                        if let Some(row) = self.state.bilingual_rows.get_mut(idx) {
                            theme.card_frame(false).show(ui, |ui| {
                                theme.pill(ui, &row.id, theme.accent_blue);
                                ui.add_space(4.0);
                                if let Some(payload) = parse_structured_payload(&row.translated_text)
                                {
                                    for item in &payload.items {
                                        ui.label(egui::RichText::new(&item.orig).strong());
                                        ui.label(
                                            egui::RichText::new(&item.trans)
                                                .color(theme.text_secondary),
                                        );
                                        for note in &item.notes {
                                            ui.add_space(3.0);
                                            ui.horizontal_wrapped(|ui| {
                                                theme.pill(
                                                    ui,
                                                    note.category.label(),
                                                    theme.label_purple,
                                                );
                                                ui.label(
                                                    egui::RichText::new(&note.expression)
                                                        .strong(),
                                                );
                                                ui.label(format!("— {}", note.explanation));
                                            });
                                            if let Some(ex) = &note.example {
                                                let mut ex_line = format!("Contoh: {ex}");
                                                if let Some(ex_tr) = &note.example_translation {
                                                    ex_line.push_str(&format!(" ({ex_tr})"));
                                                }
                                                ui.label(
                                                    egui::RichText::new(ex_line)
                                                        .italics()
                                                        .size(12.0)
                                                        .color(theme.text_muted),
                                                );
                                            }
                                        }
                                        if let Some(legacy) =
                                            item.note.as_deref().filter(|s| !s.trim().is_empty())
                                        {
                                            ui.label(
                                                egui::RichText::new(format!("Catatan: {legacy}"))
                                                    .size(12.0)
                                                    .color(theme.text_muted),
                                            );
                                        }
                                        ui.add_space(4.0);
                                    }
                                } else {
                                    ui.columns(2, |cols| {
                                        cols[0].label(
                                            egui::RichText::new("Teks Sumber")
                                                .size(12.0)
                                                .color(theme.text_muted),
                                        );
                                        cols[0].add(
                                            egui::TextEdit::multiline(
                                                &mut row.source_text.as_str(),
                                            )
                                            .desired_width(f32::INFINITY)
                                            .desired_rows(2),
                                        );
                                        cols[1].label(
                                            egui::RichText::new("Terjemahan / Output")
                                                .size(12.0)
                                                .color(theme.text_muted),
                                        );
                                        cols[1].add(
                                            egui::TextEdit::multiline(&mut row.translated_text)
                                                .desired_width(f32::INFINITY)
                                                .desired_rows(2),
                                        );
                                    });
                                }
                            });
                            ui.add_space(6.0);
                        }
                    }
                });
        });
    }

    fn render_tab_glossary(&mut self, ui: &mut egui::Ui, theme: &TrelloTheme) {
        theme.column_frame().show(ui, |ui| {
            theme.card_frame(false).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Istilah Sumber:");
                    ui.text_edit_singleline(&mut self.state.new_term_source);
                    ui.label("Terjemahan:");
                    ui.text_edit_singleline(&mut self.state.new_term_target);
                    if ui.add(theme.primary_button("Tambah / Update")).clicked() {
                        let src = std::mem::take(&mut self.state.new_term_source);
                        let tgt = std::mem::take(&mut self.state.new_term_target);
                        self.state.add_glossary_term(src, tgt);
                    }
                });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Cari:");
                    ui.text_edit_singleline(&mut self.state.glossary_search);
                    if ui.add(theme.secondary_button("Impor JSON...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("JSON", &["json"])
                            .pick_file()
                        {
                            match self.state.import_glossary_json(&path) {
                                Ok(()) => {
                                    self.state.glossary_status_msg =
                                        Some(format!("Diimpor dari {}", path.display()));
                                }
                                Err(e) => {
                                    self.state.glossary_status_msg =
                                        Some(format!("Gagal impor: {e}"));
                                }
                            }
                        }
                    }
                    if ui.add(theme.secondary_button("Ekspor JSON...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("JSON", &["json"])
                            .set_file_name("glossary.json")
                            .save_file()
                        {
                            match self.state.export_glossary_json(&path) {
                                Ok(()) => {
                                    self.state.glossary_status_msg =
                                        Some(format!("Diekspor ke {}", path.display()));
                                }
                                Err(e) => {
                                    self.state.glossary_status_msg =
                                        Some(format!("Gagal ekspor: {e}"));
                                }
                            }
                        }
                    }
                    if ui
                        .add_enabled(
                            self.state.epub_path.is_some(),
                            theme.primary_button("Ekspor Kosakata (CSV)..."),
                        )
                        .clicked()
                    {
                        if let Some(cm) = self.active_checkpoint() {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("CSV", &["csv"])
                                .set_file_name("vocabulary.csv")
                                .save_file()
                            {
                                match AppState::export_vocabulary_csv(&path, &cm) {
                                    Ok(count) => {
                                        self.state.glossary_status_msg = Some(format!(
                                            "{count} kosakata/idiom/phrasal verb diekspor ke {}",
                                            path.display()
                                        ));
                                    }
                                    Err(e) => {
                                        self.state.glossary_status_msg =
                                            Some(format!("Gagal ekspor kosakata: {e}"));
                                    }
                                }
                            }
                        }
                    }
                });

                if let Some(msg) = &self.state.glossary_status_msg {
                    ui.add_space(4.0);
                    theme.pill(ui, msg, theme.label_green);
                }

                ui.add_space(6.0);
                ui.label("Catatan Gaya & Terjemahan:");
                ui.add(
                    egui::TextEdit::multiline(&mut self.state.glossary_notes)
                        .desired_width(f32::INFINITY)
                        .desired_rows(2),
                );
            });

            ui.add_space(8.0);
            let indices = self.state.filtered_glossary_indices();
            let mut to_remove = None;
            egui::ScrollArea::vertical()
                .id_salt("glossary_scroll")
                .max_height(360.0)
                .show(ui, |ui| {
                    for idx in indices {
                        if let Some(row) = self.state.glossary_rows.get_mut(idx) {
                            theme.card_frame(false).show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.text_edit_singleline(&mut row.source);
                                    ui.label("->");
                                    ui.text_edit_singleline(&mut row.target);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.add(theme.danger_button("Hapus")).clicked() {
                                                to_remove = Some(idx);
                                            }
                                        },
                                    );
                                });
                            });
                            ui.add_space(4.0);
                        }
                    }
                });

            if let Some(idx) = to_remove {
                self.state.remove_glossary_term(idx);
            }
        });
    }

    fn render_tab_settings(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        theme: &TrelloTheme,
    ) {
        ui.columns(2, |cols| {
            cols[0].vertical(|ui| {
                theme.column_frame().show(ui, |ui| {
                    ui.label(egui::RichText::new("Provider & Bahasa").size(15.0).strong());
                    ui.add_space(4.0);
                    theme.card_frame(false).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Provider:");
                            ui.radio_value(&mut self.state.config.provider, Provider::Gemini, "Gemini");
                            ui.radio_value(&mut self.state.config.provider, Provider::Ollama, "Ollama");
                        });
                        ui.horizontal(|ui| {
                            ui.label("Model:");
                            ui.text_edit_singleline(&mut self.state.config.model);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Ollama URL:");
                            ui.text_edit_singleline(&mut self.state.config.ollama_base_url);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Bahasa Sumber:");
                            ui.text_edit_singleline(&mut self.state.config.source_lang);
                            ui.label("Bahasa Target:");
                            ui.text_edit_singleline(&mut self.state.config.target_lang);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Batch Size:");
                            ui.add(
                                egui::DragValue::new(&mut self.state.config.batch_size)
                                    .range(1..=100),
                            );
                            ui.label("Timeout (s):");
                            ui.add(
                                egui::DragValue::new(&mut self.state.config.request_timeout)
                                    .range(5.0..=600.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Rotasi Key:");
                            ui.radio_value(
                                &mut self.state.config.rotate_strategy,
                                RotateStrategy::RoundRobin,
                                "Round Robin",
                            );
                            ui.radio_value(
                                &mut self.state.config.rotate_strategy,
                                RotateStrategy::FallbackOnLimit,
                                "Fallback On Limit",
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Saat Bab Gagal:");
                            ui.radio_value(
                                &mut self.state.config.on_chapter_failure,
                                OnChapterFailure::Stop,
                                "Stop",
                            );
                            ui.radio_value(
                                &mut self.state.config.on_chapter_failure,
                                OnChapterFailure::Retry,
                                "Retry",
                            );
                            ui.radio_value(
                                &mut self.state.config.on_chapter_failure,
                                OnChapterFailure::Skip,
                                "Skip",
                            );
                        });
                    });
                });
            });

            cols[1].vertical(|ui| {
                theme.column_frame().show(ui, |ui| {
                    ui.label(egui::RichText::new("Gemini API Keys").size(15.0).strong());
                    ui.add_space(4.0);
                    theme.card_frame(false).show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(
                                "Tempel 1 atau banyak API key (pisahkan dengan baris baru, koma, atau spasi):",
                            )
                            .size(12.0)
                            .color(theme.text_muted),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut self.state.new_api_key_input)
                                .desired_width(f32::INFINITY)
                                .desired_rows(3),
                        );
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.add(theme.primary_button("Tambah Key (Bulk)")).clicked() {
                                let raw = std::mem::take(&mut self.state.new_api_key_input);
                                let added = self.state.add_api_key(raw);
                                self.state.connection_status = Some(format!(
                                    "{added} API key baru ditambahkan (total: {}).",
                                    self.state.config.api_keys.len()
                                ));
                            }
                            if ui
                                .add_enabled(
                                    !self.state.config.api_keys.is_empty(),
                                    theme.secondary_button("Copy Semua Key"),
                                )
                                .clicked()
                            {
                                ctx.copy_text(self.state.export_api_keys_bulk());
                                self.state.connection_status = Some(format!(
                                    "{} API key disalin ke clipboard.",
                                    self.state.config.api_keys.len()
                                ));
                            }
                            if ui
                                .add_enabled(
                                    !self.state.config.api_keys.is_empty(),
                                    theme.danger_button("Hapus Semua"),
                                )
                                .clicked()
                            {
                                self.state.clear_api_keys();
                                self.state.connection_status =
                                    Some("Semua API key dihapus.".to_string());
                            }
                        });

                        let mut remove_key_idx = None;
                        for (idx, k) in self.state.config.api_keys.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!("{}. {}", idx + 1, mask_key(k)));
                                if ui.add(theme.danger_button("Hapus")).clicked() {
                                    remove_key_idx = Some(idx);
                                }
                            });
                        }
                        if let Some(idx) = remove_key_idx {
                            self.state.remove_api_key(idx);
                        }

                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            if ui.add(theme.secondary_button("Test Koneksi")).clicked() {
                                self.test_provider_connection(ctx);
                            }
                            if ui.add(theme.primary_button("Simpan config.json")).clicked() {
                                match self.state.config.save(None) {
                                    Ok(()) => {
                                        self.state.connection_status = Some(
                                            "Konfigurasi tersimpan ke config.json".to_string(),
                                        );
                                    }
                                    Err(e) => {
                                        self.state.connection_status =
                                            Some(format!("Gagal simpan: {e}"));
                                    }
                                }
                            }
                        });

                        if let Some(status) = &self.state.connection_status {
                            ui.add_space(6.0);
                            theme.pill(ui, status, theme.accent_blue);
                        }
                    });
                });
            });
        });
    }

    fn render_tab_validator(&mut self, ui: &mut egui::Ui, theme: &TrelloTheme) {
        theme.column_frame().show(ui, |ui| {
            theme.card_frame(false).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.add(theme.secondary_button("Pilih File EPUB...")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("EPUB", &["epub"])
                            .pick_file()
                        {
                            self.state.validator_epub_path = Some(path);
                        }
                    }
                    if let Some(p) = &self.state.validator_epub_path {
                        ui.label(p.display().to_string());
                    }
                    if ui.add(theme.primary_button("Jalankan Validasi")).clicked() {
                        self.state.run_validation(true);
                    }
                });
            });

            ui.add_space(8.0);
            theme.card_frame(false).show(ui, |ui| {
                if let Some(report) = &self.state.validation_report {
                    let (status_text, color) = if report.is_valid {
                        ("PASS (VALID EPUB)", theme.label_green)
                    } else {
                        ("FAIL (INVALID EPUB)", theme.label_red)
                    };
                    theme.pill(ui, status_text, color);
                    ui.add_space(6.0);
                    egui::ScrollArea::vertical()
                        .id_salt("validator_scroll")
                        .max_height(380.0)
                        .show(ui, |ui| {
                            ui.monospace(report.format_summary());
                        });
                } else {
                    ui.label("Pilih file EPUB lalu klik 'Jalankan Validasi'.");
                }
            });
        });
    }
}
