#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod state;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

use eframe::egui;
use epub_core::config::mask_key;
use epub_core::{
    compute_file_hash, create_translator, ChannelCallback, CheckpointManager, OnChapterFailure,
    Provider, RotateStrategy, TranslateOptions, TranslationEvent, TranslationRunner,
};
use state::{ActiveTab, AppState};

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

        if self.state.dark_mode {
            ctx.set_visuals(egui::Visuals::dark());
        } else {
            ctx.set_visuals(egui::Visuals::light());
        }

        egui::TopBottomPanel::top("top_nav").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Epubify");
                ui.separator();
                ui.selectable_value(
                    &mut self.state.active_tab,
                    ActiveTab::Translate,
                    "1. Penerjemahan",
                );
                ui.selectable_value(
                    &mut self.state.active_tab,
                    ActiveTab::Bilingual,
                    "2. Editor Bilingual",
                );
                ui.selectable_value(
                    &mut self.state.active_tab,
                    ActiveTab::Glossary,
                    "3. Glosarium",
                );
                ui.selectable_value(
                    &mut self.state.active_tab,
                    ActiveTab::Settings,
                    "4. Pengaturan & API",
                );
                ui.selectable_value(
                    &mut self.state.active_tab,
                    ActiveTab::Validator,
                    "5. Validasi EPUB",
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let label = if self.state.dark_mode {
                        "Tema Terang"
                    } else {
                        "Tema Gelap"
                    };
                    if ui.button(label).clicked() {
                        self.state.dark_mode = !self.state.dark_mode;
                    }
                });
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| match self.state.active_tab {
            ActiveTab::Translate => self.render_tab_translate(ui, ctx),
            ActiveTab::Bilingual => self.render_tab_bilingual(ui),
            ActiveTab::Glossary => self.render_tab_glossary(ui),
            ActiveTab::Settings => self.render_tab_settings(ui, ctx),
            ActiveTab::Validator => self.render_tab_validator(ui),
        });
    }
}

impl EpubifyApp {
    fn render_tab_translate(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            if ui.button("Pilih File EPUB...").clicked() {
                self.open_epub_file();
            }
            if let Some(p) = &self.state.epub_path {
                ui.label(format!("Sumber: {}", p.display()));
            } else {
                ui.label("Belum ada file EPUB dipilih.");
            }
        });

        ui.separator();

        if let Some(info) = &self.state.inspection {
            ui.horizontal(|ui| {
                if let Some(tex) = &self.cover_texture {
                    ui.image((tex.id(), egui::vec2(96.0, 140.0)));
                }
                ui.vertical(|ui| {
                    ui.heading(&info.title);
                    ui.label(format!("Penulis: {}", info.creator));
                    ui.label(format!(
                        "Bahasa: {} | Bab: {} | Segmen: {} | Karakter: {}",
                        info.language,
                        info.chapters.len(),
                        info.total_segments,
                        info.total_chars
                    ));
                });
            });
            ui.separator();
        }

        ui.horizontal(|ui| {
            if ui.button("Pilih Semua").clicked() {
                self.state.select_all_chapters(true);
            }
            if ui.button("Hapus Pilihan").clicked() {
                self.state.select_all_chapters(false);
            }
            ui.checkbox(&mut self.state.resume_enabled, "Resume Checkpoint");
            ui.checkbox(&mut self.state.retry_failed_enabled, "Retry Failed");
        });

        egui::ScrollArea::vertical()
            .id_salt("chapters_scroll")
            .max_height(210.0)
            .show(ui, |ui| {
                egui::Grid::new("chapters_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Pilih");
                        ui.strong("#");
                        ui.strong("File Bab");
                        ui.strong("Segmen");
                        ui.strong("Karakter");
                        ui.strong("Status");
                        ui.end_row();

                        for ch in &mut self.state.chapters {
                            ui.checkbox(&mut ch.selected, "");
                            ui.label(ch.index.to_string());
                            ui.label(&ch.href);
                            ui.label(ch.segment_count.to_string());
                            ui.label(ch.char_count.to_string());
                            ui.label(&ch.status);
                            ui.end_row();
                        }
                    });
            });

        ui.separator();

        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.state.is_running, egui::Button::new("Dry Run"))
                .clicked()
            {
                if let Some(path) = &self.state.epub_path {
                    let filter = self.state.selected_chapter_filter();
                    match TranslationRunner::dry_run(path, &self.state.config, filter.as_deref()) {
                        Ok(stats) => {
                            self.state.dry_run_summary = Some(format!(
                                "Dry Run: {} bab, {} segmen, {} kata, ~{} token, {} batch API",
                                stats.total_chapters,
                                stats.total_segments,
                                stats.total_words,
                                stats.estimated_tokens,
                                stats.total_batches
                            ));
                        }
                        Err(e) => {
                            self.state.push_log(format!("[ERROR] Dry run gagal: {e}"));
                        }
                    }
                }
            }

            if ui
                .add_enabled(!self.state.is_running, egui::Button::new("Mulai Translasi"))
                .clicked()
            {
                self.start_translation(ctx);
            }

            if ui
                .add_enabled(self.state.is_running, egui::Button::new("Stop"))
                .clicked()
            {
                if let Some(flag) = &self.state.stop_flag {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        });

        if let Some(dry) = &self.state.dry_run_summary {
            ui.label(dry);
        }

        ui.add(
            egui::ProgressBar::new(self.state.chapter_progress).text(format!(
                "Progres Bab: {:.0}%",
                self.state.chapter_progress * 100.0
            )),
        );
        ui.add(
            egui::ProgressBar::new(self.state.batch_progress).text(format!(
                "Progres Batch: {:.0}%",
                self.state.batch_progress * 100.0
            )),
        );

        ui.separator();
        ui.strong("Log Aktivitas");
        egui::ScrollArea::vertical()
            .id_salt("logs_scroll")
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &self.state.logs {
                    ui.label(line);
                }
            });
    }

    fn render_tab_bilingual(&mut self, ui: &mut egui::Ui) {
        if self.state.chapters.is_empty() {
            ui.label("Buka file EPUB di Tab 1 terlebih dahulu.");
            return;
        }

        ui.horizontal(|ui| {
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

            if ui.button("Muat Bab").clicked() || next_idx != self.state.selected_bilingual_chapter
            {
                if let Some(cm) = self.active_checkpoint() {
                    if let Err(e) = self.state.load_bilingual_chapter(next_idx, &cm) {
                        self.state.bilingual_status_msg = Some(format!("Error: {e}"));
                    }
                }
            }

            ui.label("Cari:");
            ui.text_edit_singleline(&mut self.state.bilingual_search);

            if ui.button("Simpan Perubahan ke Cache").clicked() {
                if let Some(mut cm) = self.active_checkpoint() {
                    match self.state.save_bilingual_edits_to_checkpoint(&mut cm) {
                        Ok(()) => {
                            self.state.bilingual_status_msg =
                                Some("Perubahan disimpan ke checkpoint.".to_string());
                        }
                        Err(e) => {
                            self.state.bilingual_status_msg = Some(format!("Gagal simpan: {e}"));
                        }
                    }
                }
            }
        });

        if let Some(msg) = &self.state.bilingual_status_msg {
            ui.label(msg);
        }
        ui.separator();

        let indices = self.state.filtered_bilingual_indices();
        egui::ScrollArea::vertical()
            .id_salt("bilingual_scroll")
            .show(ui, |ui| {
                egui::Grid::new("bilingual_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("ID");
                        ui.strong("Teks Sumber");
                        ui.strong("Terjemahan");
                        ui.end_row();

                        for idx in indices {
                            if let Some(row) = self.state.bilingual_rows.get_mut(idx) {
                                ui.label(&row.id);
                                ui.add(
                                    egui::TextEdit::multiline(&mut row.source_text.as_str())
                                        .desired_width(360.0)
                                        .desired_rows(2),
                                );
                                ui.add(
                                    egui::TextEdit::multiline(&mut row.translated_text)
                                        .desired_width(420.0)
                                        .desired_rows(2),
                                );
                                ui.end_row();
                            }
                        }
                    });
            });
    }

    fn render_tab_glossary(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Istilah Sumber:");
            ui.text_edit_singleline(&mut self.state.new_term_source);
            ui.label("Terjemahan:");
            ui.text_edit_singleline(&mut self.state.new_term_target);
            if ui.button("Tambah / Update").clicked() {
                let src = std::mem::take(&mut self.state.new_term_source);
                let tgt = std::mem::take(&mut self.state.new_term_target);
                self.state.add_glossary_term(src, tgt);
            }
        });

        ui.horizontal(|ui| {
            ui.label("Cari:");
            ui.text_edit_singleline(&mut self.state.glossary_search);
            if ui.button("Impor JSON...").clicked() {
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
                            self.state.glossary_status_msg = Some(format!("Gagal impor: {e}"));
                        }
                    }
                }
            }
            if ui.button("Ekspor JSON...").clicked() {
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
                            self.state.glossary_status_msg = Some(format!("Gagal ekspor: {e}"));
                        }
                    }
                }
            }
        });

        if let Some(msg) = &self.state.glossary_status_msg {
            ui.label(msg);
        }

        ui.label("Catatan Gaya & Terjemahan:");
        ui.add(
            egui::TextEdit::multiline(&mut self.state.glossary_notes)
                .desired_width(f32::INFINITY)
                .desired_rows(2),
        );
        ui.separator();

        let indices = self.state.filtered_glossary_indices();
        let mut to_remove = None;
        egui::ScrollArea::vertical()
            .id_salt("glossary_scroll")
            .show(ui, |ui| {
                egui::Grid::new("glossary_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Sumber");
                        ui.strong("Target");
                        ui.strong("Aksi");
                        ui.end_row();

                        for idx in indices {
                            if let Some(row) = self.state.glossary_rows.get_mut(idx) {
                                ui.text_edit_singleline(&mut row.source);
                                ui.text_edit_singleline(&mut row.target);
                                if ui.button("Hapus").clicked() {
                                    to_remove = Some(idx);
                                }
                                ui.end_row();
                            }
                        }
                    });
            });

        if let Some(idx) = to_remove {
            self.state.remove_glossary_term(idx);
        }
    }

    fn render_tab_settings(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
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
            ui.label("Batch Size:");
            ui.add(egui::DragValue::new(&mut self.state.config.batch_size).range(1..=100));
            ui.label("Timeout (s):");
            ui.add(egui::DragValue::new(&mut self.state.config.request_timeout).range(5.0..=600.0));
        });

        ui.horizontal(|ui| {
            ui.label("Strategi Rotasi Key:");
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

        ui.separator();
        ui.strong("Gemini API Keys");
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut self.state.new_api_key_input);
            if ui.button("Tambah Key").clicked() {
                let k = std::mem::take(&mut self.state.new_api_key_input);
                self.state.add_api_key(k);
            }
        });

        let mut remove_key_idx = None;
        for (idx, k) in self.state.config.api_keys.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("{}. {}", idx + 1, mask_key(k)));
                if ui.button("Hapus").clicked() {
                    remove_key_idx = Some(idx);
                }
            });
        }
        if let Some(idx) = remove_key_idx {
            self.state.remove_api_key(idx);
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Test Koneksi").clicked() {
                self.test_provider_connection(ctx);
            }
            if ui.button("Simpan config.json").clicked() {
                match self.state.config.save(None) {
                    Ok(()) => {
                        self.state.connection_status =
                            Some("Konfigurasi tersimpan ke config.json".to_string());
                    }
                    Err(e) => {
                        self.state.connection_status = Some(format!("Gagal simpan: {e}"));
                    }
                }
            }
        });

        if let Some(status) = &self.state.connection_status {
            ui.label(status);
        }
    }

    fn render_tab_validator(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Pilih File EPUB...").clicked() {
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
            if ui.button("Jalankan Validasi").clicked() {
                self.state.run_validation(true);
            }
        });

        ui.separator();
        if let Some(report) = &self.state.validation_report {
            let status_text = if report.is_valid {
                "PASS (VALID EPUB)"
            } else {
                "FAIL (INVALID EPUB)"
            };
            ui.heading(status_text);
            egui::ScrollArea::vertical()
                .id_salt("validator_scroll")
                .show(ui, |ui| {
                    ui.monospace(report.format_summary());
                });
        } else {
            ui.label("Pilih file EPUB lalu klik 'Jalankan Validasi'.");
        }
    }
}
