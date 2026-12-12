use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use epub_core::{
    compute_batch_source_hash_for_config, create_batches, parse_structured_payload, BatchStatus,
    CheckpointManager, Config, EPUBParser, EPUBValidator, EpubInspection, Glossary, LearningNote,
    NoteCategory, Result, TranslationEvent, ValidationReport, XHTMLTextMapper,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActiveTab {
    #[default]
    Translate,
    Bilingual,
    Glossary,
    Settings,
    Validator,
}

#[derive(Debug, Clone)]
pub struct ChapterRowState {
    pub index: usize,
    pub id: String,
    pub href: String,
    pub zip_path: String,
    pub segment_count: usize,
    pub char_count: usize,
    pub selected: bool,
    pub status: String,
}

#[derive(Debug, Clone)]
pub struct BilingualRow {
    pub id: String,
    pub source_text: String,
    pub translated_text: String,
    pub batch_id: String,
    pub source_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlossaryRow {
    pub source: String,
    pub target: String,
}

pub struct AppState {
    pub active_tab: ActiveTab,
    pub dark_mode: bool,

    // Tab 1: Translate & Monitor
    pub epub_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub inspection: Option<EpubInspection>,
    pub chapters: Vec<ChapterRowState>,
    pub total_chapters_in_run: usize,
    pub completed_chapters_in_run: usize,
    pub chapter_progress: f32,
    pub batch_progress: f32,
    pub is_running: bool,
    pub is_paused: bool,
    pub stop_flag: Option<Arc<AtomicBool>>,
    pub dry_run_summary: Option<String>,
    pub logs: Vec<String>,
    pub resume_enabled: bool,
    pub retry_failed_enabled: bool,

    // Tab 2: Bilingual Editor
    pub selected_bilingual_chapter: usize,
    pub bilingual_search: String,
    pub bilingual_rows: Vec<BilingualRow>,
    pub bilingual_status_msg: Option<String>,

    // Tab 3: Glossary
    pub glossary_rows: Vec<GlossaryRow>,
    pub glossary_notes: String,
    pub glossary_search: String,
    pub new_term_source: String,
    pub new_term_target: String,
    pub glossary_status_msg: Option<String>,

    // Tab 4: Settings & API
    pub config: Config,
    pub new_api_key_input: String,
    pub connection_status: Option<String>,

    // Tab 5: Validator
    pub validator_epub_path: Option<PathBuf>,
    pub validation_report: Option<ValidationReport>,
}

impl Default for AppState {
    fn default() -> Self {
        let config = Config::load(None).unwrap_or_default();
        Self {
            active_tab: ActiveTab::Translate,
            dark_mode: true,
            epub_path: None,
            output_path: None,
            inspection: None,
            chapters: Vec::new(),
            total_chapters_in_run: 0,
            completed_chapters_in_run: 0,
            chapter_progress: 0.0,
            batch_progress: 0.0,
            is_running: false,
            is_paused: false,
            stop_flag: None,
            dry_run_summary: None,
            logs: Vec::new(),
            resume_enabled: true,
            retry_failed_enabled: false,
            selected_bilingual_chapter: 0,
            bilingual_search: String::new(),
            bilingual_rows: Vec::new(),
            bilingual_status_msg: None,
            glossary_rows: Vec::new(),
            glossary_notes: String::new(),
            glossary_search: String::new(),
            new_term_source: String::new(),
            new_term_target: String::new(),
            glossary_status_msg: None,
            config,
            new_api_key_input: String::new(),
            connection_status: None,
            validator_epub_path: None,
            validation_report: None,
        }
    }
}

impl AppState {
    pub fn push_log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 500 {
            let drain_count = self.logs.len() - 500;
            self.logs.drain(0..drain_count);
        }
    }

    pub fn load_epub_inspection(&mut self, path: PathBuf, inspection: EpubInspection) {
        self.chapters = inspection
            .chapters
            .iter()
            .map(|c| ChapterRowState {
                index: c.index,
                id: c.id.clone(),
                href: c.href.clone(),
                zip_path: c.zip_path.clone(),
                segment_count: c.segment_count,
                char_count: c.char_count,
                selected: true,
                status: "Pending".to_string(),
            })
            .collect();
        self.epub_path = Some(path.clone());
        self.validator_epub_path = Some(path.clone());
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("translated.epub");
        self.output_path = Some(self.config.output_dir.join(fname));
        self.inspection = Some(inspection);
        self.selected_bilingual_chapter = 0;
        self.bilingual_rows.clear();
    }

    #[allow(dead_code)]
    pub fn toggle_chapter(&mut self, chapter_index: usize, selected: bool) {
        if let Some(ch) = self.chapters.iter_mut().find(|c| c.index == chapter_index) {
            ch.selected = selected;
        }
    }

    pub fn select_all_chapters(&mut self, selected: bool) {
        for ch in &mut self.chapters {
            ch.selected = selected;
        }
    }

    pub fn selected_chapter_filter(&self) -> Option<String> {
        if self.chapters.is_empty() || self.chapters.iter().all(|c| c.selected) {
            return None;
        }
        let ids: Vec<String> = self
            .chapters
            .iter()
            .filter(|c| c.selected)
            .map(|c| c.index.to_string())
            .collect();
        if ids.is_empty() {
            None
        } else {
            Some(ids.join(","))
        }
    }

    pub fn apply_event(&mut self, event: TranslationEvent) {
        match event {
            TranslationEvent::Log { level, message } => {
                self.push_log(format!("[{level}] {message}"));
            }
            TranslationEvent::Start {
                total_chapters,
                total_chars,
                total_segments,
            } => {
                self.total_chapters_in_run = total_chapters;
                self.completed_chapters_in_run = 0;
                self.chapter_progress = 0.0;
                self.batch_progress = 0.0;
                self.push_log(format!(
                    "Mulai translasi: {total_chapters} bab, {total_segments} segmen, {total_chars} karakter."
                ));
            }
            TranslationEvent::ChapterStart {
                chapter_idx,
                chapter_title,
                total_batches,
            } => {
                self.batch_progress = 0.0;
                if let Some(ch) = self.chapters.iter_mut().find(|c| c.index == chapter_idx) {
                    ch.status = "In Progress".to_string();
                }
                self.push_log(format!(
                    "Bab {chapter_idx} ({chapter_title}): {total_batches} batch"
                ));
            }
            TranslationEvent::BatchComplete {
                chapter_idx,
                batch_idx,
                total_batches,
                translated_count,
                is_cache,
            } => {
                if total_batches > 0 {
                    self.batch_progress = (batch_idx as f32) / (total_batches as f32);
                }
                let src = if is_cache { "cache" } else { "API" };
                self.push_log(format!(
                    "Bab {chapter_idx} batch {batch_idx}/{total_batches}: {translated_count} segmen ({src})"
                ));
            }
            TranslationEvent::ChapterComplete {
                chapter_idx,
                chapter_title,
            } => {
                self.completed_chapters_in_run += 1;
                if self.total_chapters_in_run > 0 {
                    self.chapter_progress = (self.completed_chapters_in_run as f32)
                        / (self.total_chapters_in_run as f32);
                }
                if let Some(ch) = self.chapters.iter_mut().find(|c| c.index == chapter_idx) {
                    ch.status = "Completed".to_string();
                }
                self.push_log(format!("Bab {chapter_idx} ({chapter_title}) selesai."));
            }
            TranslationEvent::ChapterFailed {
                chapter_idx,
                chapter_title,
                error_message,
            } => {
                if let Some(ch) = self.chapters.iter_mut().find(|c| c.index == chapter_idx) {
                    ch.status = "Failed".to_string();
                }
                self.push_log(format!(
                    "[ERROR] Bab {chapter_idx} ({chapter_title}) gagal: {error_message}"
                ));
            }
            TranslationEvent::QuotaWarning {
                message,
                checkpoint_path,
            } => {
                self.is_running = false;
                self.push_log(format!(
                    "[QUOTA] {message} (Checkpoint: {})",
                    checkpoint_path.display()
                ));
            }
            TranslationEvent::Complete {
                output_path,
                elapsed_seconds,
                failed_chapters,
            } => {
                self.is_running = false;
                self.is_paused = false;
                self.chapter_progress = 1.0;
                self.batch_progress = 1.0;
                let out_str = output_path
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "-".to_string());
                self.push_log(format!(
                    "Selesai dalam {elapsed_seconds:.2}s (gagal: {failed_chapters}). Output: {out_str}"
                ));
            }
        }
    }

    // --- Tab 2: Bilingual Editor ---

    pub fn filtered_bilingual_indices(&self) -> Vec<usize> {
        let q = self.bilingual_search.trim().to_ascii_lowercase();
        if q.is_empty() {
            return (0..self.bilingual_rows.len()).collect();
        }
        self.bilingual_rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                r.id.to_ascii_lowercase().contains(&q)
                    || r.source_text.to_ascii_lowercase().contains(&q)
                    || r.translated_text.to_ascii_lowercase().contains(&q)
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn load_bilingual_chapter(
        &mut self,
        chapter_pos: usize,
        checkpoint: &CheckpointManager,
    ) -> Result<()> {
        let Some(epub_path) = &self.epub_path else {
            return Ok(());
        };
        let Some(ch) = self.chapters.get(chapter_pos) else {
            return Ok(());
        };

        let parser = EPUBParser::new(epub_path)?;
        let raw_bytes = parser.read_zip_file(&ch.zip_path)?;
        let (_, segments) = XHTMLTextMapper::new(true).extract_segments(&raw_bytes)?;
        let batches = create_batches(
            &segments,
            self.config.batch_size,
            self.config.max_batch_chars,
        );

        let mut rows = Vec::with_capacity(segments.len());
        for (b_idx, batch) in batches.iter().enumerate() {
            let batch_id = format!("b{:04}", b_idx + 1);
            let source_hash = compute_batch_source_hash_for_config(batch, &self.config);
            let cached = checkpoint.get_batch_translations(&ch.href, &batch_id);
            for seg in batch {
                let translated = cached
                    .and_then(|m| m.get(&seg.id))
                    .cloned()
                    .unwrap_or_default();
                rows.push(BilingualRow {
                    id: seg.id.clone(),
                    source_text: seg.inner_html.clone(),
                    translated_text: translated,
                    batch_id: batch_id.clone(),
                    source_hash: source_hash.clone(),
                });
            }
        }

        self.selected_bilingual_chapter = chapter_pos;
        self.bilingual_rows = rows;
        Ok(())
    }

    pub fn save_bilingual_edits_to_checkpoint(
        &self,
        checkpoint: &mut CheckpointManager,
    ) -> Result<()> {
        let Some(ch) = self.chapters.get(self.selected_bilingual_chapter) else {
            return Ok(());
        };
        let href = &ch.href;
        checkpoint.register_chapter(href, &ch.id, self.bilingual_rows.len())?;

        // Group rows by batch_id
        let mut by_batch: BTreeMap<String, Vec<&BilingualRow>> = BTreeMap::new();
        for row in &self.bilingual_rows {
            by_batch.entry(row.batch_id.clone()).or_default().push(row);
        }

        for (batch_id, rows) in by_batch {
            let item_ids: Vec<String> = rows.iter().map(|r| r.id.clone()).collect();
            let source_hash = rows
                .first()
                .map(|r| r.source_hash.clone())
                .unwrap_or_default();
            let mut map = HashMap::new();
            for r in &rows {
                if !r.translated_text.trim().is_empty() {
                    map.insert(r.id.clone(), r.translated_text.clone());
                }
            }
            if map.len() == item_ids.len() {
                checkpoint.record_batch_success(href, &batch_id, item_ids, &source_hash, map)?;
            } else if let Some(ch_rec) = checkpoint.chapters.get_mut(href) {
                if let Some(b_rec) = ch_rec.batches.get_mut(&batch_id) {
                    b_rec.translated_texts = map;
                    b_rec.status = BatchStatus::InProgress;
                    checkpoint.save()?;
                }
            }
        }

        Ok(())
    }

    // --- Tab 3: Glossary ---

    pub fn add_glossary_term(&mut self, source: String, target: String) {
        let src = source.trim().to_string();
        let tgt = target.trim().to_string();
        if src.is_empty() || tgt.is_empty() {
            return;
        }
        if let Some(existing) = self.glossary_rows.iter_mut().find(|r| r.source == src) {
            existing.target = tgt;
        } else {
            self.glossary_rows.push(GlossaryRow {
                source: src,
                target: tgt,
            });
        }
    }

    pub fn remove_glossary_term(&mut self, index: usize) {
        if index < self.glossary_rows.len() {
            self.glossary_rows.remove(index);
        }
    }

    pub fn filtered_glossary_indices(&self) -> Vec<usize> {
        let q = self.glossary_search.trim().to_ascii_lowercase();
        if q.is_empty() {
            return (0..self.glossary_rows.len()).collect();
        }
        self.glossary_rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                r.source.to_ascii_lowercase().contains(&q)
                    || r.target.to_ascii_lowercase().contains(&q)
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn to_glossary(&self) -> Glossary {
        let mut terms = BTreeMap::new();
        for row in &self.glossary_rows {
            if !row.source.trim().is_empty() && !row.target.trim().is_empty() {
                terms.insert(row.source.trim().to_string(), row.target.trim().to_string());
            }
        }
        Glossary::new(terms, self.glossary_notes.clone())
    }

    pub fn load_from_glossary(&mut self, glossary: &Glossary) {
        self.glossary_rows = glossary
            .terms
            .iter()
            .map(|(k, v)| GlossaryRow {
                source: k.clone(),
                target: v.clone(),
            })
            .collect();
        self.glossary_notes = glossary.notes.clone();
    }

    pub fn export_glossary_json(&self, path: &Path) -> Result<()> {
        let glossary = self.to_glossary();
        let json = serde_json::to_string_pretty(&glossary)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    pub fn import_glossary_json(&mut self, path: &Path) -> Result<()> {
        let glossary = Glossary::load(path)?;
        self.load_from_glossary(&glossary);
        Ok(())
    }

    /// Extract deduplicated vocabulary, phrasal verb, and idiom notes from a checkpoint.
    pub fn extract_vocabulary_notes(checkpoint: &CheckpointManager) -> Vec<LearningNote> {
        let mut seen = HashSet::new();
        let mut notes = Vec::new();
        let mut hrefs: Vec<&String> = checkpoint.chapters().keys().collect();
        hrefs.sort();

        for href in hrefs {
            let ch = &checkpoint.chapters()[href];
            let mut batch_ids: Vec<&String> = ch.batches.keys().collect();
            batch_ids.sort();
            for bid in batch_ids {
                let batch = &ch.batches[bid];
                if batch.status != BatchStatus::Completed {
                    continue;
                }
                let mut seg_ids: Vec<&String> = batch.translated_texts.keys().collect();
                seg_ids.sort();
                for sid in seg_ids {
                    if let Some(payload) = parse_structured_payload(&batch.translated_texts[sid]) {
                        for item in payload.items {
                            for note in item.notes {
                                if !matches!(
                                    note.category,
                                    NoteCategory::Vocabulary
                                        | NoteCategory::PhrasalVerb
                                        | NoteCategory::Idiom
                                ) {
                                    continue;
                                }
                                let key = note.expression.trim().to_ascii_lowercase();
                                if !key.is_empty() && seen.insert(key) {
                                    notes.push(note);
                                }
                            }
                        }
                    }
                }
            }
        }
        notes
    }

    /// Export extracted vocabulary/phrasal-verb/idiom notes to a CSV file.
    pub fn export_vocabulary_csv(path: &Path, checkpoint: &CheckpointManager) -> Result<usize> {
        let notes = Self::extract_vocabulary_notes(checkpoint);
        let mut csv = String::from("Category,Expression,Explanation,Example,ExampleTranslation\n");
        for n in &notes {
            let row = [
                csv_escape(n.category.label()),
                csv_escape(n.expression.trim()),
                csv_escape(n.explanation.trim()),
                csv_escape(n.example.as_deref().unwrap_or("").trim()),
                csv_escape(n.example_translation.as_deref().unwrap_or("").trim()),
            ]
            .join(",");
            csv.push_str(&row);
            csv.push('\n');
        }
        std::fs::write(path, csv)?;
        Ok(notes.len())
    }

    // --- Tab 4: Settings ---

    pub fn add_api_key(&mut self, key: String) -> usize {
        let mut added = 0usize;
        for token in key.replace([',', ';'], " ").split_whitespace() {
            let clean = token.trim().to_string();
            if !clean.is_empty() && !self.config.api_keys.contains(&clean) {
                self.config.api_keys.push(clean);
                added += 1;
            }
        }
        added
    }

    pub fn export_api_keys_bulk(&self) -> String {
        self.config.api_keys.join("\n")
    }

    pub fn clear_api_keys(&mut self) {
        self.config.api_keys.clear();
    }

    pub fn remove_api_key(&mut self, idx: usize) {
        if idx < self.config.api_keys.len() {
            self.config.api_keys.remove(idx);
        }
    }

    // --- Tab 5: Validator ---

    pub fn run_validation(&mut self, run_calibre: bool) {
        if let Some(path) = &self.validator_epub_path {
            self.validation_report = Some(EPUBValidator::new(path).validate(run_calibre));
        }
    }
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epub_core::TranslationRunner;

    fn sample_epub_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sample_novel.epub")
    }

    #[test]
    fn test_gui_state_chapter_selection_and_filter() {
        let mut state = AppState::default();
        let path = sample_epub_path();
        let inspection = TranslationRunner::inspect_epub(&path).expect("inspect");
        state.load_epub_inspection(path, inspection);

        assert!(state.chapters.len() >= 3);
        assert_eq!(state.selected_chapter_filter(), None);

        // Uncheck chapter 2
        let ch2_idx = state.chapters[1].index;
        state.toggle_chapter(ch2_idx, false);
        let filter = state.selected_chapter_filter().expect("partial filter");
        assert!(!filter.split(',').any(|s| s == ch2_idx.to_string()));

        // Test bilingual search filter
        state.bilingual_rows = vec![
            BilingualRow {
                id: "s0001".into(),
                source_text: "Mr. Thomas Finch arrived in London.".into(),
                translated_text: "Tuan Thomas Finch tiba di London.".into(),
                batch_id: "b0001".into(),
                source_hash: "h1".into(),
            },
            BilingualRow {
                id: "s0002".into(),
                source_text: "Clara opened the wooden chest.".into(),
                translated_text: "Clara membuka peti kayu.".into(),
                batch_id: "b0001".into(),
                source_hash: "h1".into(),
            },
        ];
        state.bilingual_search = "clara".into();
        assert_eq!(state.filtered_bilingual_indices(), vec![1]);
    }

    #[test]
    fn test_gui_glossary_crud_and_export() {
        let mut state = AppState::default();
        state.add_glossary_term("Kael".into(), "Kael".into());
        state.add_glossary_term("Guild".into(), "Serikat".into());
        state.glossary_notes = "Gaya sastra".into();

        assert_eq!(state.glossary_rows.len(), 2);
        let g = state.to_glossary();
        assert_eq!(g.len(), 2);
        assert_eq!(g.terms.get("Guild").map(String::as_str), Some("Serikat"));

        let tmp = tempfile::tempdir().expect("tempdir");
        let export_path = tmp.path().join("exported_glossary.json");
        state.export_glossary_json(&export_path).expect("export");

        state.remove_glossary_term(0);
        assert_eq!(state.glossary_rows.len(), 1);

        state.import_glossary_json(&export_path).expect("import");
        assert_eq!(state.glossary_rows.len(), 2);
        assert_eq!(state.glossary_notes, "Gaya sastra");
    }

    #[test]
    fn test_gui_bilingual_edit_updates_checkpoint() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = sample_epub_path();
        let inspection = TranslationRunner::inspect_epub(&path).expect("inspect");

        let mut state = AppState::default();
        state.load_epub_inspection(path, inspection);

        let mut cm =
            CheckpointManager::new("epub_test", "gemini-2.5-flash", "none", Some(tmp.path()));
        state
            .load_bilingual_chapter(0, &cm)
            .expect("load chapter 0");
        assert!(!state.bilingual_rows.is_empty());

        for row in &mut state.bilingual_rows {
            row.translated_text = format!("Terjemahan {}", row.id);
        }

        state
            .save_bilingual_edits_to_checkpoint(&mut cm)
            .expect("save edits");

        let reloaded =
            CheckpointManager::new("epub_test", "gemini-2.5-flash", "none", Some(tmp.path()));
        let href = &state.chapters[0].href;
        let cached = reloaded
            .get_batch_translations(href, "b0001")
            .expect("b0001 should be completed in checkpoint");
        assert_eq!(
            cached.get(&state.bilingual_rows[0].id).map(String::as_str),
            Some(state.bilingual_rows[0].translated_text.as_str())
        );
    }

    #[test]
    fn test_gui_vocabulary_export_filters_and_dedups() {
        use epub_core::{
            encode_structured_payload, StructuredSegmentPayload, StructuredUnit,
        };

        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cm = CheckpointManager::new("epub_vocab", "gemini-3.5-flash-lite", "none", Some(tmp.path()));
        cm.register_chapter("ch1.xhtml", "ch1", 1).expect("reg");

        let payload = encode_structured_payload(&StructuredSegmentPayload {
            items: vec![StructuredUnit {
                orig: "He gave up by dint of trying.".into(),
                trans: "Dia menyerah karena terus mencoba.".into(),
                notes: vec![
                    LearningNote {
                        category: NoteCategory::PhrasalVerb,
                        expression: "give up".into(),
                        explanation: "Berhenti melakukan sesuatu.".into(),
                        example: Some("Never give up.".into()),
                        example_translation: Some("Jangan pernah menyerah.".into()),
                    },
                    LearningNote {
                        category: NoteCategory::Grammar,
                        expression: "Past Simple".into(),
                        explanation: "Bentuk lampau.".into(),
                        example: None,
                        example_translation: None,
                    },
                    LearningNote {
                        category: NoteCategory::Idiom,
                        expression: "by dint of".into(),
                        explanation: "Melalui atau berkat sesuatu.".into(),
                        example: None,
                        example_translation: None,
                    },
                    LearningNote {
                        category: NoteCategory::Vocabulary,
                        expression: "Give Up".into(), // duplicate case-insensitive
                        explanation: "Duplikat.".into(),
                        example: None,
                        example_translation: None,
                    },
                ],
                note: None,
            }],
        });

        let mut map = HashMap::new();
        map.insert("s0001".to_string(), payload);
        cm.record_batch_success("ch1.xhtml", "b0001", vec!["s0001".into()], "h1", map)
            .expect("record");

        let csv_path = tmp.path().join("vocab.csv");
        let count = AppState::export_vocabulary_csv(&csv_path, &cm).expect("export csv");
        assert_eq!(count, 2);
        let csv_content = std::fs::read_to_string(&csv_path).expect("read csv");
        assert!(csv_content.contains("Phrasal Verb,give up,Berhenti melakukan sesuatu."));
        assert!(csv_content.contains("Idiom,by dint of,Melalui atau berkat sesuatu."));
        assert!(!csv_content.contains("Past Simple"));
    }
}
