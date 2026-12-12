use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::checkpoint::{compute_content_hash, compute_file_hash, CheckpointManager};
use crate::config::{Config, OnChapterFailure, Provider};
use crate::epub::{parse_chapter_filter, EPUBBuilder, EPUBParser};
use crate::error::{EpubError, Result};
use crate::glossary::Glossary;
use crate::text_mapper::{validate_inline_markup, TranslatableSegment, XHTMLTextMapper};
use crate::translator::{
    create_batches, extract_context_preview, parse_structured_payload, SegmentInput, Translator,
};
use crate::validator::{EPUBValidator, ValidationReport};

/// Real-time events emitted during translation.
#[derive(Debug, Clone)]
pub enum TranslationEvent {
    Log {
        level: String,
        message: String,
    },
    Start {
        total_chapters: usize,
        total_chars: usize,
        total_segments: usize,
    },
    ChapterStart {
        chapter_idx: usize,
        chapter_title: String,
        total_batches: usize,
    },
    BatchComplete {
        chapter_idx: usize,
        batch_idx: usize,
        total_batches: usize,
        translated_count: usize,
        is_cache: bool,
    },
    ChapterComplete {
        chapter_idx: usize,
        chapter_title: String,
    },
    ChapterFailed {
        chapter_idx: usize,
        chapter_title: String,
        error_message: String,
    },
    QuotaWarning {
        message: String,
        checkpoint_path: PathBuf,
    },
    Complete {
        output_path: Option<PathBuf>,
        elapsed_seconds: f64,
        failed_chapters: usize,
    },
}

/// Callback trait for receiving real-time [`TranslationEvent`]s.
pub trait TranslationCallback: Send + Sync {
    fn on_event(&self, event: TranslationEvent);
}

/// No-op callback for headless/test runs.
#[derive(Debug, Default)]
pub struct NoopCallback;

impl TranslationCallback for NoopCallback {
    fn on_event(&self, _event: TranslationEvent) {}
}

/// Channel-backed callback for GUI or async consumers.
pub struct ChannelCallback {
    tx: std::sync::mpsc::Sender<TranslationEvent>,
}

impl ChannelCallback {
    pub fn new(tx: std::sync::mpsc::Sender<TranslationEvent>) -> Self {
        Self { tx }
    }
}

impl TranslationCallback for ChannelCallback {
    fn on_event(&self, event: TranslationEvent) {
        let _ = self.tx.send(event);
    }
}

/// Metadata for a single spine chapter.
#[derive(Debug, Clone)]
pub struct ChapterInfo {
    pub index: usize,
    pub id: String,
    pub href: String,
    pub zip_path: String,
    pub segment_count: usize,
    pub char_count: usize,
}

/// Summary of an inspected EPUB file.
#[derive(Debug, Clone)]
pub struct EpubInspection {
    pub title: String,
    pub creator: String,
    pub language: String,
    pub identifier: String,
    pub description: Option<String>,
    pub chapters: Vec<ChapterInfo>,
    pub cover_bytes: Option<Vec<u8>>,
    pub cover_mime: Option<String>,
    pub total_segments: usize,
    pub total_chars: usize,
}

/// Statistics computed by `--dry-run` without calling any translation API.
#[derive(Debug, Clone)]
pub struct DryRunStats {
    pub total_chapters: usize,
    pub total_segments: usize,
    pub total_words: usize,
    pub total_chars: usize,
    pub estimated_tokens: usize,
    pub total_batches: usize,
    pub model: String,
    pub provider: Provider,
}

/// Options controlling a [`TranslationRunner::translate_book`] run.
#[derive(Debug, Clone, Default)]
pub struct TranslateOptions {
    pub chapter_filter: Option<String>,
    pub resume: bool,
    pub retry_failed: bool,
    pub run_validation: bool,
    pub run_calibre: bool,
    pub stop_flag: Option<Arc<AtomicBool>>,
}

/// Outcome of a [`TranslationRunner::translate_book`] run.
#[derive(Debug, Clone)]
pub struct TranslationResult {
    pub output_path: Option<PathBuf>,
    pub completed_chapters: usize,
    pub failed_chapters: usize,
    pub elapsed_seconds: f64,
    pub validation_report: Option<ValidationReport>,
    pub checkpoint_path: PathBuf,
}

/// Unified translation orchestrator for CLI, GUI, and tests.
pub struct TranslationRunner;

impl TranslationRunner {
    /// Inspect an EPUB file and extract metadata, chapter list, and cover image.
    pub fn inspect_epub(input_path: &Path) -> Result<EpubInspection> {
        let parser = EPUBParser::new(input_path)?;
        let book = parser.parse()?;
        let mapper = XHTMLTextMapper::new(true);

        let mut chapters = Vec::with_capacity(book.spine.len());
        let mut total_segments = 0usize;
        let mut total_chars = 0usize;

        for item in &book.spine {
            let zip_path = item.manifest_item.full_zip_path.clone();
            let raw_bytes = parser.read_zip_file(&zip_path)?;
            let (_, segments) = mapper.extract_segments(&raw_bytes)?;
            let char_count: usize = segments.iter().map(|s| s.char_count).sum();
            let seg_count = segments.len();

            total_segments += seg_count;
            total_chars += char_count;

            chapters.push(ChapterInfo {
                index: item.index,
                id: item.manifest_item.id.clone(),
                href: item.manifest_item.href.clone(),
                zip_path,
                segment_count: seg_count,
                char_count,
            });
        }

        // Cover image lookup
        let mut cover_bytes = None;
        let mut cover_mime = None;
        for m_item in book.manifest.values() {
            let is_prop_cover = m_item
                .properties
                .as_deref()
                .is_some_and(|p| p.split_whitespace().any(|t| t == "cover-image"));
            let is_named_cover = (m_item.id.to_ascii_lowercase().contains("cover")
                || m_item.href.to_ascii_lowercase().contains("cover"))
                && m_item.media_type.starts_with("image/");

            if is_prop_cover || is_named_cover {
                if let Ok(bytes) = parser.read_zip_file(&m_item.full_zip_path) {
                    cover_bytes = Some(bytes);
                    cover_mime = Some(m_item.media_type.clone());
                    break;
                }
            }
        }

        let opf_str = String::from_utf8_lossy(&book.opf_bytes);
        let creator = roxmltree::Document::parse_with_options(
            &opf_str,
            roxmltree::ParsingOptions {
                allow_dtd: true,
                ..Default::default()
            },
        )
        .ok()
        .and_then(|doc| {
            doc.descendants()
                .find(|n| n.is_element() && n.tag_name().name() == "creator")
                .and_then(|n| n.text())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "Unknown".to_string());

        Ok(EpubInspection {
            title: book.title,
            creator,
            language: book.language,
            identifier: book.identifier,
            description: book.description,
            chapters,
            cover_bytes,
            cover_mime,
            total_segments,
            total_chars,
        })
    }

    /// Compute word, character, token, and API batch estimates without making API calls.
    pub fn dry_run(
        input_path: &Path,
        config: &Config,
        chapter_filter: Option<&str>,
    ) -> Result<DryRunStats> {
        let parser = EPUBParser::new(input_path)?;
        let book = parser.parse()?;
        let target_spine = parse_chapter_filter(chapter_filter, &book.spine);
        let mapper = XHTMLTextMapper::new(true);

        let mut all_segments = Vec::new();
        let mut total_batches = 0usize;

        for item in &target_spine {
            let raw_bytes = parser.read_zip_file(&item.manifest_item.full_zip_path)?;
            let (_, segments) = mapper.extract_segments(&raw_bytes)?;
            let batches = create_batches(&segments, config.batch_size, config.max_batch_chars);
            total_batches += batches.len();
            all_segments.extend(segments);
        }

        let total_segments = all_segments.len();
        let total_chars: usize = all_segments.iter().map(|s| s.char_count).sum();
        let total_words: usize = all_segments
            .iter()
            .map(|s| s.plain_text.split_whitespace().count())
            .sum();
        let estimated_tokens = ((total_words as f64) * 1.33).round() as usize;

        Ok(DryRunStats {
            total_chapters: target_spine.len(),
            total_segments,
            total_words,
            total_chars,
            estimated_tokens,
            total_batches,
            model: config.model.clone(),
            provider: config.provider,
        })
    }

    /// Orchestrate end-to-end EPUB translation with checkpointing, building, and validation.
    pub async fn translate_book(
        input_path: &Path,
        output_path: Option<&Path>,
        config: &Config,
        glossary: Option<&Glossary>,
        translator: &dyn Translator,
        options: TranslateOptions,
        callback: &dyn TranslationCallback,
    ) -> Result<TranslationResult> {
        let start_time = Instant::now();
        let parser = EPUBParser::new(input_path)?;
        let book = parser.parse()?;
        let target_spine = parse_chapter_filter(options.chapter_filter.as_deref(), &book.spine);

        let epub_hash = compute_file_hash(input_path)?;
        let glossary_hash = glossary.map_or_else(|| "none".to_string(), Glossary::hash);
        let mut checkpoint = CheckpointManager::new(
            epub_hash,
            &config.model,
            glossary_hash,
            Some(&config.checkpoint_dir),
        );

        let mapper = XHTMLTextMapper::new(true);

        // Pre-scan totals for progress reporting
        let mut total_segments = 0usize;
        let mut total_chars = 0usize;
        let mut chapter_parsed = Vec::with_capacity(target_spine.len());

        for item in &target_spine {
            let raw_bytes = parser.read_zip_file(&item.manifest_item.full_zip_path)?;
            let (doc, segments) = mapper.extract_segments(&raw_bytes)?;
            total_segments += segments.len();
            total_chars += segments.iter().map(|s| s.char_count).sum::<usize>();
            chapter_parsed.push((item, doc, segments));
        }

        callback.on_event(TranslationEvent::Start {
            total_chapters: target_spine.len(),
            total_chars,
            total_segments,
        });

        let mut modified_files: HashMap<String, Vec<u8>> = HashMap::new();
        let mut completed_chapters = 0usize;
        let mut failed_chapters = 0usize;

        for (item, doc, segments) in chapter_parsed {
            if options
                .stop_flag
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                callback.on_event(TranslationEvent::Log {
                    level: "WARN".to_string(),
                    message: "Translation stopped by user.".to_string(),
                });
                break;
            }

            let href = item.manifest_item.href.clone();
            let zip_path = item.manifest_item.full_zip_path.clone();

            if options.retry_failed && checkpoint.is_chapter_completed(&href) {
                completed_chapters += 1;
                continue;
            }

            checkpoint.register_chapter(&href, &item.idref, segments.len())?;
            let batches = create_batches(&segments, config.batch_size, config.max_batch_chars);
            let total_batches = batches.len();

            callback.on_event(TranslationEvent::ChapterStart {
                chapter_idx: item.index,
                chapter_title: href.clone(),
                total_batches,
            });

            let mut chapter_translations: HashMap<String, String> = HashMap::new();
            let mut chapter_ok = true;
            let mut prev_context: Option<String> = None;

            for (batch_idx, batch) in batches.iter().enumerate() {
                let batch_id = format!("b{:04}", batch_idx + 1);
                let item_ids: Vec<String> = batch.iter().map(|s| s.id.clone()).collect();
                let source_hash = compute_batch_source_hash_for_config(batch, config);

                if (options.resume || options.retry_failed)
                    && checkpoint.is_batch_completed(&href, &batch_id, &source_hash)
                {
                    if let Some(cached) = checkpoint.get_batch_translations(&href, &batch_id) {
                        for (k, v) in cached {
                            chapter_translations.insert(k.clone(), v.clone());
                        }
                        prev_context = batch
                            .last()
                            .and_then(|s| cached.get(&s.id))
                            .map(|v| extract_context_preview(v));

                        callback.on_event(TranslationEvent::BatchComplete {
                            chapter_idx: item.index,
                            batch_idx: batch_idx + 1,
                            total_batches,
                            translated_count: cached.len(),
                            is_cache: true,
                        });
                        continue;
                    }
                }

                let inputs: Vec<SegmentInput> = batch.iter().map(SegmentInput::from).collect();
                let mut res = translator
                    .translate_batch(&inputs, prev_context.as_deref())
                    .await;

                if res.is_err() && config.on_chapter_failure == OnChapterFailure::Retry {
                    if config.chapter_retry_cooldown > 0.0 {
                        tokio::time::sleep(Duration::from_secs_f64(
                            config.chapter_retry_cooldown.min(5.0),
                        ))
                        .await;
                    }
                    res = translator
                        .translate_batch(&inputs, prev_context.as_deref())
                        .await;
                }

                if let Ok(ref first_map) = res {
                    let (has_altered_links, _) = find_batch_markup_warnings(batch, first_map);
                    if has_altered_links {
                        callback.on_event(TranslationEvent::Log {
                            level: "WARN".to_string(),
                            message: format!(
                                "Chapter {href} {batch_id}: <a href> link attribute altered; retrying batch once."
                            ),
                        });
                        if let Ok(retry_map) = translator
                            .translate_batch(&inputs, prev_context.as_deref())
                            .await
                        {
                            res = Ok(retry_map);
                        }
                    }
                }

                match res {
                    Ok(translated_map) => {
                        let (_, markup_warnings) =
                            find_batch_markup_warnings(batch, &translated_map);
                        for warn_msg in markup_warnings {
                            callback.on_event(TranslationEvent::Log {
                                level: "WARN".to_string(),
                                message: format!("Chapter {href} {batch_id}: {warn_msg}"),
                            });
                        }
                        let count = translated_map.len();
                        prev_context = batch
                            .last()
                            .and_then(|s| translated_map.get(&s.id))
                            .map(|v| extract_context_preview(v));
                        for (k, v) in &translated_map {
                            chapter_translations.insert(k.clone(), v.clone());
                        }
                        checkpoint.record_batch_success(
                            &href,
                            &batch_id,
                            item_ids,
                            &source_hash,
                            translated_map,
                        )?;
                        callback.on_event(TranslationEvent::BatchComplete {
                            chapter_idx: item.index,
                            batch_idx: batch_idx + 1,
                            total_batches,
                            translated_count: count,
                            is_cache: false,
                        });
                    }
                    Err(EpubError::DailyQuotaExhausted {
                        total_keys,
                        message,
                    }) => {
                        let _ = checkpoint.record_batch_failure(
                            &href,
                            &batch_id,
                            item_ids,
                            &source_hash,
                            &message,
                        );
                        callback.on_event(TranslationEvent::QuotaWarning {
                            message: message.clone(),
                            checkpoint_path: checkpoint.file_path.clone(),
                        });
                        return Err(EpubError::DailyQuotaExhausted {
                            total_keys,
                            message,
                        });
                    }
                    Err(err) => {
                        let err_msg = err.to_string();
                        let _ = checkpoint.record_batch_failure(
                            &href,
                            &batch_id,
                            item_ids,
                            &source_hash,
                            &err_msg,
                        );
                        callback.on_event(TranslationEvent::ChapterFailed {
                            chapter_idx: item.index,
                            chapter_title: href.clone(),
                            error_message: err_msg.clone(),
                        });
                        chapter_ok = false;
                        failed_chapters += 1;
                        if config.on_chapter_failure == OnChapterFailure::Stop {
                            return Err(err);
                        }
                        break;
                    }
                }
            }

            if chapter_ok {
                let translated_xhtml = mapper.apply_translations_with_mode(
                    &doc,
                    &segments,
                    &chapter_translations,
                    config.output_mode,
                    config.bilingual_order,
                )?;
                modified_files.insert(zip_path, translated_xhtml);
                checkpoint.mark_chapter_completed(&href)?;
                completed_chapters += 1;

                callback.on_event(TranslationEvent::ChapterComplete {
                    chapter_idx: item.index,
                    chapter_title: href,
                });
            }
        }

        let mut built_output: Option<PathBuf> = None;
        let mut validation_report = None;

        if let Some(out_path) = output_path {
            if !modified_files.is_empty() {
                if failed_chapters > 0 && config.prevent_incomplete_build {
                    callback.on_event(TranslationEvent::Log {
                        level: "WARN".to_string(),
                        message: format!(
                            "{failed_chapters} chapter(s) failed; skipping EPUB build (prevent_incomplete_build=true)."
                        ),
                    });
                } else {
                    EPUBBuilder::build(
                        input_path,
                        out_path,
                        &book,
                        &modified_files,
                        &config.target_lang,
                        None,
                        None,
                    )?;
                    built_output = Some(out_path.to_path_buf());

                    if options.run_validation {
                        let report = EPUBValidator::new(out_path).validate(options.run_calibre);
                        validation_report = Some(report);
                    }
                }
            }
        }

        let elapsed_seconds = start_time.elapsed().as_secs_f64();
        callback.on_event(TranslationEvent::Complete {
            output_path: built_output.clone(),
            elapsed_seconds,
            failed_chapters,
        });

        Ok(TranslationResult {
            output_path: built_output,
            completed_chapters,
            failed_chapters,
            elapsed_seconds,
            validation_report,
            checkpoint_path: checkpoint.file_path,
        })
    }
}

/// Deterministic content hash for a batch of segments.
pub fn compute_batch_source_hash(batch: &[TranslatableSegment]) -> String {
    let mut joined = String::new();
    for seg in batch {
        joined.push_str(&seg.id);
        joined.push(':');
        joined.push_str(&seg.inner_html);
        joined.push('\n');
    }
    compute_content_hash(joined.as_bytes())
}

/// Deterministic content hash for a batch of segments scoped by output mode settings.
pub fn compute_batch_source_hash_for_config(
    batch: &[TranslatableSegment],
    config: &Config,
) -> String {
    if config.output_mode == crate::config::OutputMode::FullTranslation
        && config.granularity == crate::config::SegmentGranularity::PerParagraph
    {
        return compute_batch_source_hash(batch);
    }
    let mut joined = format!(
        "mode={}|gran={}|prof={}\n",
        config.output_mode, config.granularity, config.proficiency_level
    );
    for seg in batch {
        joined.push_str(&seg.id);
        joined.push(':');
        joined.push_str(&seg.inner_html);
        joined.push('\n');
    }
    compute_content_hash(joined.as_bytes())
}

fn find_batch_markup_warnings(
    batch: &[TranslatableSegment],
    translated_map: &HashMap<String, String>,
) -> (bool, Vec<String>) {
    let mut has_altered_links = false;
    let mut warnings = Vec::new();

    for seg in batch {
        let Some(raw) = translated_map.get(&seg.id) else {
            continue;
        };
        let trans_html = if let Some(payload) = parse_structured_payload(raw) {
            payload
                .items
                .iter()
                .map(|u| u.trans.trim())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            raw.clone()
        };

        let check = validate_inline_markup(&seg.inner_html, &trans_html);
        if !check.is_valid {
            if !check.altered_links.is_empty() {
                has_altered_links = true;
            }
            let mut details = Vec::new();
            if !check.missing_tags.is_empty() {
                details.push(format!("missing tags: {}", check.missing_tags.join(", ")));
            }
            if !check.altered_links.is_empty() {
                details.push(format!("altered links: {}", check.altered_links.join(", ")));
            }
            warnings.push(format!("segment {} ({})", seg.id, details.join("; ")));
        }
    }

    (has_altered_links, warnings)
}
