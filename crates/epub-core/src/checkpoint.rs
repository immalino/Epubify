use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::get_default_checkpoint_dir;
use crate::error::Result;

/// Translation status of a batch or chapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BatchStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
    Failed,
}

/// Record of a single batch translation status.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchRecord {
    pub batch_id: String,
    #[serde(default)]
    pub item_ids: Vec<String>,
    #[serde(default)]
    pub source_hash: String,
    #[serde(default)]
    pub status: BatchStatus,
    #[serde(default)]
    pub translated_texts: HashMap<String, String>,
    #[serde(default)]
    pub error_message: Option<String>,
}

/// Record of an EPUB chapter/document translation status.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChapterRecord {
    pub href: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub total_segments: usize,
    #[serde(default)]
    pub status: BatchStatus,
    #[serde(default)]
    pub batches: HashMap<String, BatchRecord>,
    #[serde(default)]
    pub error_message: Option<String>,
}

/// Summary statistics for checkpoint progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub total_chapters: usize,
    pub completed_chapters: usize,
    pub failed_chapters: usize,
    pub total_batches: usize,
    pub completed_batches: usize,
    pub failed_batches: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct CheckpointFile {
    epub_hash: String,
    model: String,
    glossary_hash: String,
    #[serde(default)]
    chapters: HashMap<String, ChapterRecord>,
}

/// Compute SHA-256 hash (first 16 hex characters) of a file.
pub fn compute_file_hash(file_path: &Path) -> Result<String> {
    let file = std::fs::File::open(file_path)?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(hex::encode(hasher.finalize()).chars().take(16).collect())
}

/// Compute SHA-256 hash (first 16 hex characters) of raw bytes.
pub fn compute_content_hash(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest).chars().take(16).collect()
}

/// Manages persistent checkpoint storage in JSON files with atomic writes.
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    pub epub_hash: String,
    pub model: String,
    pub glossary_hash: String,
    pub checkpoint_dir: PathBuf,
    pub session_id: String,
    pub file_path: PathBuf,
    pub chapters: HashMap<String, ChapterRecord>,
}

impl CheckpointManager {
    /// Create or load a [`CheckpointManager`] for the given session parameters.
    pub fn new(
        epub_hash: impl Into<String>,
        model: impl Into<String>,
        glossary_hash: impl Into<String>,
        checkpoint_dir: Option<&Path>,
    ) -> Self {
        let epub_hash = epub_hash.into();
        let model = model.into();
        let glossary_hash = glossary_hash.into();

        let requested_dir = checkpoint_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(get_default_checkpoint_dir);

        let resolved_dir = if std::fs::create_dir_all(&requested_dir).is_ok() {
            requested_dir
        } else {
            let fallback = get_default_checkpoint_dir();
            let _ = std::fs::create_dir_all(&fallback);
            fallback
        };

        let safe_model: String = model
            .chars()
            .map(|c| match c {
                ':' | '/' | '\\' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
                _ => c,
            })
            .collect();
        let session_id = format!("{epub_hash}_{safe_model}_{glossary_hash}");
        let file_path = resolved_dir.join(format!("{session_id}.json"));

        let mut manager = Self {
            epub_hash,
            model,
            glossary_hash,
            checkpoint_dir: resolved_dir,
            session_id,
            file_path,
            chapters: HashMap::new(),
        };
        manager.load_if_exists();
        manager
    }

    fn load_if_exists(&mut self) {
        if !self.file_path.exists() {
            return;
        }
        match std::fs::read_to_string(&self.file_path) {
            Ok(content) => match serde_json::from_str::<CheckpointFile>(&content) {
                Ok(parsed) => {
                    self.chapters = parsed.chapters;
                    tracing::info!(
                        "Loaded checkpoint from {} with {} chapters",
                        self.file_path.display(),
                        self.chapters.len()
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to parse checkpoint file {}: {}",
                        self.file_path.display(),
                        e
                    );
                }
            },
            Err(e) => {
                tracing::warn!(
                    "Failed to read checkpoint file {}: {}",
                    self.file_path.display(),
                    e
                );
            }
        }
    }

    /// Atomically persist current state to disk (`.tmp` -> flush -> rename).
    pub fn save(&self) -> Result<()> {
        if let Some(parent) = self.file_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let payload = CheckpointFile {
            epub_hash: self.epub_hash.clone(),
            model: self.model.clone(),
            glossary_hash: self.glossary_hash.clone(),
            chapters: self.chapters.clone(),
        };

        let temp_path = self.file_path.with_extension("tmp");
        let write_result = (|| -> Result<()> {
            let file = std::fs::File::create(&temp_path)?;
            let mut writer = BufWriter::new(file);
            serde_json::to_writer_pretty(&mut writer, &payload)?;
            writer.flush()?;
            Ok(())
        })();

        if let Err(e) = write_result {
            let _ = std::fs::remove_file(&temp_path);
            return Err(e);
        }

        if let Err(e) = std::fs::rename(&temp_path, &self.file_path) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(e.into());
        }

        Ok(())
    }

    /// Register a chapter if not yet present, returning a reference to its record.
    pub fn register_chapter(
        &mut self,
        href: &str,
        title: &str,
        total_segments: usize,
    ) -> Result<&ChapterRecord> {
        if !self.chapters.contains_key(href) {
            self.chapters.insert(
                href.to_string(),
                ChapterRecord {
                    href: href.to_string(),
                    title: title.to_string(),
                    total_segments,
                    status: BatchStatus::Pending,
                    batches: HashMap::new(),
                    error_message: None,
                },
            );
            self.save()?;
        }
        Ok(&self.chapters[href])
    }

    /// Check if a batch is already completed and its `source_hash` and item count match.
    pub fn is_batch_completed(&self, href: &str, batch_id: &str, source_hash: &str) -> bool {
        let Some(ch) = self.chapters.get(href) else {
            return false;
        };
        let Some(batch) = ch.batches.get(batch_id) else {
            return false;
        };
        batch.status == BatchStatus::Completed
            && batch.source_hash == source_hash
            && batch.translated_texts.len() == batch.item_ids.len()
    }

    /// Retrieve cached translations for a completed batch.
    pub fn get_batch_translations(
        &self,
        href: &str,
        batch_id: &str,
    ) -> Option<&HashMap<String, String>> {
        let ch = self.chapters.get(href)?;
        let batch = ch.batches.get(batch_id)?;
        if batch.status == BatchStatus::Completed {
            Some(&batch.translated_texts)
        } else {
            None
        }
    }

    /// Read-only access to all recorded chapters and their batches.
    pub fn chapters(&self) -> &HashMap<String, ChapterRecord> {
        &self.chapters
    }

    /// Record successful translation of a batch and persist to disk.
    pub fn record_batch_success(
        &mut self,
        href: &str,
        batch_id: &str,
        item_ids: Vec<String>,
        source_hash: &str,
        translations: HashMap<String, String>,
    ) -> Result<()> {
        let ch = self
            .chapters
            .entry(href.to_string())
            .or_insert_with(|| ChapterRecord {
                href: href.to_string(),
                title: String::new(),
                total_segments: 0,
                status: BatchStatus::InProgress,
                batches: HashMap::new(),
                error_message: None,
            });

        ch.batches.insert(
            batch_id.to_string(),
            BatchRecord {
                batch_id: batch_id.to_string(),
                item_ids,
                source_hash: source_hash.to_string(),
                status: BatchStatus::Completed,
                translated_texts: translations,
                error_message: None,
            },
        );
        ch.status = BatchStatus::InProgress;
        self.save()
    }

    /// Record a batch failure and persist to disk.
    pub fn record_batch_failure(
        &mut self,
        href: &str,
        batch_id: &str,
        item_ids: Vec<String>,
        source_hash: &str,
        error_msg: &str,
    ) -> Result<()> {
        let ch = self
            .chapters
            .entry(href.to_string())
            .or_insert_with(|| ChapterRecord {
                href: href.to_string(),
                title: String::new(),
                total_segments: 0,
                status: BatchStatus::Failed,
                batches: HashMap::new(),
                error_message: None,
            });

        ch.batches.insert(
            batch_id.to_string(),
            BatchRecord {
                batch_id: batch_id.to_string(),
                item_ids,
                source_hash: source_hash.to_string(),
                status: BatchStatus::Failed,
                translated_texts: HashMap::new(),
                error_message: Some(error_msg.to_string()),
            },
        );
        ch.status = BatchStatus::Failed;
        ch.error_message = Some(format!("Batch {batch_id} failed: {error_msg}"));
        self.save()
    }

    /// Mark a chapter as fully completed and persist to disk.
    pub fn mark_chapter_completed(&mut self, href: &str) -> Result<()> {
        if let Some(ch) = self.chapters.get_mut(href) {
            ch.status = BatchStatus::Completed;
            ch.error_message = None;
            self.save()?;
        }
        Ok(())
    }

    /// Check if a chapter is marked completed.
    pub fn is_chapter_completed(&self, href: &str) -> bool {
        self.chapters
            .get(href)
            .is_some_and(|ch| ch.status == BatchStatus::Completed)
    }

    /// Check if any batch has been completed in this checkpoint.
    pub fn has_completed_batches(&self) -> bool {
        self.chapters.values().any(|ch| {
            ch.batches
                .values()
                .any(|b| b.status == BatchStatus::Completed)
        })
    }

    /// Return `href`s for chapters that failed.
    pub fn get_failed_chapters(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .chapters
            .iter()
            .filter(|(_, ch)| ch.status == BatchStatus::Failed)
            .map(|(href, _)| href.clone())
            .collect();
        out.sort();
        out
    }

    /// Return `href`s for chapters that are not yet completed.
    pub fn get_incomplete_chapters(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .chapters
            .iter()
            .filter(|(_, ch)| ch.status != BatchStatus::Completed)
            .map(|(href, _)| href.clone())
            .collect();
        out.sort();
        out
    }

    /// Return aggregate progress statistics.
    pub fn get_summary(&self) -> CheckpointSummary {
        let mut summary = CheckpointSummary {
            total_chapters: self.chapters.len(),
            ..Default::default()
        };

        for ch in self.chapters.values() {
            match ch.status {
                BatchStatus::Completed => summary.completed_chapters += 1,
                BatchStatus::Failed => summary.failed_chapters += 1,
                _ => {}
            }
            summary.total_batches += ch.batches.len();
            for b in ch.batches.values() {
                match b.status {
                    BatchStatus::Completed => summary.completed_batches += 1,
                    BatchStatus::Failed => summary.failed_batches += 1,
                    _ => {}
                }
            }
        }

        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checkpoint_save_and_reload() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cm =
            CheckpointManager::new("epub123", "gemini-2.5-flash", "glos456", Some(tmp.path()));

        cm.register_chapter("ch1.xhtml", "Chapter 1", 2).unwrap();
        let src_hash = compute_content_hash(b"Hello|World");
        let mut translations = HashMap::new();
        translations.insert("s0001".to_string(), "Halo".to_string());
        translations.insert("s0002".to_string(), "Dunia".to_string());

        cm.record_batch_success(
            "ch1.xhtml",
            "b0001",
            vec!["s0001".to_string(), "s0002".to_string()],
            &src_hash,
            translations.clone(),
        )
        .unwrap();
        cm.mark_chapter_completed("ch1.xhtml").unwrap();

        // Reload in a fresh instance pointing to the same directory
        let reloaded =
            CheckpointManager::new("epub123", "gemini-2.5-flash", "glos456", Some(tmp.path()));
        assert!(reloaded.is_chapter_completed("ch1.xhtml"));
        assert!(reloaded.is_batch_completed("ch1.xhtml", "b0001", &src_hash));
        assert_eq!(
            reloaded.get_batch_translations("ch1.xhtml", "b0001"),
            Some(&translations)
        );
    }

    #[test]
    fn test_batch_invalidation_on_source_hash_change() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cm =
            CheckpointManager::new("epub123", "gemini-2.5-flash", "glos456", Some(tmp.path()));

        let hash_v1 = compute_content_hash(b"original text");
        let hash_v2 = compute_content_hash(b"modified text");

        let mut translations = HashMap::new();
        translations.insert("s0001".to_string(), "teks asli".to_string());

        cm.record_batch_success(
            "ch1.xhtml",
            "b0001",
            vec!["s0001".to_string()],
            &hash_v1,
            translations,
        )
        .unwrap();

        assert!(cm.is_batch_completed("ch1.xhtml", "b0001", &hash_v1));
        assert!(!cm.is_batch_completed("ch1.xhtml", "b0001", &hash_v2));
    }

    #[test]
    fn test_record_failure_and_summary() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cm =
            CheckpointManager::new("epub123", "gemini-2.5-flash", "glos456", Some(tmp.path()));

        cm.register_chapter("ch1.xhtml", "Chapter 1", 1).unwrap();
        let mut t1 = HashMap::new();
        t1.insert("s0001".to_string(), "Bab 1".to_string());
        cm.record_batch_success("ch1.xhtml", "b0001", vec!["s0001".to_string()], "hash1", t1)
            .unwrap();
        cm.mark_chapter_completed("ch1.xhtml").unwrap();

        cm.register_chapter("ch2.xhtml", "Chapter 2", 1).unwrap();
        cm.record_batch_failure(
            "ch2.xhtml",
            "b0001",
            vec!["s0001".to_string()],
            "hash2",
            "HTTP 429 rate limit",
        )
        .unwrap();

        assert_eq!(cm.get_failed_chapters(), vec!["ch2.xhtml".to_string()]);
        assert_eq!(cm.get_incomplete_chapters(), vec!["ch2.xhtml".to_string()]);

        let summary = cm.get_summary();
        assert_eq!(summary.total_chapters, 2);
        assert_eq!(summary.completed_chapters, 1);
        assert_eq!(summary.failed_chapters, 1);
        assert_eq!(summary.total_batches, 2);
        assert_eq!(summary.completed_batches, 1);
        assert_eq!(summary.failed_batches, 1);
    }

    #[test]
    fn test_atomic_save_no_leftover_tmp() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cm =
            CheckpointManager::new("epub123", "gemini-2.5-flash", "glos456", Some(tmp.path()));
        cm.register_chapter("ch1.xhtml", "Chapter 1", 1).unwrap();

        let tmp_file = cm.file_path.with_extension("tmp");
        assert!(cm.file_path.exists(), "checkpoint json should exist");
        assert!(!tmp_file.exists(), ".tmp file must not remain after save()");
    }
}
