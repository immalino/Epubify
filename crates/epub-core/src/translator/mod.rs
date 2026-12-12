pub mod gemini;
pub mod key_manager;
pub mod ollama;

use std::collections::HashMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::config::{Config, Provider};
use crate::error::Result;
use crate::glossary::Glossary;
use crate::text_mapper::TranslatableSegment;

pub use gemini::GeminiTranslator;
pub use key_manager::{
    extract_gemini_quota_details, GeminiQuotaDetails, KeyManager, KeyRecord, QuotaLimitType,
};
pub use ollama::OllamaTranslator;

/// Input segment sent to a [`Translator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentInput {
    pub id: String,
    pub text: String,
}

impl From<&TranslatableSegment> for SegmentInput {
    fn from(seg: &TranslatableSegment) -> Self {
        Self {
            id: seg.id.clone(),
            text: seg.inner_html.clone(),
        }
    }
}

/// Structured translation unit for an individual segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentTranslation {
    pub id: String,
    pub text: String,
}

/// Structured response container for batch translation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslationBatchResponse {
    pub translations: Vec<SegmentTranslation>,
}

/// Async translation backend interface.
#[async_trait]
pub trait Translator: Send + Sync {
    async fn translate_batch(
        &self,
        segments: &[SegmentInput],
        prev_context: Option<&str>,
    ) -> Result<HashMap<String, String>>;

    async fn test_connection(&self) -> Result<()>;
}

/// Group segments into batches respecting `batch_size` and `max_batch_chars`.
pub fn create_batches(
    segments: &[TranslatableSegment],
    batch_size: usize,
    max_batch_chars: usize,
) -> Vec<Vec<TranslatableSegment>> {
    let mut batches = Vec::new();
    let mut current_batch: Vec<TranslatableSegment> = Vec::new();
    let mut current_chars = 0usize;
    let limit_count = batch_size.max(1);

    for seg in segments {
        let seg_len = seg.inner_html.chars().count();
        let exceeds_count = current_batch.len() >= limit_count;
        let exceeds_chars =
            (current_chars + seg_len > max_batch_chars) && !current_batch.is_empty();

        if exceeds_count || exceeds_chars {
            batches.push(current_batch);
            current_batch = vec![seg.clone()];
            current_chars = seg_len;
        } else {
            current_batch.push(seg.clone());
            current_chars += seg_len;
        }
    }

    if !current_batch.is_empty() {
        batches.push(current_batch);
    }

    batches
}

/// Strip optional markdown code fences (```json ... ```) from LLM JSON output.
pub(crate) fn strip_json_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = after_open
            .strip_prefix("json")
            .or_else(|| after_open.strip_prefix("JSON"))
            .unwrap_or(after_open)
            .trim_start();
        body.strip_suffix("```").unwrap_or(body).trim()
    } else {
        trimmed
    }
}

/// Factory creating the configured [`Translator`] implementation.
pub fn create_translator(config: &Config, glossary: Option<Glossary>) -> Box<dyn Translator> {
    match config.provider {
        Provider::Gemini => Box::new(GeminiTranslator::new(config.clone(), glossary)),
        Provider::Ollama => Box::new(OllamaTranslator::new(config.clone(), glossary)),
    }
}
