pub mod gemini;
pub mod key_manager;
pub mod ollama;

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::config::{Config, OutputMode, ProficiencyLevel, Provider, SegmentGranularity};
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

/// A single sentence or paragraph unit in Bilingual (Per-Sentence) or Language Learning mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredUnit {
    pub orig: String,
    pub trans: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Structured payload stored inside a segment's translation value when multi-part output is used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredSegmentPayload {
    pub items: Vec<StructuredUnit>,
}

#[derive(Debug, Clone, Deserialize)]
struct StructuredSegmentResponseItem {
    id: String,
    #[serde(default)]
    items: Vec<StructuredUnit>,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Clone, Deserialize)]
struct StructuredBatchResponse {
    translations: Vec<StructuredSegmentResponseItem>,
}

const STRUCTURED_PREFIX: &str = "__EPUBIFY_STRUCTURED__:";

/// Whether the current [`Config`] requires structured per-item LLM JSON output.
pub fn requires_structured_output(config: &Config) -> bool {
    matches!(config.output_mode, OutputMode::LanguageLearning)
        || (config.output_mode == OutputMode::Bilingual
            && config.granularity == SegmentGranularity::PerSentence)
}

/// Encode a [`StructuredSegmentPayload`] into a checkpoint-safe string.
pub fn encode_structured_payload(payload: &StructuredSegmentPayload) -> String {
    let json = serde_json::to_string(payload).unwrap_or_else(|_| "{\"items\":[]}".to_string());
    format!("{STRUCTURED_PREFIX}{json}")
}

/// Decode a [`StructuredSegmentPayload`] if the stored translation string is structured.
pub fn parse_structured_payload(raw: &str) -> Option<StructuredSegmentPayload> {
    let json_str = raw.strip_prefix(STRUCTURED_PREFIX)?;
    serde_json::from_str(json_str).ok()
}

/// Build extra system instructions for structured Bilingual (Per-Sentence) or Language Learning modes.
pub fn build_mode_instructions(config: &Config) -> String {
    match config.output_mode {
        OutputMode::FullTranslation => String::new(),
        OutputMode::Bilingual => match config.granularity {
            SegmentGranularity::PerParagraph => String::new(),
            SegmentGranularity::PerSentence => format!(
                "\n## MODE BILINGUAL PER KALIMAT\n\
                - Pecah setiap segmen menjadi daftar kalimat berurutan.\n\
                - Untuk setiap kalimat, berikan \"orig\" (kalimat asli dalam {src}) dan \"trans\" (terjemahannya dalam {tgt}), dengan tetap menjaga tag inline HTML.\n\
                - Kembalikan HANYA JSON valid: {{\"translations\": [{{\"id\": \"...\", \"items\": [{{\"orig\": \"...\", \"trans\": \"...\"}}]}}]}}.",
                src = config.source_lang,
                tgt = config.target_lang,
            ),
        },
        OutputMode::LanguageLearning => {
            let gran_desc = match config.granularity {
                SegmentGranularity::PerSentence => {
                    "Pecah setiap segmen menjadi kalimat-kalimat berurutan. Setiap item dalam \"items\" mewakili 1 kalimat."
                }
                SegmentGranularity::PerParagraph => {
                    "Perlakukan setiap segmen sebagai 1 paragraf utuh (1 item dalam \"items\")."
                }
            };
            let level_desc = match config.proficiency_level {
                ProficiencyLevel::Beginner => {
                    "Tingkat Pemula (Beginner A1-A2): jelaskan kosakata kunci beserta artinya, struktur kalimat dasar, dan terjemahan harfiah vs alami dengan bahasa yang sangat sederhana."
                }
                ProficiencyLevel::Intermediate => {
                    "Tingkat Menengah (Intermediate B1-B2): jelaskan pola tata bahasa (grammar), phrasal verbs, idiom, serta nuansa pemilihan kata."
                }
                ProficiencyLevel::Advanced => {
                    "Tingkat Mahir (Advanced C1-C2): fokus pada nuansa sastra, ekspresi idiomatik langka, register bahasa, dan gaya penulisan."
                }
            };
            format!(
                "\n## MODE BELAJAR BAHASA\n\
                - {gran_desc}\n\
                - {level_desc}\n\
                - Untuk setiap item, isi \"orig\" (teks asli {src}), \"trans\" (terjemahan {tgt}), dan \"note\" (penjelasan singkat & jelas yang ditulis dalam bahasa {tgt}).\n\
                - Kembalikan HANYA JSON valid: {{\"translations\": [{{\"id\": \"...\", \"items\": [{{\"orig\": \"...\", \"trans\": \"...\", \"note\": \"...\"}}]}}]}}.",
                src = config.source_lang,
                tgt = config.target_lang,
            )
        }
    }
}

/// Parse LLM JSON output into a segment map, supporting both standard and structured modes.
pub(crate) fn parse_translation_response(
    clean_json: &str,
    config: &Config,
    expected_ids: &HashSet<String>,
) -> std::result::Result<HashMap<String, String>, String> {
    if !requires_structured_output(config) {
        let parsed: TranslationBatchResponse =
            serde_json::from_str(clean_json).map_err(|e| format!("Invalid JSON: {e}"))?;
        let mut map = HashMap::new();
        for item in parsed.translations {
            let text_val = item.text.trim();
            if expected_ids.contains(&item.id) && !text_val.is_empty() {
                map.insert(item.id, text_val.to_string());
            }
        }
        return Ok(map);
    }

    let parsed: StructuredBatchResponse =
        serde_json::from_str(clean_json).map_err(|e| format!("Invalid structured JSON: {e}"))?;
    let mut map = HashMap::new();
    for item in parsed.translations {
        if !expected_ids.contains(&item.id) {
            continue;
        }
        let valid_items: Vec<StructuredUnit> = item
            .items
            .into_iter()
            .filter(|u| !u.orig.trim().is_empty() && !u.trans.trim().is_empty())
            .collect();
        if !valid_items.is_empty() {
            let encoded = encode_structured_payload(&StructuredSegmentPayload { items: valid_items });
            map.insert(item.id, encoded);
        } else if !item.text.trim().is_empty() {
            map.insert(item.id, item.text.trim().to_string());
        }
    }
    Ok(map)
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
