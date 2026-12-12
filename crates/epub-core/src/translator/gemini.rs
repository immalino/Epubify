use std::collections::{HashMap, HashSet};
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};

use crate::config::{Config, OutputMode};
use crate::error::{EpubError, Result};
use crate::glossary::Glossary;
use crate::translator::key_manager::{
    extract_gemini_quota_details, GeminiQuotaDetails, KeyManager,
};
use crate::translator::{
    build_system_instruction_for_config, parse_translation_response, requires_structured_output,
    strip_json_code_fences, SegmentInput, Translator,
};

const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Translates text segments via Gemini REST API with structured JSON outputs and key rotation.
#[derive(Debug)]
pub struct GeminiTranslator {
    pub config: Config,
    pub key_manager: KeyManager,
    pub glossary: Option<Glossary>,
    base_url: String,
    client: Client,
}

impl GeminiTranslator {
    pub fn new(config: Config, glossary: Option<Glossary>) -> Self {
        let key_manager = KeyManager::new(
            config.api_keys.clone(),
            config.key_cooldown_seconds,
            config.rotate_strategy,
        );
        let timeout = Duration::from_secs_f64(config.request_timeout.max(1.0));
        let client = Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            config,
            key_manager,
            glossary,
            base_url: DEFAULT_GEMINI_BASE_URL.to_string(),
            client,
        }
    }

    /// Override the Gemini API base URL (useful for testing with `wiremock`).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn build_system_instruction(&self) -> String {
        build_system_instruction_for_config(&self.config, self.glossary.as_ref())
    }

    fn build_request_body(&self, segments: &[SegmentInput], prev_context: Option<&str>) -> Value {
        let mut user_prompt = format!(
            "Process the following book segments from {} to {} according to your system instructions.\n",
            self.config.source_lang, self.config.target_lang
        );
        if let Some(ctx) = prev_context.filter(|s| !s.trim().is_empty()) {
            user_prompt.push_str(&format!(
                "\n<previous_context>\n{}\n</previous_context>\n",
                ctx.trim()
            ));
        }
        let payload_json =
            serde_json::to_string_pretty(segments).unwrap_or_else(|_| "[]".to_string());
        user_prompt.push_str(&format!("\n<book_data>\n{payload_json}\n</book_data>"));

        let response_schema = if self.config.output_mode == OutputMode::LanguageLearning {
            json!({
                "type": "OBJECT",
                "properties": {
                    "translations": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": { "type": "STRING" },
                                "items": {
                                    "type": "ARRAY",
                                    "items": {
                                        "type": "OBJECT",
                                        "properties": {
                                            "orig": { "type": "STRING" },
                                            "trans": { "type": "STRING" },
                                            "notes": {
                                                "type": "ARRAY",
                                                "items": {
                                                    "type": "OBJECT",
                                                    "properties": {
                                                        "category": {
                                                            "type": "STRING",
                                                            "enum": [
                                                                "vocabulary",
                                                                "grammar",
                                                                "phrasal_verb",
                                                                "idiom",
                                                                "collocation",
                                                                "expression",
                                                                "sentence_structure",
                                                                "nuance",
                                                                "literary_style"
                                                            ]
                                                        },
                                                        "expression": { "type": "STRING" },
                                                        "explanation": { "type": "STRING" },
                                                        "example": { "type": "STRING" },
                                                        "example_translation": { "type": "STRING" }
                                                    },
                                                    "required": ["category", "expression", "explanation"]
                                                }
                                            }
                                        },
                                        "required": ["orig", "trans", "notes"]
                                    }
                                }
                            },
                            "required": ["id", "items"]
                        }
                    }
                },
                "required": ["translations"]
            })
        } else if requires_structured_output(&self.config) {
            json!({
                "type": "OBJECT",
                "properties": {
                    "translations": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": { "type": "STRING" },
                                "items": {
                                    "type": "ARRAY",
                                    "items": {
                                        "type": "OBJECT",
                                        "properties": {
                                            "orig": { "type": "STRING" },
                                            "trans": { "type": "STRING" }
                                        },
                                        "required": ["orig", "trans"]
                                    }
                                }
                            },
                            "required": ["id", "items"]
                        }
                    }
                },
                "required": ["translations"]
            })
        } else {
            json!({
                "type": "OBJECT",
                "properties": {
                    "translations": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": { "type": "STRING" },
                                "text": { "type": "STRING" }
                            },
                            "required": ["id", "text"]
                        }
                    }
                },
                "required": ["translations"]
            })
        };

        json!({
            "system_instruction": {
                "parts": [{ "text": self.build_system_instruction() }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": user_prompt }]
            }],
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
                "responseSchema": response_schema
            },
            "safetySettings": [
                { "category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE" },
                { "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE" },
                { "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE" },
                { "category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE" },
                { "category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE" }
            ]
        })
    }

    async fn call_generate_content(
        &self,
        api_key: &str,
        body: &Value,
        expected_ids: &HashSet<String>,
    ) -> std::result::Result<HashMap<String, String>, GeminiCallError> {
        let url = format!(
            "{}/v1beta/models/{}:generateContent?key={}",
            self.base_url, self.config.model, api_key
        );

        let resp = self
            .client
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| GeminiCallError::Transient(format!("HTTP request error: {e}")))?;

        let status = resp.status().as_u16();
        let retry_after = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let resp_text = resp.text().await.map_err(|e| {
            GeminiCallError::Transient(format!("Failed reading response body: {e}"))
        })?;

        if status == 403
            || resp_text.to_ascii_lowercase().contains("permission_denied")
            || resp_text.to_ascii_lowercase().contains("api_key_invalid")
        {
            return Err(GeminiCallError::PermissionDenied(resp_text));
        }

        if status == 429 || !resp_text.is_empty() && status >= 400 {
            let quota = extract_gemini_quota_details(status, &resp_text, retry_after.as_deref());
            if quota.is_quota_error {
                return Err(GeminiCallError::Quota(quota));
            }
            return Err(GeminiCallError::Transient(format!(
                "Gemini HTTP {status}: {resp_text}"
            )));
        }

        let json_val: Value = serde_json::from_str(&resp_text)
            .map_err(|e| GeminiCallError::Transient(format!("Invalid JSON from Gemini: {e}")))?;

        if json_val
            .pointer("/candidates/0/finishReason")
            .and_then(Value::as_str)
            == Some("MAX_TOKENS")
        {
            return Err(GeminiCallError::Transient(
                "Gemini response truncated (MAX_TOKENS); consider reducing batch_size".to_string(),
            ));
        }

        let raw_text = extract_candidate_text(&json_val).ok_or_else(|| {
            GeminiCallError::Transient("Empty response from Gemini API".to_string())
        })?;

        let clean = strip_json_code_fences(&raw_text);
        let result_map =
            parse_translation_response(clean, &self.config, expected_ids).map_err(|e| {
                GeminiCallError::Transient(format!("Failed to parse Gemini translation JSON: {e}"))
            })?;

        let missing: Vec<String> = expected_ids
            .iter()
            .filter(|id| !result_map.contains_key(*id))
            .cloned()
            .collect();

        if !missing.is_empty() {
            return Err(GeminiCallError::MissingIds(missing));
        }

        Ok(result_map)
    }
}

enum GeminiCallError {
    PermissionDenied(String),
    Quota(GeminiQuotaDetails),
    MissingIds(Vec<String>),
    Transient(String),
}

fn extract_candidate_text(json_val: &Value) -> Option<String> {
    let parts = json_val
        .pointer("/candidates/0/content/parts")
        .and_then(Value::as_array)?;
    let mut combined = String::new();
    for part in parts {
        if let Some(t) = part.get("text").and_then(Value::as_str) {
            combined.push_str(t);
        }
    }
    if combined.trim().is_empty() {
        None
    } else {
        Some(combined)
    }
}

#[async_trait]
impl Translator for GeminiTranslator {
    async fn translate_batch(
        &self,
        segments: &[SegmentInput],
        prev_context: Option<&str>,
    ) -> Result<HashMap<String, String>> {
        if segments.is_empty() {
            return Ok(HashMap::new());
        }

        let expected_ids: HashSet<String> = segments.iter().map(|s| s.id.clone()).collect();
        let body = self.build_request_body(segments, prev_context);

        let active_keys = self.key_manager.active_key_count();
        let max_attempts = self.config.max_retries.max(active_keys).max(1);

        let mut attempt = 0usize;
        let mut attempted_keys: HashSet<String> = HashSet::new();
        let mut last_error = String::new();
        let mut last_quota: Option<GeminiQuotaDetails> = None;

        while attempt < max_attempts {
            attempt += 1;

            let active_key = match self.key_manager.get_unattempted_key(&attempted_keys) {
                Some(k) => k,
                None => self.key_manager.get_active_key(300.0).await?,
            };
            attempted_keys.insert(active_key.clone());

            match self
                .call_generate_content(&active_key, &body, &expected_ids)
                .await
            {
                Ok(map) => {
                    self.key_manager.mark_success(&active_key);
                    return Ok(map);
                }
                Err(GeminiCallError::PermissionDenied(msg)) => {
                    self.key_manager
                        .mark_disabled(&active_key, "403 PERMISSION_DENIED");
                    last_error = msg;
                }
                Err(GeminiCallError::Quota(details)) => {
                    if details.is_daily_or_zero() {
                        self.key_manager
                            .mark_daily_exhausted(&active_key, Some(&details));
                    } else {
                        self.key_manager.mark_rate_limited(
                            &active_key,
                            details.retry_delay,
                            Some(&details),
                        );
                    }
                    last_error = details.message.clone();
                    last_quota = Some(details);
                }
                Err(GeminiCallError::MissingIds(missing)) => {
                    last_error = format!(
                        "Gemini API dropped {} segment(s): {:?}",
                        missing.len(),
                        missing
                    );
                    tracing::warn!("Attempt {attempt}/{max_attempts}: {last_error}");
                }
                Err(GeminiCallError::Transient(msg)) => {
                    last_error = msg;
                    tracing::warn!("Attempt {attempt}/{max_attempts} failed: {last_error}");
                }
            }
        }

        if let Some(q) = last_quota {
            if !self.key_manager.has_available_keys_today() {
                return Err(EpubError::DailyQuotaExhausted {
                    total_keys: self.key_manager.total_keys(),
                    message: q.message,
                });
            }
        }

        Err(EpubError::TranslationFailed(format!(
            "Failed to translate batch after {attempt} attempt(s): {last_error}"
        )))
    }

    async fn test_connection(&self) -> Result<()> {
        let key = self.key_manager.get_active_key(10.0).await?;
        let url = format!("{}/v1beta/models?key={}", self.base_url, key);
        let resp =
            self.client.get(&url).send().await.map_err(|e| {
                EpubError::TranslationFailed(format!("Gemini connection failed: {e}"))
            })?;

        if resp.status().is_success() {
            Ok(())
        } else {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            Err(EpubError::TranslationFailed(format!(
                "Gemini connection check returned {status}: {body}"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Provider;
    use wiremock::matchers::{method, path_regex, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_config(keys: Vec<String>) -> Config {
        let mut cfg = Config::default_for_provider(Provider::Gemini);
        cfg.api_keys = keys;
        cfg.key_cooldown_seconds = 0.05;
        cfg.max_retries = 3;
        cfg
    }

    #[tokio::test]
    async fn test_gemini_translate_batch_success_mock() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path_regex(r"/v1beta/models/.+:generateContent"))
            .and(query_param("key", "key-one"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": r#"{"translations":[{"id":"s0001","text":"Halo <em>dunia</em>."},{"id":"s0002","text":"Selamat pagi."}]}"#
                        }]
                    }
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let translator = GeminiTranslator::new(test_config(vec!["key-one".into()]), None)
            .with_base_url(server.uri());

        let segments = vec![
            SegmentInput {
                id: "s0001".into(),
                text: "Hello <em>world</em>.".into(),
            },
            SegmentInput {
                id: "s0002".into(),
                text: "Good morning.".into(),
            },
        ];

        let result = translator.translate_batch(&segments, None).await.unwrap();
        assert_eq!(
            result.get("s0001").map(String::as_str),
            Some("Halo <em>dunia</em>.")
        );
        assert_eq!(
            result.get("s0002").map(String::as_str),
            Some("Selamat pagi.")
        );
    }

    #[tokio::test]
    async fn test_gemini_429_fallback_to_second_key() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(query_param("key", "key-1"))
            .respond_with(ResponseTemplate::new(429).set_body_json(json!({
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Rate limit exceeded (RPM)",
                    "details": [{ "retryDelay": "10s" }]
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(query_param("key", "key-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": r#"{"translations":[{"id":"s0001","text":"Bab Satu"}]}"#
                        }]
                    }
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let translator =
            GeminiTranslator::new(test_config(vec!["key-1".into(), "key-2".into()]), None)
                .with_base_url(server.uri());

        let segments = vec![SegmentInput {
            id: "s0001".into(),
            text: "Chapter One".into(),
        }];

        let result = translator.translate_batch(&segments, None).await.unwrap();
        assert_eq!(result.get("s0001").map(String::as_str), Some("Bab Satu"));
    }

    #[tokio::test]
    async fn test_gemini_anti_skipping_missing_id_retries() {
        let server = MockServer::start().await;

        // First response drops s0002
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": r#"{"translations":[{"id":"s0001","text":"Pertama"}]}"#
                        }]
                    }
                }]
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;

        // Second response returns all IDs
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": r#"{"translations":[{"id":"s0001","text":"Pertama"},{"id":"s0002","text":"Kedua"}]}"#
                        }]
                    }
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let translator = GeminiTranslator::new(test_config(vec!["key-1".into()]), None)
            .with_base_url(server.uri());

        let segments = vec![
            SegmentInput {
                id: "s0001".into(),
                text: "First".into(),
            },
            SegmentInput {
                id: "s0002".into(),
                text: "Second".into(),
            },
        ];

        let result = translator.translate_batch(&segments, None).await.unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result.get("s0001").map(String::as_str), Some("Pertama"));
        assert_eq!(result.get("s0002").map(String::as_str), Some("Kedua"));
    }
}
