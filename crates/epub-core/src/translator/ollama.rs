use std::collections::{HashMap, HashSet};
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};

use crate::config::Config;
use crate::error::{EpubError, Result};
use crate::glossary::Glossary;
use crate::translator::{
    build_mode_instructions, parse_translation_response, requires_structured_output,
    strip_json_code_fences, SegmentInput, Translator,
};

/// Translates text segments via local Ollama HTTP API (`/api/chat`).
#[derive(Debug)]
pub struct OllamaTranslator {
    pub config: Config,
    pub glossary: Option<Glossary>,
    base_url: String,
    client: Client,
}

impl OllamaTranslator {
    pub fn new(config: Config, glossary: Option<Glossary>) -> Self {
        let base_url = config.ollama_base_url.trim_end_matches('/').to_string();
        let timeout = Duration::from_secs_f64(config.request_timeout.max(1.0));
        let client = Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            config,
            glossary,
            base_url,
            client,
        }
    }

    /// Override the Ollama base URL (useful for testing with `wiremock`).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn build_system_instruction(&self) -> String {
        let glossary_part = self
            .glossary
            .as_ref()
            .map(Glossary::format_for_prompt)
            .unwrap_or_default();

        let mode_section = build_mode_instructions(&self.config);
        let format_line = if requires_structured_output(&self.config) {
            "Follow the structured JSON output format described below."
        } else {
            "Return ONLY valid JSON: {\"translations\": [{\"id\": \"...\", \"text\": \"...\"}]}."
        };

        let mut instruction = format!(
            "You are a professional literary translator from {} to {}.\n\
            Your goal is to accurately convey the meaning of the source text while maintaining a natural, literary tone.\n\
            Preserve all inline HTML tags (<em>, <strong>, <i>, <b>, <span>, <a>) wrapping the corresponding translated words.\n\
            {}",
            self.config.source_lang, self.config.target_lang, format_line
        );

        if !mode_section.trim().is_empty() {
            instruction.push_str("\n\n");
            instruction.push_str(mode_section.trim());
        }

        if !glossary_part.trim().is_empty() {
            instruction.push_str("\n\n");
            instruction.push_str(glossary_part.trim());
        }

        instruction
    }

    async fn call_chat(
        &self,
        segments: &[SegmentInput],
        prev_context: Option<&str>,
    ) -> Result<String> {
        let url = format!("{}/api/chat", self.base_url);
        let system_instruction = self.build_system_instruction();

        let mut user_prompt = format!(
            "Translate the following segments from {} to {}:\n\n",
            self.config.source_lang, self.config.target_lang
        );
        if let Some(ctx) = prev_context.filter(|s| !s.trim().is_empty()) {
            user_prompt.push_str(&format!("[Previous context: {}]\n\n", ctx.trim()));
        }
        let segments_json =
            serde_json::to_string_pretty(segments).unwrap_or_else(|_| "[]".to_string());
        user_prompt.push_str(&segments_json);

        let payload = json!({
            "model": self.config.model,
            "messages": [
                { "role": "system", "content": system_instruction },
                { "role": "user", "content": user_prompt }
            ],
            "format": "json",
            "stream": false,
            "options": {
                "temperature": 0.1,
                "top_p": 0.95
            }
        });

        let resp = self
            .client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                EpubError::TranslationFailed(format!(
                    "Cannot connect to Ollama at {}: {e}",
                    self.base_url
                ))
            })?;

        let status = resp.status();
        let body = resp.text().await.map_err(|e| {
            EpubError::TranslationFailed(format!("Failed reading Ollama response: {e}"))
        })?;

        if !status.is_success() {
            return Err(EpubError::TranslationFailed(format!(
                "Ollama HTTP {status}: {body}"
            )));
        }

        let val: Value = serde_json::from_str(&body)?;
        let content = val
            .pointer("/message/content")
            .and_then(Value::as_str)
            .or_else(|| val.get("response").and_then(Value::as_str))
            .ok_or_else(|| {
                EpubError::TranslationFailed("Empty content in Ollama /api/chat response".into())
            })?;

        Ok(content.trim().to_string())
    }
}

#[async_trait]
impl Translator for OllamaTranslator {
    async fn translate_batch(
        &self,
        segments: &[SegmentInput],
        prev_context: Option<&str>,
    ) -> Result<HashMap<String, String>> {
        if segments.is_empty() {
            return Ok(HashMap::new());
        }

        let expected_ids: HashSet<String> = segments.iter().map(|s| s.id.clone()).collect();
        let max_attempts = self.config.max_retries.max(1);
        let mut last_err = String::new();

        for attempt in 1..=max_attempts {
            match self.call_chat(segments, prev_context).await {
                Ok(raw_content) => {
                    let clean = strip_json_code_fences(&raw_content);
                    match parse_translation_response(clean, &self.config, &expected_ids) {
                        Ok(map) => {
                            if map.len() == expected_ids.len() {
                                return Ok(map);
                            }
                            last_err = format!(
                                "Ollama dropped {} segment(s)",
                                expected_ids.len() - map.len()
                            );
                        }
                        Err(e) => {
                            last_err = format!("Invalid JSON from Ollama: {e}");
                        }
                    }
                }
                Err(e) => {
                    last_err = e.to_string();
                }
            }
            tracing::warn!("Ollama attempt {attempt}/{max_attempts} failed: {last_err}");
        }

        Err(EpubError::TranslationFailed(format!(
            "Ollama failed after {max_attempts} attempt(s): {last_err}"
        )))
    }

    async fn test_connection(&self) -> Result<()> {
        let url = format!("{}/api/version", self.base_url);
        let resp =
            self.client.get(&url).send().await.map_err(|e| {
                EpubError::TranslationFailed(format!("Ollama connection failed: {e}"))
            })?;

        if resp.status().is_success() {
            Ok(())
        } else {
            Err(EpubError::TranslationFailed(format!(
                "Ollama /api/version returned {}",
                resp.status()
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Provider;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn test_ollama_translate_batch_mock() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .and(body_partial_json(json!({
                "model": "translategemma:4b",
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "message": {
                    "role": "assistant",
                    "content": r#"{"translations":[{"id":"s0001","text":"Halo dunia."}]}"#
                },
                "done": true
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut cfg = Config::default_for_provider(Provider::Ollama);
        cfg.ollama_base_url = server.uri();
        cfg.max_retries = 1;

        let translator = OllamaTranslator::new(cfg, None);
        let segments = vec![SegmentInput {
            id: "s0001".into(),
            text: "Hello world.".into(),
        }];

        let result = translator.translate_batch(&segments, None).await.unwrap();
        assert_eq!(result.get("s0001").map(String::as_str), Some("Halo dunia."));
    }
}
