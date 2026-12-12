use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::config::{mask_key, RotateStrategy};
use crate::error::{EpubError, Result};

/// Classification of Gemini quota / rate-limit errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotaLimitType {
    Rpm,
    Tpm,
    Rpd,
    ZeroLimit,
    Unknown,
}

impl QuotaLimitType {
    pub fn as_str(&self) -> &'static str {
        match self {
            QuotaLimitType::Rpm => "RPM",
            QuotaLimitType::Tpm => "TPM",
            QuotaLimitType::Rpd => "RPD",
            QuotaLimitType::ZeroLimit => "ZERO_LIMIT",
            QuotaLimitType::Unknown => "UNKNOWN",
        }
    }
}

/// Structured representation of quota limit details extracted from Gemini API errors.
#[derive(Debug, Clone)]
pub struct GeminiQuotaDetails {
    pub is_quota_error: bool,
    pub limit_type: QuotaLimitType,
    pub retry_delay: Option<f64>,
    pub message: String,
}

impl GeminiQuotaDetails {
    pub fn is_daily_or_zero(&self) -> bool {
        matches!(
            self.limit_type,
            QuotaLimitType::Rpd | QuotaLimitType::ZeroLimit
        )
    }
}

/// Extract quota failure details from an HTTP status and response body.
pub fn extract_gemini_quota_details(
    status_code: u16,
    body: &str,
    retry_after_header: Option<&str>,
) -> GeminiQuotaDetails {
    let lower = body.to_ascii_lowercase();
    let is_quota = status_code == 429
        || lower.contains("resource_exhausted")
        || lower.contains("quota")
        || lower.contains("rate limit");

    if !is_quota {
        return GeminiQuotaDetails {
            is_quota_error: false,
            limit_type: QuotaLimitType::Unknown,
            retry_delay: None,
            message: body.to_string(),
        };
    }

    let mut retry_delay = retry_after_header.and_then(|h| h.trim().parse::<f64>().ok());
    let mut combined_meta = lower.clone();
    let mut limit_is_zero = false;

    if let Ok(json_val) = serde_json::from_str::<Value>(body) {
        if let Some(details) = json_val.pointer("/error/details").and_then(Value::as_array) {
            for item in details {
                if let Some(delay_str) = item.get("retryDelay").and_then(Value::as_str) {
                    if let Some(secs) = parse_seconds_prefix(delay_str) {
                        retry_delay = Some(secs);
                    }
                }
                if let Some(meta) = item.get("metadata").and_then(Value::as_object) {
                    for (k, v) in meta {
                        if let Some(vs) = v.as_str() {
                            combined_meta.push(' ');
                            combined_meta.push_str(&vs.to_ascii_lowercase());
                            if (k == "quotaLimit" || k == "quotaLimitValue") && vs.trim() == "0" {
                                limit_is_zero = true;
                            }
                        }
                    }
                }
                if let Some(violations) = item.get("violations").and_then(Value::as_array) {
                    for v in violations {
                        if let Some(desc) = v.get("description").and_then(Value::as_str) {
                            combined_meta.push(' ');
                            combined_meta.push_str(&desc.to_ascii_lowercase());
                        }
                        if let Some(qid) = v.get("quotaId").and_then(Value::as_str) {
                            combined_meta.push(' ');
                            combined_meta.push_str(&qid.to_ascii_lowercase());
                        }
                    }
                }
            }
        }
    }

    let limit_type = if limit_is_zero
        || combined_meta.contains("limit: 0")
        || combined_meta.contains("limit=0")
        || combined_meta.contains("limit '0'")
    {
        QuotaLimitType::ZeroLimit
    } else if combined_meta.contains("perday")
        || combined_meta.contains("requestsperday")
        || combined_meta.contains("per_day")
        || combined_meta.contains("per day")
        || combined_meta.contains("rpd")
        || combined_meta.contains("daily")
    {
        QuotaLimitType::Rpd
    } else if combined_meta.contains("tokensperminute")
        || combined_meta.contains("tpm")
        || (combined_meta.contains("token") && combined_meta.contains("minute"))
    {
        QuotaLimitType::Tpm
    } else if combined_meta.contains("perminute")
        || combined_meta.contains("requestsperminute")
        || combined_meta.contains("per_minute")
        || combined_meta.contains("rpm")
        || (combined_meta.contains("request") && combined_meta.contains("minute"))
        || retry_delay.is_some_and(|d| d <= 120.0)
    {
        QuotaLimitType::Rpm
    } else {
        QuotaLimitType::Unknown
    };

    GeminiQuotaDetails {
        is_quota_error: true,
        limit_type,
        retry_delay,
        message: body.to_string(),
    }
}

fn parse_seconds_prefix(raw: &str) -> Option<f64> {
    let trimmed = raw.trim().trim_end_matches('s');
    trimmed.parse::<f64>().ok()
}

/// Tracks state and cooldown for a single API key.
#[derive(Debug, Clone)]
pub struct KeyRecord {
    pub key: String,
    pub cooldown_until: Option<Instant>,
    pub failed_attempts: usize,
    pub success_count: usize,
    pub is_disabled: bool,
    pub daily_exhausted: bool,
    pub disable_reason: Option<String>,
}

impl KeyRecord {
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            cooldown_until: None,
            failed_attempts: 0,
            success_count: 0,
            is_disabled: false,
            daily_exhausted: false,
            disable_reason: None,
        }
    }

    pub fn is_available_at(&self, now: Instant) -> bool {
        !self.is_disabled
            && !self.daily_exhausted
            && self.cooldown_until.is_none_or(|until| now >= until)
    }
}

#[derive(Debug)]
struct KeyManagerInner {
    records: Vec<KeyRecord>,
    current_idx: usize,
}

/// Manages rotation, quota cooldowns, and fallback across multiple Gemini API keys.
#[derive(Debug)]
pub struct KeyManager {
    inner: Mutex<KeyManagerInner>,
    default_cooldown: Duration,
    strategy: RotateStrategy,
}

impl KeyManager {
    pub fn new(
        api_keys: Vec<String>,
        default_cooldown_seconds: f64,
        strategy: RotateStrategy,
    ) -> Self {
        let records = api_keys.into_iter().map(KeyRecord::new).collect();
        Self {
            inner: Mutex::new(KeyManagerInner {
                records,
                current_idx: 0,
            }),
            default_cooldown: Duration::from_secs_f64(default_cooldown_seconds.max(0.0)),
            strategy,
        }
    }

    pub fn total_keys(&self) -> usize {
        self.inner.lock().expect("key manager lock").records.len()
    }

    pub fn active_key_count(&self) -> usize {
        self.inner
            .lock()
            .expect("key manager lock")
            .records
            .iter()
            .filter(|r| !r.is_disabled && !r.daily_exhausted)
            .count()
    }

    pub fn has_keys(&self) -> bool {
        self.inner
            .lock()
            .expect("key manager lock")
            .records
            .iter()
            .any(|r| !r.is_disabled)
    }

    pub fn has_available_keys_today(&self) -> bool {
        self.active_key_count() > 0
    }

    /// Return the next available healthy key that has not yet been attempted in this batch.
    pub fn get_unattempted_key(&self, attempted_keys: &HashSet<String>) -> Option<String> {
        let mut guard = self.inner.lock().expect("key manager lock");
        let n = guard.records.len();
        if n == 0 {
            return None;
        }
        let now = Instant::now();
        let start = guard.current_idx % n;

        for i in 0..n {
            let idx = (start + i) % n;
            let rec = &guard.records[idx];
            if rec.is_available_at(now) && !attempted_keys.contains(&rec.key) {
                let key = rec.key.clone();
                if self.strategy == RotateStrategy::RoundRobin {
                    guard.current_idx = (idx + 1) % n;
                } else {
                    guard.current_idx = idx;
                }
                return Some(key);
            }
        }
        None
    }

    /// Return the next available healthy key, sleeping if all active keys are on temporary cooldown.
    pub async fn get_active_key(&self, max_wait_seconds: f64) -> Result<String> {
        let sleep_dur = {
            let mut guard = self.inner.lock().expect("key manager lock");
            let total_keys = guard.records.len();

            if total_keys == 0 {
                return Err(EpubError::Config(
                    "No Gemini API keys configured.".to_string(),
                ));
            }

            let any_active = guard
                .records
                .iter()
                .any(|r| !r.is_disabled && !r.daily_exhausted);

            if !any_active {
                let daily_count = guard.records.iter().filter(|r| r.daily_exhausted).count();
                if daily_count > 0 {
                    return Err(EpubError::DailyQuotaExhausted {
                        total_keys,
                        message: format!(
                            "All {total_keys} Gemini API key(s) have exhausted their daily quota (RPD) or hit limit: 0."
                        ),
                    });
                }
                return Err(EpubError::TranslationFailed(
                    "All Gemini API keys are disabled (403 Permission Denied).".to_string(),
                ));
            }

            let now = Instant::now();
            let start = guard.current_idx % total_keys;

            for i in 0..total_keys {
                let idx = (start + i) % total_keys;
                if guard.records[idx].is_available_at(now) {
                    let key = guard.records[idx].key.clone();
                    if self.strategy == RotateStrategy::RoundRobin {
                        guard.current_idx = (idx + 1) % total_keys;
                    } else {
                        guard.current_idx = idx;
                    }
                    return Ok(key);
                }
            }

            // All active keys are on temporary cooldown; find the earliest expiration
            let earliest = guard
                .records
                .iter()
                .filter(|r| !r.is_disabled && !r.daily_exhausted)
                .min_by_key(|r| r.cooldown_until.unwrap_or(now))
                .expect("at least one active key");

            let wait = earliest
                .cooldown_until
                .map(|u| u.saturating_duration_since(now))
                .unwrap_or_else(|| Duration::from_millis(100));

            if wait.as_secs_f64() > max_wait_seconds {
                return Err(EpubError::TranslationFailed(format!(
                    "Key cooldown wait ({:.1}s) exceeds max wait ({:.1}s).",
                    wait.as_secs_f64(),
                    max_wait_seconds
                )));
            }

            tracing::warn!(
                "All active Gemini API keys are on cooldown. Waiting {:.1}s for key {}...",
                wait.as_secs_f64(),
                mask_key(&earliest.key)
            );
            (wait + Duration::from_millis(50), earliest.key.clone())
        };

        tokio::time::sleep(sleep_dur.0).await;
        Ok(sleep_dur.1)
    }

    pub fn mark_disabled(&self, key: &str, reason: &str) {
        let mut guard = self.inner.lock().expect("key manager lock");
        if let Some(rec) = guard.records.iter_mut().find(|r| r.key == key) {
            rec.is_disabled = true;
            rec.disable_reason = Some(reason.to_string());
            tracing::error!("API Key {} disabled ({})", mask_key(key), reason);
        }
    }

    pub fn mark_daily_exhausted(&self, key: &str, details: Option<&GeminiQuotaDetails>) {
        let mut guard = self.inner.lock().expect("key manager lock");
        if let Some(rec) = guard.records.iter_mut().find(|r| r.key == key) {
            rec.daily_exhausted = true;
            let type_str = details.map_or("RPD", |d| d.limit_type.as_str());
            rec.disable_reason = Some(format!("Quota Exhausted: {type_str}"));
            tracing::error!(
                "API Key {} reached daily/zero quota ({})",
                mask_key(key),
                type_str
            );
        }
    }

    pub fn mark_rate_limited(
        &self,
        key: &str,
        cooldown_seconds: Option<f64>,
        details: Option<&GeminiQuotaDetails>,
    ) {
        let dur = cooldown_seconds
            .map(|s| Duration::from_secs_f64(s.max(0.0)))
            .unwrap_or(self.default_cooldown);

        let mut guard = self.inner.lock().expect("key manager lock");
        if let Some(rec) = guard.records.iter_mut().find(|r| r.key == key) {
            rec.cooldown_until = Some(Instant::now() + dur);
            rec.failed_attempts += 1;
            let limit_info = details.map_or("", |d| d.limit_type.as_str());
            tracing::warn!(
                "API Key {} rate limited ({limit_info}). Cooldown {:.1}s.",
                mask_key(key),
                dur.as_secs_f64()
            );
        }
    }

    pub fn mark_success(&self, key: &str) {
        let mut guard = self.inner.lock().expect("key manager lock");
        if let Some(rec) = guard.records.iter_mut().find(|r| r.key == key) {
            rec.failed_attempts = 0;
            rec.success_count += 1;
        }
    }

    pub fn get_status_summary(&self) -> String {
        let guard = self.inner.lock().expect("key manager lock");
        if guard.records.is_empty() {
            return "No keys configured".to_string();
        }
        let now = Instant::now();
        guard
            .records
            .iter()
            .map(|rec| {
                let masked = mask_key(&rec.key);
                if rec.daily_exhausted {
                    format!("{masked}(daily_exhausted)")
                } else if rec.is_disabled {
                    format!("{masked}(disabled)")
                } else if rec.is_available_at(now) {
                    format!("{masked}(ready, ok:{})", rec.success_count)
                } else {
                    let rem = rec
                        .cooldown_until
                        .map(|u| u.saturating_duration_since(now).as_secs())
                        .unwrap_or(0);
                    format!("{masked}(cooldown:{rem}s)")
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_key_manager_round_robin_and_cooldown() {
        let km = KeyManager::new(
            vec!["key1".into(), "key2".into(), "key3".into()],
            0.2,
            RotateStrategy::RoundRobin,
        );

        assert_eq!(km.get_active_key(5.0).await.unwrap(), "key1");
        assert_eq!(km.get_active_key(5.0).await.unwrap(), "key2");
        assert_eq!(km.get_active_key(5.0).await.unwrap(), "key3");

        // Put key1 on short cooldown (150ms)
        km.mark_rate_limited("key1", Some(0.15), None);

        // Next call should skip key1 and return key2
        assert_eq!(km.get_active_key(5.0).await.unwrap(), "key2");
        assert_eq!(km.get_active_key(5.0).await.unwrap(), "key3");

        // Wait for key1 cooldown to expire
        tokio::time::sleep(Duration::from_millis(180)).await;
        assert_eq!(km.get_active_key(5.0).await.unwrap(), "key1");
    }

    #[tokio::test]
    async fn test_key_manager_all_daily_exhausted() {
        let km = KeyManager::new(
            vec!["key1".into(), "key2".into()],
            60.0,
            RotateStrategy::RoundRobin,
        );

        km.mark_daily_exhausted("key1", None);
        assert!(km.has_available_keys_today());

        km.mark_daily_exhausted("key2", None);
        assert!(!km.has_available_keys_today());

        let err = km.get_active_key(5.0).await.unwrap_err();
        assert!(
            matches!(err, EpubError::DailyQuotaExhausted { total_keys: 2, .. }),
            "expected DailyQuotaExhausted, got {err:?}"
        );
    }
}
