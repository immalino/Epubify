use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{EpubError, Result};

/// Supported translation LLM providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    #[default]
    Gemini,
    Ollama,
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Provider::Gemini => write!(f, "gemini"),
            Provider::Ollama => write!(f, "ollama"),
        }
    }
}

impl FromStr for Provider {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gemini" => Ok(Provider::Gemini),
            "ollama" => Ok(Provider::Ollama),
            other => Err(EpubError::Config(format!("Unknown provider: {other}"))),
        }
    }
}

/// Strategy for rotating across multiple Gemini API keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RotateStrategy {
    #[default]
    RoundRobin,
    FallbackOnLimit,
}

impl fmt::Display for RotateStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RotateStrategy::RoundRobin => write!(f, "round_robin"),
            RotateStrategy::FallbackOnLimit => write!(f, "fallback_on_limit"),
        }
    }
}

impl FromStr for RotateStrategy {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "round_robin" => Ok(RotateStrategy::RoundRobin),
            "fallback_on_limit" => Ok(RotateStrategy::FallbackOnLimit),
            other => Err(EpubError::Config(format!(
                "Unknown rotate strategy: {other}"
            ))),
        }
    }
}

/// Policy when a chapter fails to translate completely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OnChapterFailure {
    #[default]
    Stop,
    Retry,
    Skip,
}

impl fmt::Display for OnChapterFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OnChapterFailure::Stop => write!(f, "stop"),
            OnChapterFailure::Retry => write!(f, "retry"),
            OnChapterFailure::Skip => write!(f, "skip"),
        }
    }
}

impl FromStr for OnChapterFailure {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stop" => Ok(OnChapterFailure::Stop),
            "retry" => Ok(OnChapterFailure::Retry),
            "skip" => Ok(OnChapterFailure::Skip),
            other => Err(EpubError::Config(format!(
                "Unknown on_chapter_failure policy: {other}"
            ))),
        }
    }
}

/// Output mode for generated EPUB content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputMode {
    #[default]
    FullTranslation,
    Bilingual,
    LanguageLearning,
}

impl fmt::Display for OutputMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OutputMode::FullTranslation => write!(f, "full"),
            OutputMode::Bilingual => write!(f, "bilingual"),
            OutputMode::LanguageLearning => write!(f, "learning"),
        }
    }
}

impl FromStr for OutputMode {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" | "full_translation" => Ok(OutputMode::FullTranslation),
            "bilingual" => Ok(OutputMode::Bilingual),
            "learning" | "language_learning" => Ok(OutputMode::LanguageLearning),
            other => Err(EpubError::Config(format!("Unknown output mode: {other}"))),
        }
    }
}

/// Ordering of original and translated text in Bilingual mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BilingualOrder {
    #[default]
    OriginalFirst,
    TranslationFirst,
}

impl fmt::Display for BilingualOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BilingualOrder::OriginalFirst => write!(f, "original_first"),
            BilingualOrder::TranslationFirst => write!(f, "translation_first"),
        }
    }
}

impl FromStr for BilingualOrder {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "original_first" | "orig" => Ok(BilingualOrder::OriginalFirst),
            "translation_first" | "trans" => Ok(BilingualOrder::TranslationFirst),
            other => Err(EpubError::Config(format!(
                "Unknown bilingual order: {other}"
            ))),
        }
    }
}

/// Granularity for bilingual alignment and language-learning notes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SegmentGranularity {
    #[default]
    PerParagraph,
    PerSentence,
}

impl fmt::Display for SegmentGranularity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SegmentGranularity::PerParagraph => write!(f, "paragraph"),
            SegmentGranularity::PerSentence => write!(f, "sentence"),
        }
    }
}

impl FromStr for SegmentGranularity {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "paragraph" | "per_paragraph" => Ok(SegmentGranularity::PerParagraph),
            "sentence" | "per_sentence" => Ok(SegmentGranularity::PerSentence),
            other => Err(EpubError::Config(format!("Unknown granularity: {other}"))),
        }
    }
}

/// Learner proficiency level for Language Learning mode explanations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProficiencyLevel {
    #[default]
    Beginner,
    Intermediate,
    Advanced,
}

impl fmt::Display for ProficiencyLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProficiencyLevel::Beginner => write!(f, "beginner"),
            ProficiencyLevel::Intermediate => write!(f, "intermediate"),
            ProficiencyLevel::Advanced => write!(f, "advanced"),
        }
    }
}

impl FromStr for ProficiencyLevel {
    type Err = EpubError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "beginner" | "pemula" => Ok(ProficiencyLevel::Beginner),
            "intermediate" | "menengah" => Ok(ProficiencyLevel::Intermediate),
            "advanced" | "mahir" => Ok(ProficiencyLevel::Advanced),
            other => Err(EpubError::Config(format!(
                "Unknown proficiency level: {other}"
            ))),
        }
    }
}

/// Test if a directory is writable by attempting to create and remove a temp file.
pub fn is_directory_writable(dir_path: &Path) -> bool {
    if std::fs::create_dir_all(dir_path).is_err() {
        return false;
    }
    let test_file = dir_path.join(format!(".write_test_{}", std::process::id()));
    match std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&test_file)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&test_file);
            true
        }
        Err(_) => false,
    }
}

/// Return the user-writable data directory for Epubify.
pub fn get_user_data_dir() -> PathBuf {
    let base = dirs::data_local_dir()
        .or_else(dirs::data_dir)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let user_dir = base.join("Epubify");
    let _ = std::fs::create_dir_all(&user_dir);
    user_dir
}

/// Return the user-writable documents directory for output.
pub fn get_user_documents_dir() -> PathBuf {
    if let Some(docs) = dirs::document_dir() {
        let dir = docs.join("Epubify");
        if std::fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }
    let fallback = get_user_data_dir().join("output");
    let _ = std::fs::create_dir_all(&fallback);
    fallback
}

/// Return default checkpoint directory, falling back to user data dir if CWD is read-only.
pub fn get_default_checkpoint_dir() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if is_directory_writable(&cwd) {
            return PathBuf::from(".epub_translate_cache");
        }
    }
    let cache_dir = get_user_data_dir().join("cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    cache_dir
}

/// Return default output directory, falling back to user documents dir if CWD is read-only.
pub fn get_default_output_dir() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if is_directory_writable(&cwd) {
            return PathBuf::from("output");
        }
    }
    let out_dir = get_user_documents_dir().join("output");
    let _ = std::fs::create_dir_all(&out_dir);
    out_dir
}

/// Return the active configuration path (`config.json`).
pub fn get_config_path() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if is_directory_writable(&cwd) {
            return PathBuf::from("config.json");
        }
    }
    get_user_data_dir().join("config.json")
}

/// Safely mask an API key for logs and messages.
pub fn mask_key(key: &str) -> String {
    let clean = key.trim();
    if clean.is_empty() {
        return "<empty>".to_string();
    }
    let char_count = clean.chars().count();
    if char_count <= 8 {
        return "***".to_string();
    }
    let first4: String = clean.chars().take(4).collect();
    let last4: String = clean
        .chars()
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{first4}...{last4}")
}

/// Parse and collect unique, non-empty API keys from CLI and environment.
///
/// Supports comma/space separated lists in `GEMINI_API_KEYS` and single `GEMINI_API_KEY`.
pub fn parse_api_keys(
    cli_keys: Option<&[String]>,
    env_multi: Option<&str>,
    env_single: Option<&str>,
) -> Vec<String> {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();

    let mut push_tokens = |raw: &str| {
        for token in raw.replace(',', " ").split_whitespace() {
            let clean = token.trim();
            if !clean.is_empty() && seen.insert(clean.to_string()) {
                keys.push(clean.to_string());
            }
        }
    };

    if let Some(cli) = cli_keys {
        for item in cli {
            push_tokens(item);
        }
    }

    let env_multi_val = env_multi
        .map(str::to_owned)
        .or_else(|| std::env::var("GEMINI_API_KEYS").ok())
        .unwrap_or_default();
    if !env_multi_val.is_empty() {
        push_tokens(&env_multi_val);
    }

    let env_single_val = env_single
        .map(str::to_owned)
        .or_else(|| std::env::var("GEMINI_API_KEY").ok())
        .unwrap_or_default();
    if !env_single_val.is_empty() {
        push_tokens(&env_single_val);
    }

    keys
}

/// Runtime configuration for EPUB translation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    pub provider: Provider,
    pub model: String,
    pub batch_size: usize,
    pub max_batch_chars: usize,
    pub source_lang: String,
    pub target_lang: String,
    pub style: String,
    pub request_timeout: f64,
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub ollama_base_url: String,
    pub api_keys: Vec<String>,
    pub max_retries: usize,
    pub max_retries_per_key: usize,
    pub key_cooldown_seconds: f64,
    pub checkpoint_dir: PathBuf,
    pub rotate_strategy: RotateStrategy,
    pub on_chapter_failure: OnChapterFailure,
    pub chapter_retry_cooldown: f64,
    pub prevent_incomplete_build: bool,
    pub translate_metadata: bool,
    pub dry_run: bool,
    pub verbose: bool,
    pub output_mode: OutputMode,
    pub bilingual_order: BilingualOrder,
    pub granularity: SegmentGranularity,
    pub proficiency_level: ProficiencyLevel,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            provider: Provider::Gemini,
            model: "gemini-3.5-flash-lite".to_string(),
            batch_size: 20,
            max_batch_chars: 3500,
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
            style: "natural".to_string(),
            request_timeout: 60.0,
            input_dir: PathBuf::from("input"),
            output_dir: get_default_output_dir(),
            ollama_base_url: "http://localhost:11434".to_string(),
            api_keys: Vec::new(),
            max_retries: 5,
            max_retries_per_key: 3,
            key_cooldown_seconds: 60.0,
            checkpoint_dir: get_default_checkpoint_dir(),
            rotate_strategy: RotateStrategy::RoundRobin,
            on_chapter_failure: OnChapterFailure::Stop,
            chapter_retry_cooldown: 60.0,
            prevent_incomplete_build: true,
            translate_metadata: false,
            dry_run: false,
            verbose: false,
            output_mode: OutputMode::FullTranslation,
            bilingual_order: BilingualOrder::OriginalFirst,
            granularity: SegmentGranularity::PerParagraph,
            proficiency_level: ProficiencyLevel::Beginner,
        }
    }
}

/// Optional overrides applied on top of environment variables when building [`Config`].
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub provider: Option<Provider>,
    pub model: Option<String>,
    pub batch_size: Option<usize>,
    pub max_batch_chars: Option<usize>,
    pub source_lang: Option<String>,
    pub target_lang: Option<String>,
    pub style: Option<String>,
    pub request_timeout: Option<f64>,
    pub input_dir: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub ollama_base_url: Option<String>,
    pub api_keys: Option<Vec<String>>,
    pub max_retries: Option<usize>,
    pub max_retries_per_key: Option<usize>,
    pub key_cooldown_seconds: Option<f64>,
    pub checkpoint_dir: Option<PathBuf>,
    pub rotate_strategy: Option<RotateStrategy>,
    pub on_chapter_failure: Option<OnChapterFailure>,
    pub chapter_retry_cooldown: Option<f64>,
    pub prevent_incomplete_build: Option<bool>,
    pub translate_metadata: Option<bool>,
    pub dry_run: Option<bool>,
    pub verbose: Option<bool>,
    pub output_mode: Option<OutputMode>,
    pub bilingual_order: Option<BilingualOrder>,
    pub granularity: Option<SegmentGranularity>,
    pub proficiency_level: Option<ProficiencyLevel>,
}

impl Config {
    /// Create a default configuration tuned for the given [`Provider`].
    pub fn default_for_provider(provider: Provider) -> Self {
        let mut cfg = Self {
            provider,
            ..Self::default()
        };
        match provider {
            Provider::Gemini => {
                cfg.model = "gemini-3.5-flash-lite".to_string();
                cfg.batch_size = 20;
                cfg.request_timeout = 60.0;
            }
            Provider::Ollama => {
                cfg.model = "translategemma:4b".to_string();
                cfg.batch_size = 5;
                cfg.request_timeout = 120.0;
            }
        }
        cfg
    }

    /// Load configuration from `.env` / environment variables and apply explicit overrides.
    pub fn from_env_and_overrides(overrides: ConfigOverrides) -> Self {
        let _ = dotenvy::dotenv();

        let provider = overrides
            .provider
            .or_else(|| {
                std::env::var("TRANSLATION_PROVIDER")
                    .ok()
                    .or_else(|| std::env::var("PROVIDER").ok())
                    .and_then(|v| v.parse::<Provider>().ok())
            })
            .unwrap_or(Provider::Gemini);

        let mut cfg = Self::default_for_provider(provider);

        cfg.api_keys = parse_api_keys(overrides.api_keys.as_deref(), None, None);

        if let Some(url) = overrides
            .ollama_base_url
            .or_else(|| std::env::var("OLLAMA_BASE_URL").ok())
            .filter(|s| !s.is_empty())
        {
            cfg.ollama_base_url = url;
        }

        if let Some(model) = overrides
            .model
            .or_else(|| match provider {
                Provider::Gemini => std::env::var("GEMINI_MODEL").ok(),
                Provider::Ollama => std::env::var("OLLAMA_MODEL")
                    .ok()
                    .or_else(|| std::env::var("MODEL").ok()),
            })
            .filter(|s| !s.is_empty())
        {
            cfg.model = model;
        }

        if let Some(batch_size) = overrides.batch_size.or_else(|| {
            std::env::var("BATCH_SIZE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        }) {
            cfg.batch_size = batch_size;
        }

        if let Some(timeout) = overrides.request_timeout.or_else(|| {
            std::env::var("REQUEST_TIMEOUT")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
        }) {
            cfg.request_timeout = timeout;
        }

        if let Some(max_retries) = overrides.max_retries.or_else(|| {
            std::env::var("MAX_RETRIES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        }) {
            cfg.max_retries = max_retries;
        }

        if let Some(input_dir) = overrides
            .input_dir
            .or_else(|| std::env::var("INPUT_DIR").ok().map(PathBuf::from))
        {
            cfg.input_dir = input_dir;
        }

        if let Some(output_dir) = overrides
            .output_dir
            .or_else(|| std::env::var("OUTPUT_DIR").ok().map(PathBuf::from))
        {
            cfg.output_dir = output_dir;
        }

        if let Some(policy) = overrides.on_chapter_failure.or_else(|| {
            std::env::var("ON_CHAPTER_FAILURE")
                .ok()
                .and_then(|v| v.parse::<OnChapterFailure>().ok())
        }) {
            cfg.on_chapter_failure = policy;
        }

        if let Some(cooldown) = overrides.chapter_retry_cooldown.or_else(|| {
            std::env::var("CHAPTER_RETRY_COOLDOWN")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
        }) {
            cfg.chapter_retry_cooldown = cooldown;
        }

        if let Some(prevent) = overrides.prevent_incomplete_build {
            cfg.prevent_incomplete_build = prevent;
        } else if let Ok(raw) = std::env::var("PREVENT_INCOMPLETE_BUILD") {
            cfg.prevent_incomplete_build = matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "true" | "1" | "yes"
            );
        }

        if let Some(v) = overrides.max_batch_chars {
            cfg.max_batch_chars = v;
        }
        if let Some(v) = overrides.source_lang {
            cfg.source_lang = v;
        }
        if let Some(v) = overrides.target_lang {
            cfg.target_lang = v;
        }
        if let Some(v) = overrides.style {
            cfg.style = v;
        }
        if let Some(v) = overrides.max_retries_per_key {
            cfg.max_retries_per_key = v;
        }
        if let Some(v) = overrides.key_cooldown_seconds {
            cfg.key_cooldown_seconds = v;
        }
        if let Some(v) = overrides.checkpoint_dir {
            cfg.checkpoint_dir = v;
        }
        if let Some(v) = overrides.rotate_strategy {
            cfg.rotate_strategy = v;
        }
        if let Some(v) = overrides.translate_metadata {
            cfg.translate_metadata = v;
        }
        if let Some(v) = overrides.dry_run {
            cfg.dry_run = v;
        }
        if let Some(v) = overrides.verbose {
            cfg.verbose = v;
        }
        if let Some(v) = overrides.output_mode {
            cfg.output_mode = v;
        }
        if let Some(v) = overrides.bilingual_order {
            cfg.bilingual_order = v;
        }
        if let Some(v) = overrides.granularity {
            cfg.granularity = v;
        }
        if let Some(v) = overrides.proficiency_level {
            cfg.proficiency_level = v;
        }

        cfg
    }

    /// Load configuration from `config.json` (or default path).
    ///
    /// If the file does not exist, returns default settings with no API keys.
    pub fn load(file_path: Option<&Path>) -> Result<Self> {
        let path = file_path
            .map(Path::to_path_buf)
            .unwrap_or_else(get_config_path);

        if !path.is_file() {
            return Ok(Self::default());
        }

        let content = std::fs::read_to_string(&path)?;
        let cfg: Self = serde_json::from_str(&content)?;
        Ok(cfg)
    }

    /// Persist configuration to `config.json` (or default path).
    pub fn save(&self, file_path: Option<&Path>) -> Result<()> {
        let path = file_path
            .map(Path::to_path_buf)
            .unwrap_or_else(get_config_path);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, json)?;
        Ok(())
    }

    /// Return a safe summary of available API keys for logging.
    pub fn masked_keys_summary(&self) -> String {
        if self.api_keys.is_empty() {
            return "No API keys configured".to_string();
        }
        let masked: Vec<String> = self.api_keys.iter().map(|k| mask_key(k)).collect();
        format!("{} key(s): {}", self.api_keys.len(), masked.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_key_variants() {
        assert_eq!(mask_key(""), "<empty>");
        assert_eq!(mask_key("   "), "<empty>");
        assert_eq!(mask_key("abc"), "***");
        assert_eq!(mask_key("12345678"), "***");
        assert_eq!(mask_key("AIzaSyAbCdEfGhIj12344xK9"), "AIza...4xK9");
    }

    #[test]
    fn test_parse_api_keys_dedup_and_delimiters() {
        let cli = vec!["cli_key_1, cli_key_2".to_string()];
        let keys = parse_api_keys(Some(&cli), Some("key1, key2 key1 cli_key_2"), Some("key3"));
        assert_eq!(keys, vec!["cli_key_1", "cli_key_2", "key1", "key2", "key3"]);
    }

    #[test]
    fn test_config_defaults_per_provider() {
        let gemini = Config::default_for_provider(Provider::Gemini);
        assert_eq!(gemini.provider, Provider::Gemini);
        assert_eq!(gemini.model, "gemini-3.5-flash-lite");
        assert_eq!(gemini.batch_size, 20);
        assert_eq!(gemini.request_timeout, 60.0);

        let ollama = Config::default_for_provider(Provider::Ollama);
        assert_eq!(ollama.provider, Provider::Ollama);
        assert_eq!(ollama.model, "translategemma:4b");
        assert_eq!(ollama.batch_size, 5);
        assert_eq!(ollama.request_timeout, 120.0);
    }

    #[test]
    fn test_config_json_roundtrip() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let cfg_path = tmp.path().join("config.json");

        let mut original = Config::default_for_provider(Provider::Ollama);
        original.api_keys = vec!["secret_key_123456".to_string()];
        original.rotate_strategy = RotateStrategy::FallbackOnLimit;
        original.on_chapter_failure = OnChapterFailure::Skip;
        original.max_batch_chars = 4200;

        original.save(Some(&cfg_path)).expect("save config");
        let loaded = Config::load(Some(&cfg_path)).expect("load config");

        assert_eq!(loaded, original);
    }
}
