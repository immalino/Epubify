use thiserror::Error;

/// Centralized error type for `epub-core`.
#[derive(Debug, Error)]
pub enum EpubError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("XML error: {0}")]
    Xml(String),

    #[error("Invalid EPUB: {0}")]
    InvalidEpub(String),

    #[error("Daily quota exhausted across all {total_keys} API key(s): {message}")]
    DailyQuotaExhausted { total_keys: usize, message: String },

    #[error("Translation failed: {0}")]
    TranslationFailed(String),

    #[error("Configuration error: {0}")]
    Config(String),
}

/// Convenience result alias using [`EpubError`].
pub type Result<T> = std::result::Result<T, EpubError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display_messages() {
        let errors: Vec<EpubError> = vec![
            EpubError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing file",
            )),
            EpubError::Zip(zip::result::ZipError::FileNotFound),
            EpubError::Json(serde_json::from_str::<serde_json::Value>("{invalid").unwrap_err()),
            EpubError::Xml("unclosed tag".to_string()),
            EpubError::InvalidEpub("missing mimetype".to_string()),
            EpubError::DailyQuotaExhausted {
                total_keys: 3,
                message: "limit: 0".to_string(),
            },
            EpubError::TranslationFailed("timeout".to_string()),
            EpubError::Config("invalid batch size".to_string()),
        ];

        for err in errors {
            let msg = err.to_string();
            assert!(!msg.trim().is_empty(), "error display should not be empty");
        }
    }

    #[test]
    fn test_error_from_io() {
        fn fallible_io() -> Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "access denied",
            ))?;
            Ok(())
        }

        let err = fallible_io().unwrap_err();
        assert!(matches!(err, EpubError::Io(_)));
        assert!(err.to_string().contains("access denied"));
    }
}
