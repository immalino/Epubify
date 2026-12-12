use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{EpubError, Result};

/// Manages translation terms, character names, and style notes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Glossary {
    pub terms: BTreeMap<String, String>,
    pub notes: String,
    #[serde(skip)]
    pub source_path: Option<PathBuf>,
}

impl Glossary {
    /// Create a new [`Glossary`] with the given terms and notes.
    pub fn new(terms: BTreeMap<String, String>, notes: impl Into<String>) -> Self {
        Self {
            terms,
            notes: notes.into(),
            source_path: None,
        }
    }

    /// Load a glossary from a JSON file.
    ///
    /// Supports three JSON formats:
    /// 1. `{"terms": {"Kael": "Kael"}, "notes": "..."}`
    /// 2. Flat object `{"Kael": "Kael", "notes": "..."}`
    /// 3. Array of objects `[{"source": "Kael", "target": "Kael"}]` (or `from`/`to`, `en`/`id`)
    pub fn load(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Err(EpubError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Glossary file not found: {}", path.display()),
            )));
        }

        let content = std::fs::read_to_string(path)?;
        let data: Value = serde_json::from_str(&content)?;
        Self::from_json_value(data, Some(path.to_path_buf()))
    }

    /// Parse a glossary from an already-parsed [`serde_json::Value`].
    pub fn from_json_value(data: Value, source_path: Option<PathBuf>) -> Result<Self> {
        let mut terms = BTreeMap::new();
        let mut notes = String::new();

        match data {
            Value::Object(map) => {
                if let Some(Value::Object(terms_map)) = map.get("terms") {
                    for (k, v) in terms_map {
                        if let Some(val_str) = json_scalar_to_string(v) {
                            terms.insert(k.clone(), val_str);
                        }
                    }
                    if let Some(n) = map.get("notes").and_then(Value::as_str) {
                        notes = n.to_string();
                    }
                } else {
                    for (k, v) in map {
                        if k == "notes" {
                            if let Some(n) = v.as_str() {
                                notes = n.to_string();
                            }
                        } else if let Some(val_str) = json_scalar_to_string(&v) {
                            terms.insert(k, val_str);
                        }
                    }
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    if let Value::Object(obj) = item {
                        let src = first_non_empty_str(&obj, &["source", "from", "en"]);
                        let tgt = first_non_empty_str(&obj, &["target", "to", "id"]);
                        if let (Some(s), Some(t)) = (src, tgt) {
                            terms.insert(s, t);
                        }
                    }
                }
            }
            _ => {
                return Err(EpubError::Config(
                    "Glossary JSON must be an object or array".to_string(),
                ));
            }
        }

        Ok(Self {
            terms,
            notes,
            source_path,
        })
    }

    /// Deterministic SHA-256 hash (first 16 hex characters) of glossary content.
    pub fn hash(&self) -> String {
        #[derive(Serialize)]
        struct CanonicalGlossary<'a> {
            notes: &'a str,
            terms: &'a BTreeMap<String, String>,
        }

        let payload = serde_json::to_string(&CanonicalGlossary {
            notes: &self.notes,
            terms: &self.terms,
        })
        .unwrap_or_default();

        let digest = Sha256::digest(payload.as_bytes());
        hex::encode(digest).chars().take(16).collect()
    }

    /// Generate prompt text representing glossary rules.
    pub fn format_for_prompt(&self) -> String {
        if self.terms.is_empty() && self.notes.is_empty() {
            return String::new();
        }

        let mut lines = vec!["\n[PANDUAN GLOSARIUM & KONSISTENSI ISTILAH]".to_string()];
        if !self.terms.is_empty() {
            lines.push(
                "Harap terjemahkan istilah/nama berikut persis sesuai padanan ini:".to_string(),
            );
            for (src, tgt) in &self.terms {
                lines.push(format!("- {src} => {tgt}"));
            }
        }

        if !self.notes.trim().is_empty() {
            lines.push(format!(
                "\nCatatan Tambahan Gaya & Terjemahan:\n{}",
                self.notes.trim()
            ));
        }

        format!("{}\n", lines.join("\n"))
    }

    /// Number of terms in the glossary.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Returns `true` if the glossary has no terms.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }
}

fn json_scalar_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn first_non_empty_str(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_fixture_glossary() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/glossary.json");
        let glossary = Glossary::load(&path).expect("load fixture glossary");

        assert_eq!(glossary.len(), 5);
        assert_eq!(
            glossary.terms.get("Mr. Thomas Finch").map(String::as_str),
            Some("Tuan Thomas Finch")
        );
        assert_eq!(
            glossary.terms.get("Forgotten Kingdom").map(String::as_str),
            Some("Kerajaan yang Terlupakan")
        );
        assert!(glossary.notes.contains("sastra klasik Victoria"));
    }

    #[test]
    fn test_load_all_three_json_formats() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Nested {"terms": ..., "notes": ...}
        let nested_path = tmp.path().join("nested.json");
        std::fs::write(
            &nested_path,
            r#"{"terms": {"Kael": "Kael", "Mana": "Mana"}, "notes": "Keep names"}"#,
        )
        .unwrap();
        let g1 = Glossary::load(&nested_path).unwrap();
        assert_eq!(g1.len(), 2);
        assert_eq!(g1.notes, "Keep names");
        assert_eq!(g1.terms.get("Kael").map(String::as_str), Some("Kael"));

        // 2. Flat object {"Kael": "Kael", "notes": "..."}
        let flat_path = tmp.path().join("flat.json");
        std::fs::write(
            &flat_path,
            r#"{"Kael": "Kael", "Sword": "Pedang", "notes": "Flat notes"}"#,
        )
        .unwrap();
        let g2 = Glossary::load(&flat_path).unwrap();
        assert_eq!(g2.len(), 2);
        assert_eq!(g2.notes, "Flat notes");
        assert_eq!(g2.terms.get("Sword").map(String::as_str), Some("Pedang"));

        // 3. Array of objects with source/target, from/to, en/id
        let arr_path = tmp.path().join("array.json");
        std::fs::write(
            &arr_path,
            r#"[
                {"source": "Kael", "target": "Kael"},
                {"from": "Guild", "to": "Serikat"},
                {"en": "King", "id": "Raja"}
            ]"#,
        )
        .unwrap();
        let g3 = Glossary::load(&arr_path).unwrap();
        assert_eq!(g3.len(), 3);
        assert_eq!(g3.terms.get("Guild").map(String::as_str), Some("Serikat"));
        assert_eq!(g3.terms.get("King").map(String::as_str), Some("Raja"));
    }

    #[test]
    fn test_deterministic_hash() {
        let mut t1 = BTreeMap::new();
        t1.insert("Alpha".to_string(), "Alfa".to_string());
        t1.insert("Beta".to_string(), "Beta".to_string());
        let g1 = Glossary::new(t1, "note");

        let mut t2 = BTreeMap::new();
        t2.insert("Beta".to_string(), "Beta".to_string());
        t2.insert("Alpha".to_string(), "Alfa".to_string());
        let g2 = Glossary::new(t2, "note");

        assert_eq!(g1.hash().len(), 16);
        assert_eq!(g1.hash(), g2.hash());

        let mut t3 = g2.terms.clone();
        t3.insert("Alpha".to_string(), "Pertama".to_string());
        let g3 = Glossary::new(t3, "note");
        assert_ne!(g1.hash(), g3.hash());
    }

    #[test]
    fn test_format_for_prompt_empty_and_non_empty() {
        let empty = Glossary::default();
        assert_eq!(empty.format_for_prompt(), "");

        let mut terms = BTreeMap::new();
        terms.insert("Clara".to_string(), "Clara".to_string());
        terms.insert("wooden chest".to_string(), "peti kayu".to_string());
        let filled = Glossary::new(terms, "Gaya klasik");

        let prompt = filled.format_for_prompt();
        assert!(prompt.contains("[PANDUAN GLOSARIUM & KONSISTENSI ISTILAH]"));
        assert!(prompt.contains("- Clara => Clara"));
        assert!(prompt.contains("- wooden chest => peti kayu"));
        assert!(prompt.contains("Gaya klasik"));
    }
}
