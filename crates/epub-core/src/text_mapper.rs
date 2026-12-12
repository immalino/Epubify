use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;
use scraper::Html;

use crate::error::{EpubError, Result};

pub const XHTML_NS: &str = "http://www.w3.org/1999/xhtml";

/// Block-level tags that represent reader-visible translatable text.
pub const BLOCK_TAGS: &[&str] = &[
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "blockquote",
    "li",
    "figcaption",
    "dd",
    "dt",
    "th",
    "td",
    "caption",
    "title",
];

/// Tags whose subtrees should never be translated.
pub const SKIP_TAGS: &[&str] = &["head", "script", "style", "svg", "math", "pre", "code"];

/// A translatable chunk of text/HTML extracted from an XHTML element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslatableSegment {
    pub id: String,
    pub inner_html: String,
    pub plain_text: String,
    pub char_count: usize,
    pub(crate) inner_range: (usize, usize),
}

/// Parsed & sanitized XHTML source ready for segment extraction and reconstruction.
#[derive(Debug, Clone)]
pub struct ParsedXhtml {
    pub sanitized_xml: String,
}

/// Parses and reconstructs XHTML documents with preserved structure.
#[derive(Debug, Clone)]
pub struct XHTMLTextMapper {
    pub translate_titles: bool,
}

impl Default for XHTMLTextMapper {
    fn default() -> Self {
        Self {
            translate_titles: true,
        }
    }
}

impl XHTMLTextMapper {
    pub fn new(translate_titles: bool) -> Self {
        Self { translate_titles }
    }

    /// Parse XHTML bytes and extract all reader-visible translatable segments.
    pub fn extract_segments(
        &self,
        xhtml_bytes: &[u8],
    ) -> Result<(ParsedXhtml, Vec<TranslatableSegment>)> {
        let raw_text = String::from_utf8_lossy(xhtml_bytes);
        let mut sanitized = auto_close_void_tags(&raw_text);

        let xml_opts = roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        };
        // Parse as XML; if malformed HTML5, recover via html5ever (`scraper`)
        if roxmltree::Document::parse_with_options(&sanitized, xml_opts).is_err() {
            let html_doc = Html::parse_document(&sanitized);
            let recovered = html_doc.html();
            sanitized = auto_close_void_tags(&recovered);
        }

        let doc = roxmltree::Document::parse_with_options(&sanitized, xml_opts)
            .map_err(|e| EpubError::Xml(format!("XHTML parse error: {e}")))?;

        let mut segments = Vec::new();
        let mut seg_index = 1usize;

        for node in doc.descendants() {
            if !node.is_element() {
                continue;
            }
            let tag = node.tag_name().name().to_ascii_lowercase();

            if is_skip_tag(&tag) {
                continue;
            }

            // Check ancestors against SKIP_TAGS (handling body-inside-head artifact if any)
            let ancestors: Vec<String> = node
                .ancestors()
                .skip(1)
                .filter(|a| a.is_element())
                .map(|a| a.tag_name().name().to_ascii_lowercase())
                .collect();

            let check_ancestors = if let Some(body_pos) = ancestors.iter().position(|a| a == "body")
            {
                &ancestors[..body_pos]
            } else {
                &ancestors[..]
            };

            if check_ancestors.iter().any(|a| is_skip_tag(a)) {
                continue;
            }

            if tag == "title" && !self.translate_titles {
                continue;
            }

            let is_block = is_block_tag(&tag);
            let has_child_blocks = node
                .children()
                .any(|c| c.is_element() && is_block_tag(&c.tag_name().name().to_ascii_lowercase()));
            let is_leaf_div = tag == "div" && !has_child_blocks;

            if is_block || is_leaf_div {
                if has_child_blocks && tag != "title" {
                    continue;
                }

                let plain = collect_plain_text(node).trim().to_string();
                if plain.is_empty() {
                    continue;
                }

                let Some((inner_start, inner_end)) = extract_inner_range(&sanitized, node.range())
                else {
                    continue;
                };

                let raw_inner = &sanitized[inner_start..inner_end];
                let clean_inner = clean_inner_for_prompt(raw_inner).trim().to_string();
                if clean_inner.is_empty() {
                    continue;
                }

                let id = format!("s{seg_index:04}");
                seg_index += 1;
                segments.push(TranslatableSegment {
                    id,
                    inner_html: clean_inner,
                    char_count: plain.chars().count(),
                    plain_text: plain,
                    inner_range: (inner_start, inner_end),
                });
            }
        }

        Ok((
            ParsedXhtml {
                sanitized_xml: sanitized,
            },
            segments,
        ))
    }

    /// Replace segment contents with validated/recovered translated fragments
    /// and serialize back to UTF-8 XHTML bytes.
    pub fn apply_translations(
        &self,
        doc: &ParsedXhtml,
        segments: &[TranslatableSegment],
        translations: &HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        let src = &doc.sanitized_xml;
        let mut out = String::with_capacity(src.len());
        let mut cursor = 0usize;

        for seg in segments {
            let (start, end) = seg.inner_range;
            if start < cursor || end > src.len() {
                continue;
            }

            out.push_str(&src[cursor..start]);

            if let Some(trans_raw) = translations.get(&seg.id).map(String::as_str) {
                let trimmed = trans_raw.trim();
                if trimmed.is_empty() {
                    out.push_str(&src[start..end]);
                } else {
                    let safe_fragment = recover_or_validate_fragment(trimmed);
                    out.push_str(&safe_fragment);
                }
            } else {
                out.push_str(&src[start..end]);
            }

            cursor = end;
        }

        out.push_str(&src[cursor..]);
        Ok(out.into_bytes())
    }
}

/// Strip redundant `xmlns` declarations from an inner snippet to save prompt tokens.
pub fn clean_inner_for_prompt(inner_xml: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"\s+xmlns(?::[a-zA-Z0-9_-]+)?="[^"]*""#).expect("valid xmlns regex")
    });
    re.replace_all(inner_xml, "").into_owned()
}

/// Replace unescaped `&` with `&amp;` without breaking existing XML entities.
pub fn sanitize_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = input[i + 1..].find(';') {
                let entity = &input[i + 1..i + 1 + semi_rel];
                if is_valid_xml_entity(entity) {
                    out.push('&');
                    i += 1;
                    continue;
                }
            }
            out.push_str("&amp;");
            i += 1;
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

/// Auto-close unclosed HTML5 void tags (`meta`, `link`, `img`, `br`, `hr`, etc.).
pub fn auto_close_void_tags(input: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)<(meta|link|img|br|hr|input|source|area|base|col|embed|param|track|wbr)(\s[^>]*)?>")
            .expect("valid void tags regex")
    });

    re.replace_all(input, |caps: &regex::Captures<'_>| {
        let full = caps.get(0).unwrap().as_str();
        if full.ends_with("/>") {
            full.to_string()
        } else {
            format!("{} />", &full[..full.len() - 1])
        }
    })
    .into_owned()
}

fn is_valid_xml_entity(entity: &str) -> bool {
    if entity.is_empty() || entity.len() > 32 {
        return false;
    }
    if let Some(hex) = entity
        .strip_prefix("#x")
        .or_else(|| entity.strip_prefix("#X"))
    {
        return !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    if let Some(dec) = entity.strip_prefix('#') {
        return !dec.is_empty() && dec.bytes().all(|b| b.is_ascii_digit());
    }
    entity.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_block_tag(tag: &str) -> bool {
    BLOCK_TAGS.contains(&tag)
}

fn is_skip_tag(tag: &str) -> bool {
    SKIP_TAGS.contains(&tag)
}

fn collect_plain_text(node: roxmltree::Node<'_, '_>) -> String {
    let mut text = String::new();
    for desc in node.descendants() {
        if desc.is_text() {
            if let Some(t) = desc.text() {
                text.push_str(t);
            }
        }
    }
    text
}

fn extract_inner_range(xml: &str, outer_range: std::ops::Range<usize>) -> Option<(usize, usize)> {
    let slice = &xml[outer_range.clone()];
    let bytes = slice.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut open_end = None;

    for (idx, &b) in bytes.iter().enumerate() {
        match in_quote {
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b'>' => {
                open_end = Some(idx);
                break;
            }
            None => {}
        }
    }

    let open_end = open_end?;
    if open_end > 0 && bytes[open_end - 1] == b'/' {
        return None;
    }

    let last_lt = slice.rfind('<')?;
    let inner_start = outer_range.start + open_end + 1;
    let inner_end = outer_range.start + last_lt;
    if inner_start <= inner_end {
        Some((inner_start, inner_end))
    } else {
        None
    }
}

fn recover_or_validate_fragment(raw: &str) -> String {
    let sanitized = sanitize_xml_entities(raw);
    if is_valid_xml_fragment(&sanitized) {
        return sanitized;
    }

    tracing::debug!(
        "Strict XML parse failed for fragment ('{}'). Trying HTML recovery.",
        sanitized.chars().take(40).collect::<String>()
    );

    let html_frag = Html::parse_fragment(&sanitized);
    let recovered_raw = html_frag.root_element().inner_html();
    let recovered_closed = auto_close_void_tags(&recovered_raw);
    let recovered_sanitized = sanitize_xml_entities(&recovered_closed);

    if is_valid_xml_fragment(&recovered_sanitized) {
        return recovered_sanitized;
    }

    tracing::warn!("HTML recovery failed; falling back to escaped plain text.");
    escape_xml_text(raw)
}

fn is_valid_xml_fragment(fragment: &str) -> bool {
    let wrapped = format!(r#"<div xmlns="{XHTML_NS}">{fragment}</div>"#);
    roxmltree::Document::parse(&wrapped).is_ok()
}

fn escape_xml_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_preserves_inline_tags() {
        let xhtml = br#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Chapter 1</title></head>
  <body>
    <p class="lead">Hello <em>world</em> <a href="x.html">link</a>.</p>
  </body>
</html>"#;

        let mapper = XHTMLTextMapper::new(true);
        let (doc, segments) = mapper.extract_segments(xhtml).expect("extract");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].id, "s0001");
        assert_eq!(
            segments[0].inner_html,
            r#"Hello <em>world</em> <a href="x.html">link</a>."#
        );
        assert_eq!(segments[0].plain_text, "Hello world link.");

        let mut translations = HashMap::new();
        translations.insert(
            "s0001".to_string(),
            r#"Halo <em>dunia</em> <a href="x.html">tautan</a>."#.to_string(),
        );

        let out = mapper
            .apply_translations(&doc, &segments, &translations)
            .expect("apply");
        let out_str = String::from_utf8(out).unwrap();

        assert!(out_str
            .contains(r#"<p class="lead">Halo <em>dunia</em> <a href="x.html">tautan</a>.</p>"#));
        assert!(out_str.contains("<title>Chapter 1</title>"));
        assert!(roxmltree::Document::parse(&out_str).is_ok());
    }

    #[test]
    fn test_skip_head_script_style_code() {
        let xhtml = br#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head>
    <meta charset="utf-8">
    <style>body { color: red; }</style>
    <script>console.log("ignore");</script>
  </head>
  <body>
    <pre><code>let x = 1;</code></pre>
    <svg><text>SVG text</text></svg>
    <p>Visible paragraph.</p>
  </body>
</html>"#;

        let mapper = XHTMLTextMapper::new(false);
        let (_, segments) = mapper.extract_segments(xhtml).expect("extract");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].plain_text, "Visible paragraph.");
    }

    #[test]
    fn test_nested_block_extraction() {
        let xhtml = br#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <body>
    <blockquote><p>Text inside quote.</p></blockquote>
  </body>
</html>"#;

        let mapper = XHTMLTextMapper::default();
        let (_, segments) = mapper.extract_segments(xhtml).expect("extract");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].plain_text, "Text inside quote.");
        assert_eq!(segments[0].inner_html, "Text inside quote.");
    }

    #[test]
    fn test_apply_translations_broken_html_recovery() {
        let xhtml = br#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <body>
    <p id="p1">First</p>
    <p id="p2">Second</p>
  </body>
</html>"#;

        let mapper = XHTMLTextMapper::default();
        let (doc, segments) = mapper.extract_segments(xhtml).expect("extract");
        assert_eq!(segments.len(), 2);

        let mut translations = HashMap::new();
        translations.insert("s0001".to_string(), "Halo <em>dunia".to_string());
        translations.insert("s0002".to_string(), "Tom & Jerry".to_string());

        let out = mapper
            .apply_translations(&doc, &segments, &translations)
            .expect("apply");
        let out_str = String::from_utf8(out).unwrap();

        assert!(
            roxmltree::Document::parse(&out_str).is_ok(),
            "output XHTML must be well-formed XML: {out_str}"
        );
        assert!(out_str.contains("<em>dunia</em>"));
        assert!(out_str.contains("Tom &amp; Jerry"));
    }
}
