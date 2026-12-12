use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;
use scraper::Html;

use crate::config::{BilingualOrder, OutputMode};
use crate::error::{EpubError, Result};
use crate::translator::{parse_structured_payload, LearningNote, StructuredUnit};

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
    pub tag_name: String,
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
                    tag_name: tag,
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
    /// and serialize back to UTF-8 XHTML bytes (Full Translation mode).
    pub fn apply_translations(
        &self,
        doc: &ParsedXhtml,
        segments: &[TranslatableSegment],
        translations: &HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        self.apply_translations_with_mode(
            doc,
            segments,
            translations,
            OutputMode::FullTranslation,
            BilingualOrder::OriginalFirst,
        )
    }

    /// Replace segment contents according to [`OutputMode`] and [`BilingualOrder`].
    pub fn apply_translations_with_mode(
        &self,
        doc: &ParsedXhtml,
        segments: &[TranslatableSegment],
        translations: &HashMap<String, String>,
        output_mode: OutputMode,
        bilingual_order: BilingualOrder,
    ) -> Result<Vec<u8>> {
        let src = &doc.sanitized_xml;
        let mut out = String::with_capacity(src.len() + 1024);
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
                    let rendered = render_segment_fragment(
                        &src[start..end],
                        trimmed,
                        &seg.tag_name,
                        output_mode,
                        bilingual_order,
                    );
                    out.push_str(&rendered);
                }
            } else {
                out.push_str(&src[start..end]);
            }

            cursor = end;
        }

        out.push_str(&src[cursor..]);

        if output_mode != OutputMode::FullTranslation {
            out = inject_epubify_styles(out);
        }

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

fn render_bilingual_pair(orig: &str, trans: &str, order: BilingualOrder) -> String {
    let (first, second) = match order {
        BilingualOrder::OriginalFirst => (orig, trans),
        BilingualOrder::TranslationFirst => (trans, orig),
    };
    format!(
        r#"<span class="epubify-primary">{first}</span><br /><span class="epubify-secondary">{second}</span>"#
    )
}

fn render_learning_notes(notes: &[LearningNote], legacy_note: Option<&str>) -> String {
    let mut items_html = String::new();
    for note in notes {
        let expr = recover_or_validate_fragment(note.expression.trim());
        let expl = recover_or_validate_fragment(note.explanation.trim());
        if expr.is_empty() || expl.is_empty() {
            continue;
        }
        items_html.push_str(&format!(
            r#"<span class="epubify-note-item"><span class="epubify-badge">{cat}</span> <strong>{expr}</strong> &#8212; {expl}"#,
            cat = escape_xml_text(note.category.label()),
        ));
        if let Some(ex) = note.example.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let safe_ex = recover_or_validate_fragment(ex);
            items_html.push_str(&format!(r#"<span class="epubify-example"><em>{safe_ex}</em>"#));
            if let Some(ex_tr) = note
                .example_translation
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let safe_ex_tr = recover_or_validate_fragment(ex_tr);
                items_html.push_str(&format!(" ({safe_ex_tr})"));
            }
            items_html.push_str("</span>");
        }
        items_html.push_str("</span>");
    }

    if items_html.is_empty() {
        if let Some(raw) = legacy_note.map(str::trim).filter(|s| !s.is_empty()) {
            let safe_note = recover_or_validate_fragment(raw);
            items_html.push_str(&format!(
                r#"<span class="epubify-note-item"><strong>Catatan:</strong> {safe_note}</span>"#
            ));
        }
    }

    if items_html.is_empty() {
        String::new()
    } else {
        format!(r#"<span class="epubify-note">{items_html}</span>"#)
    }
}

fn render_structured_items(
    items: &[StructuredUnit],
    tag_name: &str,
    output_mode: OutputMode,
    bilingual_order: BilingualOrder,
) -> String {
    let is_title = tag_name == "title";
    let is_heading = matches!(tag_name, "h1" | "h2" | "h3" | "h4" | "h5" | "h6");

    if is_title {
        return items
            .iter()
            .map(|u| recover_or_validate_fragment(u.trans.trim()))
            .collect::<Vec<_>>()
            .join(" ");
    }

    let mut parts = Vec::with_capacity(items.len());
    for unit in items {
        let orig = recover_or_validate_fragment(unit.orig.trim());
        let trans = recover_or_validate_fragment(unit.trans.trim());
        if output_mode == OutputMode::LanguageLearning && !is_heading {
            let mut block = format!(
                r#"<span class="epubify-primary">{orig}</span><br /><span class="epubify-secondary">{trans}</span>"#
            );
            block.push_str(&render_learning_notes(&unit.notes, unit.note.as_deref()));
            parts.push(block);
        } else {
            parts.push(render_bilingual_pair(&orig, &trans, bilingual_order));
        }
    }
    parts.join("<br />")
}

fn render_segment_fragment(
    orig_raw: &str,
    trans_raw: &str,
    tag_name: &str,
    output_mode: OutputMode,
    bilingual_order: BilingualOrder,
) -> String {
    if let Some(payload) = parse_structured_payload(trans_raw) {
        if !payload.items.is_empty() {
            return render_structured_items(&payload.items, tag_name, output_mode, bilingual_order);
        }
    }

    let safe_trans = recover_or_validate_fragment(trans_raw);
    if output_mode == OutputMode::FullTranslation || tag_name == "title" {
        return safe_trans;
    }

    let safe_orig = recover_or_validate_fragment(orig_raw.trim());
    render_bilingual_pair(&safe_orig, &safe_trans, bilingual_order)
}

fn inject_epubify_styles(xhtml: String) -> String {
    if xhtml.contains("epubify-secondary") && xhtml.contains(".epubify-secondary") {
        return xhtml;
    }
    let style_block = concat!(
        "<style type=\"text/css\">",
        ".epubify-secondary{display:inline-block;opacity:0.78;font-size:0.94em;margin-top:0.2em;}",
        ".epubify-note{display:block;margin:0.45em 0 0.85em 0;padding:0.5em 0.75em;",
        "border-left:3px solid #0C66E4;background:rgba(12,102,228,0.08);font-size:0.88em;}",
        ".epubify-note-item{display:block;margin:0.25em 0;}",
        ".epubify-badge{display:inline-block;padding:0.05em 0.4em;border-radius:3px;",
        "background:#0C66E4;color:#fff;font-size:0.78em;font-weight:bold;margin-right:0.35em;}",
        ".epubify-example{display:block;margin-top:0.15em;opacity:0.85;}",
        "</style>"
    );
    if let Some(pos) = xhtml.to_ascii_lowercase().find("</head>") {
        let mut out = String::with_capacity(xhtml.len() + style_block.len());
        out.push_str(&xhtml[..pos]);
        out.push_str(style_block);
        out.push_str(&xhtml[pos..]);
        out
    } else {
        xhtml
    }
}

/// Deterministic validation report comparing inline HTML markup between source and translation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MarkupValidationResult {
    pub is_valid: bool,
    pub missing_tags: Vec<String>,
    pub altered_links: Vec<String>,
}

/// Validate that inline tags, nesting, and `<a href="...">` attributes are preserved in `trans_html`.
pub fn validate_inline_markup(orig_html: &str, trans_html: &str) -> MarkupValidationResult {
    let orig_wrapped = format!(r#"<div xmlns="{XHTML_NS}">{}</div>"#, sanitize_xml_entities(orig_html));
    let trans_wrapped = format!(
        r#"<div xmlns="{XHTML_NS}">{}</div>"#,
        recover_or_validate_fragment(trans_html)
    );

    let Ok(orig_doc) = roxmltree::Document::parse(&orig_wrapped) else {
        return MarkupValidationResult {
            is_valid: true,
            ..Default::default()
        };
    };
    let Ok(trans_doc) = roxmltree::Document::parse(&trans_wrapped) else {
        return MarkupValidationResult {
            is_valid: false,
            missing_tags: vec!["invalid_xml".to_string()],
            altered_links: Vec::new(),
        };
    };

    let collect_tags = |doc: &roxmltree::Document<'_>| -> (HashMap<String, usize>, Vec<String>) {
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut hrefs = Vec::new();
        for node in doc.descendants().skip(2) {
            if node.is_element() {
                let tag = node.tag_name().name().to_ascii_lowercase();
                *counts.entry(tag.clone()).or_insert(0) += 1;
                if tag == "a" {
                    if let Some(href) = node.attribute("href") {
                        hrefs.push(href.to_string());
                    }
                }
            }
        }
        (counts, hrefs)
    };

    let (orig_counts, orig_hrefs) = collect_tags(&orig_doc);
    let (trans_counts, trans_hrefs) = collect_tags(&trans_doc);

    let mut missing_tags = Vec::new();
    for (tag, &orig_n) in &orig_counts {
        let trans_n = trans_counts.get(tag).copied().unwrap_or(0);
        if trans_n < orig_n {
            missing_tags.push(format!("<{tag}> (expected {orig_n}, got {trans_n})"));
        }
    }

    let mut altered_links = Vec::new();
    for href in &orig_hrefs {
        if !trans_hrefs.contains(href) {
            altered_links.push(href.clone());
        }
    }

    let is_valid = missing_tags.is_empty() && altered_links.is_empty();
    MarkupValidationResult {
        is_valid,
        missing_tags,
        altered_links,
    }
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

    #[test]
    fn test_apply_translations_bilingual_and_learning_modes() {
        use crate::translator::{encode_structured_payload, StructuredSegmentPayload};

        let xhtml = br#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Book</title></head>
  <body>
    <h1>Chapter One</h1>
    <p>Hello world. Goodbye moon.</p>
  </body>
</html>"#;

        let mapper = XHTMLTextMapper::default();
        let (doc, segments) = mapper.extract_segments(xhtml).expect("extract");
        assert_eq!(segments.len(), 2);

        // Mode 2: Bilingual PerParagraph (TranslationFirst)
        let mut t_para = HashMap::new();
        t_para.insert("s0001".to_string(), "Bab Satu".to_string());
        t_para.insert(
            "s0002".to_string(),
            "Halo dunia. Selamat tinggal bulan.".to_string(),
        );
        let out_bi = mapper
            .apply_translations_with_mode(
                &doc,
                &segments,
                &t_para,
                OutputMode::Bilingual,
                BilingualOrder::TranslationFirst,
            )
            .expect("bilingual");
        let out_bi_str = String::from_utf8(out_bi).unwrap();
        assert!(roxmltree::Document::parse(&out_bi_str).is_ok());
        assert!(out_bi_str.contains("Bab Satu"));
        assert!(out_bi_str.contains(".epubify-secondary"));
        let trans_pos = out_bi_str.find("Halo dunia.").unwrap();
        let orig_pos = out_bi_str.find("Hello world.").unwrap();
        assert!(trans_pos < orig_pos);

        // Mode 3: LanguageLearning with selective structured notes & empty notes
        let payload = encode_structured_payload(&StructuredSegmentPayload {
            items: vec![
                StructuredUnit {
                    orig: "Hello world.".to_string(),
                    trans: "Halo dunia.".to_string(),
                    notes: vec![LearningNote {
                        category: crate::translator::NoteCategory::Expression,
                        expression: "Hello world".to_string(),
                        explanation: "Sapaan umum dalam bahasa Inggris.".to_string(),
                        example: Some("Hello world, I am back.".to_string()),
                        example_translation: Some("Halo dunia, aku kembali.".to_string()),
                    }],
                    note: None,
                },
                StructuredUnit {
                    orig: "She sat down.".to_string(),
                    trans: "Dia duduk.".to_string(),
                    notes: Vec::new(),
                    note: None,
                },
            ],
        });
        let mut t_learn = HashMap::new();
        t_learn.insert("s0001".to_string(), "Bab Satu".to_string());
        t_learn.insert("s0002".to_string(), payload);

        let out_learn = mapper
            .apply_translations_with_mode(
                &doc,
                &segments,
                &t_learn,
                OutputMode::LanguageLearning,
                BilingualOrder::OriginalFirst,
            )
            .expect("learning");
        let out_learn_str = String::from_utf8(out_learn).unwrap();
        assert!(roxmltree::Document::parse(&out_learn_str).is_ok());
        assert!(out_learn_str.contains("epubify-note"));
        assert!(out_learn_str.contains("epubify-badge"));
        assert!(out_learn_str.contains("Sapaan umum dalam bahasa Inggris."));
    }

    #[test]
    fn test_validate_inline_markup_detects_missing_tags_and_altered_links() {
        let orig = r#"See <a href="ch2.html"><em>Chapter 2</em></a> and <strong>notes</strong>."#;
        let ok_trans =
            r#"Lihat <a href="ch2.html"><em>Bab 2</em></a> dan <strong>catatan</strong>."#;
        let res_ok = validate_inline_markup(orig, ok_trans);
        assert!(res_ok.is_valid);

        let missing_em = r#"Lihat <a href="ch2.html">Bab 2</a> dan <strong>catatan</strong>."#;
        let res_missing = validate_inline_markup(orig, missing_em);
        assert!(!res_missing.is_valid);
        assert!(!res_missing.missing_tags.is_empty());

        let altered_href =
            r#"Lihat <a href="wrong.html"><em>Bab 2</em></a> dan <strong>catatan</strong>."#;
        let res_href = validate_inline_markup(orig, altered_href);
        assert!(!res_href.is_valid);
        assert_eq!(res_href.altered_links, vec!["ch2.html".to_string()]);
    }
}
