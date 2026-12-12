use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event};
use quick_xml::{Reader as XmlReader, Writer as XmlWriter};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::error::{EpubError, Result};

pub const CONTAINER_NS: &str = "urn:oasis:names:tc:opendocument:xmlns:container";
pub const OPF_NS: &str = "http://www.idpf.org/2007/opf";
pub const DC_NS: &str = "http://purl.org/dc/elements/1.1/";
pub const NCX_NS: &str = "http://www.daisy.org/z3986/2005/ncx/";

/// An item listed in the EPUB OPF manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestItem {
    pub id: String,
    pub href: String,
    pub media_type: String,
    pub full_zip_path: String,
    pub properties: Option<String>,
}

/// An entry in the reading order spine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpineItem {
    /// 1-based reading order index.
    pub index: usize,
    pub idref: String,
    pub manifest_item: ManifestItem,
    pub linear: bool,
}

/// Representation of an EPUB book structure and contents.
#[derive(Debug, Clone)]
pub struct EPUBBook {
    pub file_path: PathBuf,
    pub opf_zip_path: String,
    pub opf_bytes: Vec<u8>,
    pub title: String,
    pub language: String,
    pub identifier: String,
    pub description: Option<String>,
    pub manifest: HashMap<String, ManifestItem>,
    pub spine: Vec<SpineItem>,
    pub toc_item: Option<ManifestItem>,
    pub nav_item: Option<ManifestItem>,
}

/// Reads and parses EPUB files.
#[derive(Debug, Clone)]
pub struct EPUBParser {
    pub epub_path: PathBuf,
}

impl EPUBParser {
    /// Create a new [`EPUBParser`] for the given `.epub` path.
    pub fn new(epub_path: impl AsRef<Path>) -> Result<Self> {
        let path = epub_path.as_ref().to_path_buf();
        if !path.is_file() {
            return Err(EpubError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("EPUB file not found: {}", path.display()),
            )));
        }
        Ok(Self { epub_path: path })
    }

    /// Parse EPUB `container.xml` and OPF package document.
    pub fn parse(&self) -> Result<EPUBBook> {
        let file = std::fs::File::open(&self.epub_path)?;
        let mut zf = ZipArchive::new(BufReader::new(file))?;

        // 1. Read META-INF/container.xml
        let container_bytes = read_zip_entry(&mut zf, "META-INF/container.xml").map_err(|_| {
            EpubError::InvalidEpub("Invalid EPUB: 'META-INF/container.xml' not found.".to_string())
        })?;
        let container_str = String::from_utf8_lossy(&container_bytes);
        let c_doc = roxmltree::Document::parse(&container_str)
            .map_err(|e| EpubError::Xml(format!("container.xml parse error: {e}")))?;

        let rootfile_node = c_doc
            .descendants()
            .find(|n| {
                n.is_element()
                    && n.tag_name().name() == "rootfile"
                    && n.attribute("media-type") == Some("application/oebps-package+xml")
            })
            .or_else(|| {
                c_doc
                    .descendants()
                    .find(|n| n.is_element() && n.tag_name().name() == "rootfile")
            })
            .ok_or_else(|| {
                EpubError::InvalidEpub("OPF rootfile not found in container.xml.".to_string())
            })?;

        let opf_path = rootfile_node
            .attribute("full-path")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                EpubError::InvalidEpub("OPF rootfile missing 'full-path' attribute.".to_string())
            })?
            .to_string();

        // 2. Read OPF
        let opf_bytes = read_zip_entry(&mut zf, &opf_path).map_err(|_| {
            EpubError::InvalidEpub(format!(
                "OPF package '{opf_path}' not found in EPUB archive."
            ))
        })?;
        let opf_str = String::from_utf8_lossy(&opf_bytes);
        let opf_doc = roxmltree::Document::parse(&opf_str)
            .map_err(|e| EpubError::Xml(format!("OPF parse error: {e}")))?;

        let opf_dir = posix_dirname(&opf_path);

        // Metadata
        let title = find_dc_text(&opf_doc, "title").unwrap_or_else(|| "Untitled".to_string());
        let language = find_dc_text(&opf_doc, "language").unwrap_or_else(|| "en".to_string());
        let identifier =
            find_dc_text(&opf_doc, "identifier").unwrap_or_else(|| "unknown-id".to_string());
        let description = find_dc_text(&opf_doc, "description");

        // Manifest
        let mut manifest = HashMap::new();
        let mut toc_item: Option<ManifestItem> = None;
        let mut nav_item: Option<ManifestItem> = None;

        if let Some(manifest_node) = opf_doc
            .descendants()
            .find(|n| n.is_element() && n.tag_name().name() == "manifest")
        {
            for item_node in manifest_node
                .children()
                .filter(|n| n.is_element() && n.tag_name().name() == "item")
            {
                let item_id = item_node.attribute("id").unwrap_or("").to_string();
                let href = item_node.attribute("href").unwrap_or("").to_string();
                let media_type = item_node.attribute("media-type").unwrap_or("").to_string();
                let properties = item_node.attribute("properties").map(str::to_string);
                let full_zip_path = posix_join_norm(opf_dir, &href);

                let m_item = ManifestItem {
                    id: item_id.clone(),
                    href,
                    media_type: media_type.clone(),
                    full_zip_path,
                    properties: properties.clone(),
                };

                if properties
                    .as_deref()
                    .is_some_and(|p| p.split_whitespace().any(|tok| tok == "nav"))
                {
                    nav_item = Some(m_item.clone());
                }
                if media_type == "application/x-dtbncx+xml" {
                    toc_item = Some(m_item.clone());
                }

                manifest.insert(item_id, m_item);
            }
        }

        // Spine
        let mut spine = Vec::new();
        if let Some(spine_node) = opf_doc
            .descendants()
            .find(|n| n.is_element() && n.tag_name().name() == "spine")
        {
            if toc_item.is_none() {
                if let Some(toc_id) = spine_node.attribute("toc") {
                    if let Some(found) = manifest.get(toc_id) {
                        toc_item = Some(found.clone());
                    }
                }
            }

            for (idx, ref_node) in (1usize..).zip(
                spine_node
                    .children()
                    .filter(|n| n.is_element() && n.tag_name().name() == "itemref"),
            ) {
                let idref = ref_node.attribute("idref").unwrap_or("").to_string();
                let linear = ref_node
                    .attribute("linear")
                    .is_none_or(|v| !v.eq_ignore_ascii_case("no"));
                if let Some(manifest_item) = manifest.get(&idref) {
                    spine.push(SpineItem {
                        index: idx,
                        idref,
                        manifest_item: manifest_item.clone(),
                        linear,
                    });
                }
            }
        }

        Ok(EPUBBook {
            file_path: self.epub_path.clone(),
            opf_zip_path: opf_path,
            opf_bytes,
            title,
            language,
            identifier,
            description,
            manifest,
            spine,
            toc_item,
            nav_item,
        })
    }

    /// Read arbitrary file bytes from the EPUB archive.
    pub fn read_zip_file(&self, full_zip_path: &str) -> Result<Vec<u8>> {
        let file = std::fs::File::open(&self.epub_path)?;
        let mut zf = ZipArchive::new(BufReader::new(file))?;
        read_zip_entry(&mut zf, full_zip_path)
    }
}

/// Filter spine items based on user criteria (index, range, idref, href, or filename).
pub fn parse_chapter_filter(filter: Option<&str>, spine: &[SpineItem]) -> Vec<SpineItem> {
    let Some(raw) = filter else {
        return spine.to_vec();
    };
    let clean = raw.trim();
    if clean.is_empty() {
        return spine.to_vec();
    }

    // Range: e.g. "1-3"
    if let Some((left, right)) = clean.split_once('-') {
        if !left.is_empty()
            && !right.is_empty()
            && left.chars().all(|c| c.is_ascii_digit())
            && right.chars().all(|c| c.is_ascii_digit())
        {
            if let (Ok(start), Ok(end)) = (left.parse::<usize>(), right.parse::<usize>()) {
                return spine
                    .iter()
                    .filter(|item| item.index >= start && item.index <= end)
                    .cloned()
                    .collect();
            }
        }
    }

    let sub_items: Vec<&str> = clean
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if !sub_items.is_empty()
        && sub_items
            .iter()
            .all(|s| s.chars().all(|c| c.is_ascii_digit()))
    {
        let target_indices: HashSet<usize> = sub_items
            .iter()
            .filter_map(|s| s.parse::<usize>().ok())
            .collect();
        return spine
            .iter()
            .filter(|item| target_indices.contains(&item.index))
            .cloned()
            .collect();
    }

    // Match by idref, href, or filename
    let mut selected = Vec::new();
    let mut seen_indices = HashSet::new();

    for s in sub_items {
        let s_lower = s.to_ascii_lowercase();
        let mut matched = false;
        for item in spine {
            let href_name = posix_basename(&item.manifest_item.href).to_ascii_lowercase();
            if item.idref.to_ascii_lowercase() == s_lower
                || item.manifest_item.href.to_ascii_lowercase() == s_lower
                || href_name == s_lower
            {
                if seen_indices.insert(item.index) {
                    selected.push(item.clone());
                }
                matched = true;
            }
        }
        if !matched && s.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(idx) = s.parse::<usize>() {
                for item in spine {
                    if item.index == idx && seen_indices.insert(item.index) {
                        selected.push(item.clone());
                    }
                }
            }
        }
    }

    if selected.is_empty() {
        spine.to_vec()
    } else {
        selected
    }
}

/// Assembles and writes a valid, standards-compliant EPUB file.
pub struct EPUBBuilder;

impl EPUBBuilder {
    /// Build the translated EPUB archive with uncompressed `mimetype` at index 0
    /// and updated OPF metadata.
    pub fn build(
        source_epub: &Path,
        output_epub: &Path,
        book: &EPUBBook,
        modified_files: &HashMap<String, Vec<u8>>,
        target_lang: &str,
        new_title: Option<&str>,
        new_description: Option<&str>,
    ) -> Result<()> {
        if let Some(parent) = output_epub.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let updated_opf_bytes =
            update_opf_metadata(&book.opf_bytes, target_lang, new_title, new_description)?;

        let mut all_modified = modified_files.clone();
        all_modified.insert(book.opf_zip_path.clone(), updated_opf_bytes);

        let temp_out = output_epub.with_extension("tmp.epub");
        let build_result = (|| -> Result<()> {
            let out_file = std::fs::File::create(&temp_out)?;
            let mut zf_out = ZipWriter::new(out_file);

            // 1. Write 'mimetype' FIRST, uncompressed (Stored)
            let mimetype_opts =
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            zf_out.start_file("mimetype", mimetype_opts)?;
            zf_out.write_all(b"application/epub+zip")?;

            // 2. Copy or update all other entries
            let src_file = std::fs::File::open(source_epub)?;
            let mut zf_src = ZipArchive::new(BufReader::new(src_file))?;
            let deflated_opts =
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

            for i in 0..zf_src.len() {
                let mut entry = zf_src.by_index(i)?;
                let name = entry.name().to_string();
                if name == "mimetype" || entry.is_dir() {
                    continue;
                }

                let content = if let Some(modified) = all_modified.get(&name) {
                    modified.clone()
                } else {
                    let mut buf = Vec::with_capacity(entry.size() as usize);
                    entry.read_to_end(&mut buf)?;
                    buf
                };

                zf_out.start_file(&name, deflated_opts)?;
                zf_out.write_all(&content)?;
            }

            zf_out.finish()?;
            Ok(())
        })();

        if let Err(e) = build_result {
            let _ = std::fs::remove_file(&temp_out);
            return Err(e);
        }

        if let Err(e) = std::fs::rename(&temp_out, output_epub) {
            let _ = std::fs::remove_file(&temp_out);
            return Err(e.into());
        }

        tracing::info!(
            "Successfully built translated EPUB: {}",
            output_epub.display()
        );
        Ok(())
    }
}

pub(crate) fn read_zip_entry<R: Read + std::io::Seek>(
    zf: &mut ZipArchive<R>,
    name: &str,
) -> Result<Vec<u8>> {
    let mut entry = zf.by_name(name)?;
    let mut buf = Vec::with_capacity(entry.size() as usize);
    entry.read_to_end(&mut buf)?;
    Ok(buf)
}

fn find_dc_text(doc: &roxmltree::Document<'_>, local_name: &str) -> Option<String> {
    doc.descendants()
        .find(|n| {
            n.is_element()
                && n.tag_name().name() == local_name
                && n.tag_name().namespace() == Some(DC_NS)
        })
        .and_then(|n| n.text())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(crate) fn posix_dirname(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some((dir, _)) => dir,
        None => "",
    }
}

fn posix_basename(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some((_, base)) => base,
        None => path,
    }
}

pub(crate) fn posix_join_norm(base_dir: &str, href: &str) -> String {
    let combined = if base_dir.is_empty() {
        href.to_string()
    } else {
        format!("{base_dir}/{href}")
    };

    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveDcField {
    Language,
    Title,
    Description,
}

fn match_dc_field(tag_name: &[u8]) -> Option<ActiveDcField> {
    let s = std::str::from_utf8(tag_name).ok()?;
    let local = s.rsplit_once(':').map_or(s, |(_, l)| l);
    let is_dc_prefixed = s.starts_with("dc:");
    if !is_dc_prefixed && s.contains(':') {
        return None;
    }
    match local {
        "language" => Some(ActiveDcField::Language),
        "title" => Some(ActiveDcField::Title),
        "description" => Some(ActiveDcField::Description),
        _ => None,
    }
}

fn is_metadata_end_tag(tag_name: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(tag_name) else {
        return false;
    };
    let local = s.rsplit_once(':').map_or(s, |(_, l)| l);
    local == "metadata"
}

fn update_opf_metadata(
    opf_bytes: &[u8],
    target_lang: &str,
    new_title: Option<&str>,
    new_description: Option<&str>,
) -> Result<Vec<u8>> {
    let mut reader = XmlReader::from_reader(opf_bytes);
    let mut writer = XmlWriter::new(Cursor::new(Vec::new()));
    let mut buf = Vec::new();

    let mut active_field: Option<ActiveDcField> = None;
    let mut saw_language = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let field = match_dc_field(e.name().as_ref());
                let replacement = match field {
                    Some(ActiveDcField::Language) => {
                        saw_language = true;
                        Some(target_lang)
                    }
                    Some(ActiveDcField::Title) => new_title,
                    Some(ActiveDcField::Description) => new_description,
                    None => None,
                };

                writer
                    .write_event(Event::Start(e.into_owned()))
                    .map_err(|err| EpubError::Xml(err.to_string()))?;

                if let Some(text) = replacement {
                    writer
                        .write_event(Event::Text(BytesText::new(text)))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                    active_field = field;
                }
            }
            Ok(Event::Empty(e)) => {
                let field = match_dc_field(e.name().as_ref());
                let replacement = match field {
                    Some(ActiveDcField::Language) => {
                        saw_language = true;
                        Some(target_lang)
                    }
                    Some(ActiveDcField::Title) => new_title,
                    Some(ActiveDcField::Description) => new_description,
                    None => None,
                };

                if let Some(text) = replacement {
                    let owned = e.into_owned();
                    let name_str = String::from_utf8_lossy(owned.name().as_ref()).to_string();
                    let mut start = BytesStart::new(name_str.clone());
                    for attr in owned.attributes().flatten() {
                        start.push_attribute(attr);
                    }
                    writer
                        .write_event(Event::Start(start))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                    writer
                        .write_event(Event::Text(BytesText::new(text)))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                    writer
                        .write_event(Event::End(BytesEnd::new(name_str)))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                } else {
                    writer
                        .write_event(Event::Empty(e.into_owned()))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                }
            }
            Ok(Event::Text(e)) => {
                let skip = matches!(
                    active_field,
                    Some(ActiveDcField::Language)
                        | Some(ActiveDcField::Title)
                        | Some(ActiveDcField::Description)
                );
                if !skip {
                    writer
                        .write_event(Event::Text(e.into_owned()))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                }
            }
            Ok(Event::CData(e)) => {
                let skip = matches!(
                    active_field,
                    Some(ActiveDcField::Language)
                        | Some(ActiveDcField::Title)
                        | Some(ActiveDcField::Description)
                );
                if !skip {
                    writer
                        .write_event(Event::CData(e.into_owned()))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                }
            }
            Ok(Event::End(e)) => {
                if !saw_language && is_metadata_end_tag(e.name().as_ref()) {
                    writer
                        .write_event(Event::Start(BytesStart::new("dc:language")))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                    writer
                        .write_event(Event::Text(BytesText::new(target_lang)))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                    writer
                        .write_event(Event::End(BytesEnd::new("dc:language")))
                        .map_err(|err| EpubError::Xml(err.to_string()))?;
                    saw_language = true;
                }
                active_field = None;
                writer
                    .write_event(Event::End(e.into_owned()))
                    .map_err(|err| EpubError::Xml(err.to_string()))?;
            }
            Ok(Event::Eof) => break,
            Ok(ev) => {
                writer
                    .write_event(ev.into_owned())
                    .map_err(|err| EpubError::Xml(err.to_string()))?;
            }
            Err(e) => return Err(EpubError::Xml(format!("OPF XML rewrite error: {e}"))),
        }
        buf.clear();
    }

    Ok(writer.into_inner().into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_epub_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sample_novel.epub")
    }

    #[test]
    fn test_parse_sample_novel_epub() {
        let parser = EPUBParser::new(sample_epub_path()).expect("open sample_novel.epub");
        let book = parser.parse().expect("parse sample_novel.epub");

        assert!(!book.title.is_empty());
        assert_eq!(book.language, "en");
        assert!(!book.manifest.is_empty());
        assert!(!book.spine.is_empty());
        assert!(book.spine.iter().all(|s| s.index >= 1));
    }

    #[test]
    fn test_parse_chapter_filter_variants() {
        let parser = EPUBParser::new(sample_epub_path()).expect("open sample_novel.epub");
        let book = parser.parse().expect("parse sample_novel.epub");
        assert!(
            book.spine.len() >= 3,
            "expected at least 3 spine items in sample_novel.epub"
        );

        // Range "1-2"
        let range = parse_chapter_filter(Some("1-2"), &book.spine);
        assert_eq!(range.len(), 2);
        assert_eq!(range[0].index, 1);
        assert_eq!(range[1].index, 2);

        // List "1,3"
        let list = parse_chapter_filter(Some("1,3"), &book.spine);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].index, 1);
        assert_eq!(list[1].index, 3);

        // Filename match
        let target_filename = posix_basename(&book.spine[1].manifest_item.href);
        let by_name = parse_chapter_filter(Some(target_filename), &book.spine);
        assert_eq!(by_name.len(), 1);
        assert_eq!(by_name[0].index, book.spine[1].index);
    }

    #[test]
    fn test_build_epub_mimetype_offset_zero_stored() {
        let src_path = sample_epub_path();
        let parser = EPUBParser::new(&src_path).expect("open sample_novel.epub");
        let book = parser.parse().expect("parse sample_novel.epub");

        let tmp = tempfile::tempdir().expect("tempdir");
        let out_path = tmp.path().join("translated.epub");

        EPUBBuilder::build(
            &src_path,
            &out_path,
            &book,
            &HashMap::new(),
            "id",
            Some("Novel Terjemahan"),
            None,
        )
        .expect("build translated epub");

        // Verify ZIP structure: index 0 == "mimetype", Stored, b"application/epub+zip"
        let out_file = std::fs::File::open(&out_path).expect("open built epub");
        let mut zf = ZipArchive::new(BufReader::new(out_file)).expect("open zip");
        let mut first = zf.by_index(0).expect("index 0 entry");
        assert_eq!(first.name(), "mimetype");
        assert_eq!(first.compression(), CompressionMethod::Stored);
        let mut mime_bytes = Vec::new();
        first.read_to_end(&mut mime_bytes).unwrap();
        assert_eq!(mime_bytes, b"application/epub+zip");
        drop(first);
        drop(zf);

        // Re-parse built EPUB and verify <dc:language> and <dc:title>
        let rebuilt_parser = EPUBParser::new(&out_path).expect("open rebuilt epub");
        let rebuilt_book = rebuilt_parser.parse().expect("parse rebuilt epub");
        assert_eq!(rebuilt_book.language, "id");
        assert_eq!(rebuilt_book.title, "Novel Terjemahan");
    }
}
