use std::collections::HashSet;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use zip::{CompressionMethod, ZipArchive};

use crate::epub::{posix_dirname, posix_join_norm, read_zip_entry};

/// Detailed results of EPUB validation.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    pub epub_path: PathBuf,
    pub is_valid: bool,
    pub calibre_available: bool,
    pub calibre_passed: Option<bool>,
    pub calibre_output: Option<String>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub checks_passed: Vec<String>,
}

impl ValidationReport {
    /// Format a human-readable validation summary.
    pub fn format_summary(&self) -> String {
        let mut lines = Vec::new();
        let name = self
            .epub_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.epub");

        lines.push("=".repeat(60));
        lines.push(format!("EPUB VALIDATION REPORT: {name}"));
        lines.push("=".repeat(60));

        for check in &self.checks_passed {
            lines.push(format!("  [PASS] {check}"));
        }

        if !self.warnings.is_empty() {
            lines.push("\nWarnings:".to_string());
            for w in &self.warnings {
                lines.push(format!("  [WARN] {w}"));
            }
        }

        if !self.errors.is_empty() {
            lines.push("\nErrors:".to_string());
            for e in &self.errors {
                lines.push(format!("  [FAIL] {e}"));
            }
        }

        lines.push("-".repeat(60));
        if self.calibre_available {
            let status = if self.calibre_passed == Some(true) {
                "PASS"
            } else {
                "FAIL"
            };
            lines.push(format!("Calibre (ebook-validate): {status}"));
            if let Some(out) = &self.calibre_output {
                if self.calibre_passed != Some(true) && !out.trim().is_empty() {
                    lines.push(format!("Calibre Details:\n{}", out.trim()));
                }
            }
        } else {
            lines.push(
                "Calibre (ebook-validate): NOT INSTALLED (Built-in validation used)".to_string(),
            );
        }

        let overall = if self.is_valid { "VALID" } else { "INVALID" };
        lines.push(format!("Overall Result: {overall}"));
        lines.push("=".repeat(60));
        lines.join("\n")
    }
}

/// Validates EPUB integrity using built-in XML parsing and optional Calibre CLI.
#[derive(Debug, Clone)]
pub struct EPUBValidator {
    pub epub_path: PathBuf,
}

impl EPUBValidator {
    pub fn new(epub_path: impl AsRef<Path>) -> Self {
        Self {
            epub_path: epub_path.as_ref().to_path_buf(),
        }
    }

    /// Run complete validation suite.
    pub fn validate(&self, run_calibre: bool) -> ValidationReport {
        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let mut checks_passed = Vec::new();

        if !self.epub_path.is_file() {
            return ValidationReport {
                epub_path: self.epub_path.clone(),
                is_valid: false,
                calibre_available: false,
                calibre_passed: None,
                calibre_output: None,
                errors: vec![format!(
                    "File tidak ditemukan: {}",
                    self.epub_path.display()
                )],
                warnings,
                checks_passed,
            };
        }

        self.run_builtin_checks(&mut errors, &mut warnings, &mut checks_passed);

        let calibre_bin = find_in_path("ebook-validate");
        let calibre_available = calibre_bin.is_some();
        let mut calibre_passed: Option<bool> = None;
        let mut calibre_output: Option<String> = None;

        if let Some(bin) = calibre_bin {
            if run_calibre && errors.is_empty() {
                match Command::new(&bin).arg(&self.epub_path).output() {
                    Ok(output) => {
                        let stdout = String::from_utf8_lossy(&output.stdout);
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        let combined = format!("{stdout}\n{stderr}");
                        calibre_output = Some(combined);
                        if output.status.success() {
                            calibre_passed = Some(true);
                            checks_passed.push(
                                "Calibre ebook-validate: Lolos validasi tanpa error.".to_string(),
                            );
                        } else {
                            calibre_passed = Some(false);
                            errors.push(
                                "Calibre ebook-validate menemukan pelanggaran standar EPUB."
                                    .to_string(),
                            );
                        }
                    }
                    Err(e) => {
                        warnings.push(format!("Gagal menjalankan Calibre ebook-validate: {e}"));
                    }
                }
            }
        }

        let is_valid = errors.is_empty() && calibre_passed != Some(false);

        ValidationReport {
            epub_path: self.epub_path.clone(),
            is_valid,
            calibre_available,
            calibre_passed,
            calibre_output,
            errors,
            warnings,
            checks_passed,
        }
    }

    fn run_builtin_checks(
        &self,
        errors: &mut Vec<String>,
        warnings: &mut Vec<String>,
        checks_passed: &mut Vec<String>,
    ) {
        let file = match std::fs::File::open(&self.epub_path) {
            Ok(f) => f,
            Err(e) => {
                errors.push(format!("Gagal membuka file EPUB: {e}"));
                return;
            }
        };

        let mut zf = match ZipArchive::new(BufReader::new(file)) {
            Ok(archive) => archive,
            Err(e) => {
                errors.push(format!("File rusak atau bukan arsip ZIP yang valid: {e}"));
                return;
            }
        };

        let mut namelist = Vec::with_capacity(zf.len());
        for i in 0..zf.len() {
            match zf.by_index(i) {
                Ok(entry) => namelist.push(entry.name().to_string()),
                Err(e) => {
                    errors.push(format!("Error pembacaan entry ZIP indeks {i}: {e}"));
                    return;
                }
            }
        }
        let name_set: HashSet<String> = namelist.iter().cloned().collect();

        // 1. Check mimetype at index 0, Stored, exact content
        if namelist.is_empty() {
            errors.push("Arsip EPUB kosong.".to_string());
        } else if namelist[0] != "mimetype" {
            errors.push(format!(
                "Spesifikasi EPUB dilanggar: file pertama harus 'mimetype', tetapi ditemukan '{}'.",
                namelist[0]
            ));
        } else if let Ok(mut m_entry) = zf.by_index(0) {
            if m_entry.compression() != CompressionMethod::Stored {
                errors.push("File 'mimetype' harus disimpan tanpa kompresi (Stored).".to_string());
            }
            let mut m_content = Vec::new();
            if let Err(e) = m_entry.read_to_end(&mut m_content) {
                errors.push(format!("Gagal membaca 'mimetype': {e}"));
            } else if m_content != b"application/epub+zip" {
                errors.push(format!(
                    "Konten mimetype tidak sesuai: {:?} (seharusnya b\"application/epub+zip\").",
                    String::from_utf8_lossy(&m_content)
                ));
            } else if m_entry.compression() == CompressionMethod::Stored {
                checks_passed.push(
                    "Spesifikasi ZIP dan file 'mimetype' valid (uncompressed, offset 0)."
                        .to_string(),
                );
            }
        }

        // 2. Container check
        let has_container = name_set.contains("META-INF/container.xml");
        if !has_container {
            errors.push("File 'META-INF/container.xml' tidak ditemukan.".to_string());
        } else {
            checks_passed.push("File META-INF/container.xml ditemukan.".to_string());
        }

        // 3. XML/XHTML Well-formedness check
        let xml_files: Vec<&String> = namelist
            .iter()
            .filter(|name| {
                let lower = name.to_ascii_lowercase();
                lower.ends_with(".xml")
                    || lower.ends_with(".xhtml")
                    || lower.ends_with(".html")
                    || lower.ends_with(".opf")
                    || lower.ends_with(".ncx")
            })
            .collect();

        let mut xml_errors = 0usize;
        for fname in &xml_files {
            match read_zip_entry(&mut zf, fname) {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    if let Err(ex) = roxmltree::Document::parse_with_options(
                        &text,
                        roxmltree::ParsingOptions {
                            allow_dtd: true,
                            ..Default::default()
                        },
                    ) {
                        xml_errors += 1;
                        errors.push(format!("Sintaks XML tidak valid pada '{fname}': {ex}"));
                    }
                }
                Err(ex) => {
                    xml_errors += 1;
                    errors.push(format!("Gagal membaca '{fname}': {ex}"));
                }
            }
        }

        if xml_errors == 0 {
            checks_passed.push(format!(
                "Semua file XML/XHTML ({} file) lolos uji well-formedness.",
                xml_files.len()
            ));
        }

        // 4. OPF Manifest existence check
        if has_container {
            if let Ok(c_bytes) = read_zip_entry(&mut zf, "META-INF/container.xml") {
                let c_str = String::from_utf8_lossy(&c_bytes);
                match roxmltree::Document::parse_with_options(
                    &c_str,
                    roxmltree::ParsingOptions {
                        allow_dtd: true,
                        ..Default::default()
                    },
                ) {
                    Ok(c_doc) => {
                        if let Some(rootfile) = c_doc
                            .descendants()
                            .find(|n| n.is_element() && n.tag_name().name() == "rootfile")
                        {
                            let opf_path = rootfile.attribute("full-path").unwrap_or("").trim();
                            if !opf_path.is_empty() && name_set.contains(opf_path) {
                                let opf_dir = posix_dirname(opf_path);
                                match read_zip_entry(&mut zf, opf_path) {
                                    Ok(opf_bytes) => {
                                        let opf_str = String::from_utf8_lossy(&opf_bytes);
                                        if let Ok(opf_doc) = roxmltree::Document::parse_with_options(
                                            &opf_str,
                                            roxmltree::ParsingOptions {
                                                allow_dtd: true,
                                                ..Default::default()
                                            },
                                        ) {
                                            let mut missing_items = 0usize;
                                            if let Some(manifest_node) =
                                                opf_doc.descendants().find(|n| {
                                                    n.is_element()
                                                        && n.tag_name().name() == "manifest"
                                                })
                                            {
                                                for item in manifest_node.children().filter(|n| {
                                                    n.is_element() && n.tag_name().name() == "item"
                                                }) {
                                                    let href = item.attribute("href").unwrap_or("");
                                                    let full_p = posix_join_norm(opf_dir, href);
                                                    if !name_set.contains(&full_p) {
                                                        missing_items += 1;
                                                        errors.push(format!(
                                                            "File manifest '{href}' terdaftar di OPF tapi tidak ada di zip."
                                                        ));
                                                    }
                                                }
                                            }
                                            if missing_items == 0 {
                                                checks_passed.push(
                                                    "Semua item manifest terdaftar valid dan ada di arsip ZIP."
                                                        .to_string(),
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => warnings
                                        .push(format!("Gagal membaca OPF '{opf_path}': {e}")),
                                }
                            }
                        }
                    }
                    Err(e) => warnings.push(format!("Gagal memeriksa manifest OPF: {e}")),
                }
            }
        }
    }
}

fn find_in_path(bin_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin_name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    fn sample_epub_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sample_novel.epub")
    }

    #[test]
    fn test_validate_valid_fixture_epub() {
        let validator = EPUBValidator::new(sample_epub_path());
        let report = validator.validate(false);

        assert!(report.is_valid, "errors: {:?}", report.errors);
        assert!(report.errors.is_empty());
        assert!(!report.checks_passed.is_empty());
    }

    #[test]
    fn test_validate_fails_when_mimetype_not_first_or_compressed() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // Case 1: mimetype compressed (Deflated)
        let compressed_path = tmp.path().join("compressed_mime.epub");
        {
            let f = std::fs::File::create(&compressed_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            zw.start_file("mimetype", opts).unwrap();
            zw.write_all(b"application/epub+zip").unwrap();
            zw.start_file("META-INF/container.xml", opts).unwrap();
            zw.write_all(br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#).unwrap();
            zw.finish().unwrap();
        }
        let report1 = EPUBValidator::new(&compressed_path).validate(false);
        assert!(!report1.is_valid);
        assert!(report1.errors.iter().any(|e| e.contains("tanpa kompresi")));

        // Case 2: mimetype not first entry
        let wrong_order_path = tmp.path().join("wrong_order.epub");
        {
            let f = std::fs::File::create(&wrong_order_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            zw.start_file("META-INF/container.xml", stored).unwrap();
            zw.write_all(br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"/>"#).unwrap();
            zw.start_file("mimetype", stored).unwrap();
            zw.write_all(b"application/epub+zip").unwrap();
            zw.finish().unwrap();
        }
        let report2 = EPUBValidator::new(&wrong_order_path).validate(false);
        assert!(!report2.is_valid);
        assert!(report2
            .errors
            .iter()
            .any(|e| e.contains("file pertama harus 'mimetype'")));
    }

    #[test]
    fn test_validate_fails_on_broken_xml_and_missing_manifest_item() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let broken_path = tmp.path().join("broken.epub");

        {
            let f = std::fs::File::create(&broken_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            let deflated =
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

            zw.start_file("mimetype", stored).unwrap();
            zw.write_all(b"application/epub+zip").unwrap();

            zw.start_file("META-INF/container.xml", deflated).unwrap();
            zw.write_all(
                br#"<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"#,
            )
            .unwrap();

            zw.start_file("OEBPS/content.opf", deflated).unwrap();
            zw.write_all(
                br#"<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <manifest>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="missing" href="missing.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="ch1"/></spine>
</package>"#,
            )
            .unwrap();

            zw.start_file("OEBPS/ch1.xhtml", deflated).unwrap();
            zw.write_all(b"<html><body><p>Unclosed paragraph</body></html>")
                .unwrap();

            zw.finish().unwrap();
        }

        let report = EPUBValidator::new(&broken_path).validate(false);
        assert!(!report.is_valid);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("Sintaks XML tidak valid") && e.contains("OEBPS/ch1.xhtml")),
            "expected broken XML error, got: {:?}",
            report.errors
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("missing.xhtml") && e.contains("tidak ada di zip")),
            "expected missing manifest item error, got: {:?}",
            report.errors
        );
    }
}
