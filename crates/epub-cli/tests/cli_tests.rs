use std::path::Path;
use std::process::Command;

#[test]
fn test_cli_help_and_validate_flag() {
    let bin = env!("CARGO_BIN_EXE_epub-cli");

    // 1. --help
    let help_out = Command::new(bin)
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help_out.status.success());
    let help_stdout = String::from_utf8_lossy(&help_out.stdout);
    assert!(help_stdout.contains("--provider"));
    assert!(help_stdout.contains("--resume"));
    assert!(help_stdout.contains("--validate"));

    // 2. --validate on sample_novel.epub
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sample_novel.epub");
    let val_out = Command::new(bin)
        .arg(&fixture)
        .arg("--validate")
        .output()
        .expect("run --validate");
    assert!(
        val_out.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&val_out.stdout)
    );
    let val_stdout = String::from_utf8_lossy(&val_out.stdout);
    assert!(val_stdout.contains("Overall Result: VALID"));
}
