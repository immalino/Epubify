use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Mutex;

use clap::Parser;
use epub_core::{
    create_translator, BilingualOrder, Config, ConfigOverrides, EPUBValidator, Glossary,
    OnChapterFailure, OutputMode, ProficiencyLevel, Provider, RotateStrategy, SegmentGranularity,
    TranslateOptions, TranslationCallback, TranslationEvent, TranslationRunner,
};
use indicatif::{ProgressBar, ProgressStyle};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "epub-cli",
    version,
    about = "Terjemahkan buku EPUB menggunakan Gemini API atau Ollama lokal (Pure Rust)"
)]
struct Cli {
    /// Path ke file EPUB sumber (opsional; default memindai --input-dir)
    input_epub: Option<PathBuf>,

    /// Path untuk menyimpan file EPUB hasil terjemahan
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Provider translasi: 'gemini' atau 'ollama'
    #[arg(long)]
    provider: Option<String>,

    /// URL endpoint Ollama (default: http://localhost:11434)
    #[arg(long)]
    ollama_url: Option<String>,

    /// Folder berkas EPUB sumber
    #[arg(long)]
    input_dir: Option<PathBuf>,

    /// Folder penyimpanan EPUB hasil terjemahan
    #[arg(long)]
    output_dir: Option<PathBuf>,

    /// Pilih bab tertentu (misal: '1', '1-3', '1,2,5', atau 'chapter01.xhtml')
    #[arg(long)]
    chapter: Option<String>,

    /// Lanjutkan proses translasi dari checkpoint terakhir
    #[arg(long)]
    resume: bool,

    /// Ulangi translasi hanya pada bab yang gagal
    #[arg(long)]
    retry_failed: bool,

    /// Bahasa sumber (default: en)
    #[arg(long)]
    source_lang: Option<String>,

    /// Bahasa target (default: id)
    #[arg(long)]
    target_lang: Option<String>,

    /// Gaya bahasa terjemahan (default: natural)
    #[arg(long)]
    style: Option<String>,

    /// Path ke file glosarium JSON
    #[arg(long)]
    glossary: Option<PathBuf>,

    /// Jumlah segmen per batch permintaan API
    #[arg(long)]
    batch_size: Option<usize>,

    /// Nama model yang digunakan
    #[arg(long)]
    model: Option<String>,

    /// Daftar satu atau lebih API key Gemini
    #[arg(long, num_args = 0..)]
    api_keys: Option<Vec<String>>,

    /// Strategi rotasi multi API key: 'round_robin' atau 'fallback_on_limit'
    #[arg(long)]
    rotate_strategy: Option<String>,

    /// Terjemahkan judul buku dan deskripsi metadata
    #[arg(long)]
    translate_metadata: bool,

    /// Hitung estimasi kata, karakter, token, dan batch tanpa memanggil API
    #[arg(long)]
    dry_run: bool,

    /// Batas maksimum percobaan retry per batch
    #[arg(long)]
    max_retries: Option<usize>,

    /// Batas waktu request timeout dalam detik
    #[arg(long)]
    timeout: Option<f64>,

    /// Jalankan pemeriksaan validitas standar EPUB
    #[arg(long)]
    validate: bool,

    /// Direktori penyimpanan checkpoint
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,

    /// Tindakan jika bab gagal: 'stop', 'retry', atau 'skip'
    #[arg(long)]
    on_chapter_failure: Option<String>,

    /// Izinkan pembuatan file EPUB akhir meski ada bab yang gagal
    #[arg(long)]
    allow_incomplete_build: bool,

    /// Tampilkan log debug detail
    #[arg(short, long)]
    verbose: bool,

    /// Mode output EPUB: 'full', 'bilingual', atau 'learning'
    #[arg(long)]
    mode: Option<String>,

    /// Urutan mode bilingual: 'original_first' atau 'translation_first'
    #[arg(long)]
    bilingual_order: Option<String>,

    /// Granularitas bilingual/penjelasan: 'paragraph' atau 'sentence'
    #[arg(long)]
    granularity: Option<String>,

    /// Tingkat kemahiran untuk mode belajar bahasa: 'beginner', 'intermediate', atau 'advanced'
    #[arg(long)]
    proficiency: Option<String>,
}

struct CliProgressCallback {
    bar: Mutex<Option<ProgressBar>>,
}

impl CliProgressCallback {
    fn new() -> Self {
        Self {
            bar: Mutex::new(None),
        }
    }
}

impl TranslationCallback for CliProgressCallback {
    fn on_event(&self, event: TranslationEvent) {
        match event {
            TranslationEvent::Log { level, message } => {
                eprintln!("[{level}] {message}");
            }
            TranslationEvent::Start {
                total_chapters,
                total_chars,
                total_segments,
            } => {
                println!(
                    "Memulai translasi: {total_chapters} bab, {total_segments} segmen, {total_chars} karakter."
                );
            }
            TranslationEvent::ChapterStart {
                chapter_idx,
                chapter_title,
                total_batches,
            } => {
                let pb = ProgressBar::new(total_batches as u64);
                pb.set_style(
                    ProgressStyle::with_template(
                        "{prefix} [{bar:30.cyan/blue}] {pos}/{len} batch ({msg})",
                    )
                    .unwrap_or_else(|_| ProgressStyle::default_bar()),
                );
                pb.set_prefix(format!("Bab {chapter_idx} ({chapter_title})"));
                *self.bar.lock().expect("pb lock") = Some(pb);
            }
            TranslationEvent::BatchComplete {
                batch_idx,
                translated_count,
                is_cache,
                ..
            } => {
                if let Some(pb) = self.bar.lock().expect("pb lock").as_ref() {
                    pb.set_position(batch_idx as u64);
                    pb.set_message(if is_cache {
                        format!("{translated_count} segmen (cache)")
                    } else {
                        format!("{translated_count} segmen")
                    });
                }
            }
            TranslationEvent::ChapterComplete { .. } => {
                if let Some(pb) = self.bar.lock().expect("pb lock").take() {
                    pb.finish_with_message("selesai");
                }
            }
            TranslationEvent::ChapterFailed {
                chapter_title,
                error_message,
                ..
            } => {
                if let Some(pb) = self.bar.lock().expect("pb lock").take() {
                    pb.abandon_with_message("gagal");
                }
                eprintln!("[FAIL] Bab {chapter_title}: {error_message}");
            }
            TranslationEvent::QuotaWarning {
                message,
                checkpoint_path,
            } => {
                if let Some(pb) = self.bar.lock().expect("pb lock").take() {
                    pb.abandon();
                }
                eprintln!("\n[QUOTA EXHAUSTED] {message}");
                eprintln!("Checkpoint tersimpan di: {}", checkpoint_path.display());
            }
            TranslationEvent::Complete {
                output_path,
                elapsed_seconds,
                failed_chapters,
            } => {
                println!("Selesai dalam {elapsed_seconds:.2}s (gagal: {failed_chapters} bab).");
                if let Some(path) = output_path {
                    println!("Output EPUB: {}", path.display());
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    let default_filter = if cli.verbose { "debug" } else { "info" };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    // Standalone validation mode: `epub-cli <file.epub> --validate`
    if cli.validate && cli.output.is_none() {
        if let Some(input_path) = &cli.input_epub {
            let report = EPUBValidator::new(input_path).validate(true);
            println!("{}", report.format_summary());
            return if report.is_valid {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            };
        }
    }

    let provider = cli
        .provider
        .as_deref()
        .and_then(|s| s.parse::<Provider>().ok());
    let rotate_strategy = cli
        .rotate_strategy
        .as_deref()
        .and_then(|s| s.parse::<RotateStrategy>().ok());
    let on_chapter_failure = cli
        .on_chapter_failure
        .as_deref()
        .and_then(|s| s.parse::<OnChapterFailure>().ok());
    let output_mode = cli.mode.as_deref().and_then(|s| s.parse::<OutputMode>().ok());
    let bilingual_order = cli
        .bilingual_order
        .as_deref()
        .and_then(|s| s.parse::<BilingualOrder>().ok());
    let granularity = cli
        .granularity
        .as_deref()
        .and_then(|s| s.parse::<SegmentGranularity>().ok());
    let proficiency_level = cli
        .proficiency
        .as_deref()
        .and_then(|s| s.parse::<ProficiencyLevel>().ok());

    let overrides = ConfigOverrides {
        provider,
        model: cli.model.clone(),
        batch_size: cli.batch_size,
        source_lang: cli.source_lang.clone(),
        target_lang: cli.target_lang.clone(),
        style: cli.style.clone(),
        request_timeout: cli.timeout,
        input_dir: cli.input_dir.clone(),
        output_dir: cli.output_dir.clone(),
        ollama_base_url: cli.ollama_url.clone(),
        api_keys: cli.api_keys.clone(),
        max_retries: cli.max_retries,
        checkpoint_dir: cli.checkpoint_dir.clone(),
        rotate_strategy,
        on_chapter_failure,
        prevent_incomplete_build: Some(!cli.allow_incomplete_build),
        translate_metadata: Some(cli.translate_metadata),
        dry_run: Some(cli.dry_run),
        verbose: Some(cli.verbose),
        output_mode,
        bilingual_order,
        granularity,
        proficiency_level,
        ..Default::default()
    };

    let config = Config::from_env_and_overrides(overrides);

    let glossary = match &cli.glossary {
        Some(path) => match Glossary::load(path) {
            Ok(g) => {
                tracing::info!("Loaded glossary: {} term(s) (hash {})", g.len(), g.hash());
                Some(g)
            }
            Err(e) => {
                eprintln!("Gagal memuat glosarium {}: {e}", path.display());
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let Some(input_path) = cli.input_epub else {
        eprintln!("Mohon tentukan path file EPUB sumber, atau jalankan dengan --help.");
        return ExitCode::from(1);
    };

    if cli.dry_run {
        match TranslationRunner::dry_run(&input_path, &config, cli.chapter.as_deref()) {
            Ok(stats) => {
                println!("=== DRY RUN SUMMARY ===");
                println!("Provider        : {}", stats.provider);
                println!("Model           : {}", stats.model);
                println!("Bab             : {}", stats.total_chapters);
                println!("Segmen          : {}", stats.total_segments);
                println!("Kata            : {}", stats.total_words);
                println!("Karakter        : {}", stats.total_chars);
                println!("Estimasi Token  : {}", stats.estimated_tokens);
                println!("Total Batch API : {}", stats.total_batches);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("Dry run gagal: {e}");
                return ExitCode::from(1);
            }
        }
    }

    let output_path = cli.output.unwrap_or_else(|| {
        let fname = input_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("translated.epub");
        config.output_dir.join(fname)
    });

    let translator = create_translator(&config, glossary.clone());
    let options = TranslateOptions {
        chapter_filter: cli.chapter,
        resume: cli.resume,
        retry_failed: cli.retry_failed,
        run_validation: cli.validate,
        run_calibre: false,
        stop_flag: None,
    };

    let callback = CliProgressCallback::new();
    match TranslationRunner::translate_book(
        &input_path,
        Some(&output_path),
        &config,
        glossary.as_ref(),
        translator.as_ref(),
        options,
        &callback,
    )
    .await
    {
        Ok(res) => {
            if let Some(report) = res.validation_report {
                println!("{}", report.format_summary());
            }
            if res.failed_chapters == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            }
        }
        Err(e) => {
            eprintln!("Translasi gagal: {e}");
            ExitCode::from(1)
        }
    }
}
