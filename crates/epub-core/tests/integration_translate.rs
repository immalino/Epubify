use std::collections::HashMap;
use std::path::{Path, PathBuf};

use epub_core::{
    compute_batch_source_hash, compute_file_hash, create_batches, CheckpointManager, Config,
    EPUBParser, EPUBValidator, GeminiTranslator, Glossary, NoopCallback, Provider,
    SegmentTranslation, TranslateOptions, TranslationBatchResponse, TranslationRunner,
    XHTMLTextMapper,
};
use serde_json::{json, Value};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

struct DynamicGeminiResponder;

impl Respond for DynamicGeminiResponder {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let body: Value = serde_json::from_slice(&req.body).expect("valid request json");
        let user_text = body
            .pointer("/contents/0/parts/0/text")
            .and_then(Value::as_str)
            .unwrap_or("");

        let json_start = user_text.find('[').unwrap_or(0);
        let json_end = user_text.rfind(']').map(|i| i + 1).unwrap_or(user_text.len());
        let items: Vec<Value> =
            serde_json::from_str(&user_text[json_start..json_end]).unwrap_or_default();

        let translations: Vec<SegmentTranslation> = items
            .into_iter()
            .filter_map(|item| {
                let id = item.get("id")?.as_str()?.to_string();
                let text = item.get("text")?.as_str()?.to_string();
                Some(SegmentTranslation {
                    id,
                    text: format!("[ID] {text}"),
                })
            })
            .collect();

        let resp_json = serde_json::to_string(&TranslationBatchResponse { translations }).unwrap();

        ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [{ "text": resp_json }]
                }
            }]
        }))
    }
}

#[tokio::test]
async fn test_end_to_end_translate_with_mock_api() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(DynamicGeminiResponder)
        .mount(&server)
        .await;

    let tmp = tempfile::tempdir().expect("tempdir");
    let input_epub = fixture_path("sample_novel.epub");
    let glossary_path = fixture_path("glossary.json");
    let output_epub = tmp.path().join("translated.epub");

    let mut cfg = Config::default_for_provider(Provider::Gemini);
    cfg.api_keys = vec!["mock-key-1".into()];
    cfg.checkpoint_dir = tmp.path().join("cache");

    let glossary = Glossary::load(&glossary_path).expect("load glossary");
    let translator =
        GeminiTranslator::new(cfg.clone(), Some(glossary.clone())).with_base_url(server.uri());

    let result = TranslationRunner::translate_book(
        &input_epub,
        Some(&output_epub),
        &cfg,
        Some(&glossary),
        &translator,
        TranslateOptions {
            run_validation: true,
            ..Default::default()
        },
        &NoopCallback,
    )
    .await
    .expect("translate_book");

    assert_eq!(result.failed_chapters, 0);
    assert!(result.completed_chapters >= 1);
    assert!(output_epub.exists());

    let report = EPUBValidator::new(&output_epub).validate(false);
    assert!(report.is_valid, "validation errors: {:?}", report.errors);
}

#[tokio::test]
async fn test_resume_skips_completed_batches() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(DynamicGeminiResponder)
        .mount(&server)
        .await;

    let tmp = tempfile::tempdir().expect("tempdir");
    let input_epub = fixture_path("sample_novel.epub");
    let output_epub = tmp.path().join("resumed.epub");
    let cache_dir = tmp.path().join("cache");

    let mut cfg = Config::default_for_provider(Provider::Gemini);
    cfg.api_keys = vec!["mock-key-1".into()];
    cfg.checkpoint_dir = cache_dir.clone();
    cfg.batch_size = 50;

    // Pre-populate checkpoint for chapter 1's batch b0001
    let book = EPUBParser::new(&input_epub).unwrap().parse().unwrap();
    let ch1 = &book.spine[0];
    let raw_bytes = EPUBParser::new(&input_epub)
        .unwrap()
        .read_zip_file(&ch1.manifest_item.full_zip_path)
        .unwrap();
    let (_, segments) = XHTMLTextMapper::new(true)
        .extract_segments(&raw_bytes)
        .unwrap();
    let batches = create_batches(&segments, cfg.batch_size, cfg.max_batch_chars);
    assert_eq!(batches.len(), 1, "expected chapter 1 to fit in 1 batch");

    let epub_hash = compute_file_hash(&input_epub).unwrap();
    let mut cm = CheckpointManager::new(epub_hash, &cfg.model, "none", Some(&cache_dir));
    let href = &ch1.manifest_item.href;
    cm.register_chapter(href, &ch1.idref, segments.len())
        .unwrap();

    let item_ids: Vec<String> = batches[0].iter().map(|s| s.id.clone()).collect();
    let source_hash = compute_batch_source_hash(&batches[0]);
    let mut cached_map = HashMap::new();
    for s in &batches[0] {
        cached_map.insert(s.id.clone(), format!("[CACHED] {}", s.inner_html));
    }
    cm.record_batch_success(href, "b0001", item_ids, &source_hash, cached_map)
        .unwrap();

    let translator = GeminiTranslator::new(cfg.clone(), None).with_base_url(server.uri());
    let result = TranslationRunner::translate_book(
        &input_epub,
        Some(&output_epub),
        &cfg,
        None,
        &translator,
        TranslateOptions {
            chapter_filter: Some("1".to_string()),
            resume: true,
            ..Default::default()
        },
        &NoopCallback,
    )
    .await
    .expect("resume translate_book");

    assert_eq!(result.completed_chapters, 1);
    assert_eq!(result.failed_chapters, 0);
    assert!(
        server.received_requests().await.unwrap().is_empty(),
        "mock server should receive zero requests for cached batch"
    );
}

#[test]
fn test_dry_run_makes_zero_api_calls() {
    let input_epub = fixture_path("sample_novel.epub");
    let cfg = Config::default_for_provider(Provider::Gemini);

    let stats = TranslationRunner::dry_run(&input_epub, &cfg, None).expect("dry_run");
    assert!(stats.total_chapters >= 1);
    assert!(stats.total_segments >= 1);
    assert!(stats.total_words >= 1);
    assert!(stats.total_chars >= 1);
    assert!(stats.estimated_tokens >= 1);
    assert!(stats.total_batches >= 1);
}

#[tokio::test]
async fn test_end_to_end_language_learning_mode_mock_api() {
    use epub_core::{OutputMode, ProficiencyLevel, SegmentGranularity};

    let tmp = tempfile::tempdir().expect("tempdir");
    let input_epub = fixture_path("sample_novel.epub");
    let output_epub = tmp.path().join("learning.epub");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(wiremock::matchers::path("/v1beta/models/gemini-3.5-flash-lite:generateContent"))
        .respond_with(|req: &wiremock::Request| {
            let body_val: Value = serde_json::from_slice(&req.body).unwrap();
            let user_text = body_val["contents"][0]["parts"][0]["text"]
                .as_str()
                .unwrap();
            let start = user_text.find('[').unwrap();
            let end = user_text.rfind(']').unwrap() + 1;
            let segs: Vec<Value> = serde_json::from_str(&user_text[start..end]).unwrap();
            let translations: Vec<Value> = segs
                .iter()
                .enumerate()
                .map(|(idx, s)| {
                    let id = s["id"].as_str().unwrap();
                    let orig = s["text"].as_str().unwrap();
                    let notes = if idx == 0 {
                        json!([])
                    } else {
                        json!([{
                            "category": "collocation",
                            "expression": "early June",
                            "explanation": "Kombinasi kata alami untuk menyebut awal bulan Juni.",
                            "example": "We arrived in early June.",
                            "example_translation": "Kami tiba pada awal Juni."
                        }])
                    };
                    json!({
                        "id": id,
                        "items": [{
                            "orig": orig,
                            "trans": format!("[ID] {orig}"),
                            "notes": notes
                        }]
                    })
                })
                .collect();

            let resp_text = serde_json::to_string(&json!({ "translations": translations })).unwrap();
            ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [{ "text": resp_text }] }
                }]
            }))
        })
        .mount(&server)
        .await;

    let mut cfg = Config::default_for_provider(Provider::Gemini);
    cfg.api_keys = vec!["test-key-1".to_string()];
    cfg.checkpoint_dir = tmp.path().join("cache");
    cfg.output_mode = OutputMode::LanguageLearning;
    cfg.granularity = SegmentGranularity::PerSentence;
    cfg.proficiency_level = ProficiencyLevel::Intermediate;

    let translator = epub_core::GeminiTranslator::new(cfg.clone(), None).with_base_url(server.uri());
    let result = TranslationRunner::translate_book(
        &input_epub,
        Some(&output_epub),
        &cfg,
        None,
        &translator,
        TranslateOptions {
            chapter_filter: Some("1".to_string()),
            run_validation: true,
            ..Default::default()
        },
        &NoopCallback,
    )
    .await
    .expect("language learning translate_book");

    assert_eq!(result.completed_chapters, 1);
    assert_eq!(result.failed_chapters, 0);
    assert!(result.validation_report.unwrap().is_valid);
    assert!(output_epub.is_file());
}
