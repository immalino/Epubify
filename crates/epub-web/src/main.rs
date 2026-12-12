use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Multipart, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use epub_core::{
    create_translator, Config, EPUBValidator, Glossary, TranslateOptions, TranslationCallback,
    TranslationEvent, TranslationRunner,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::{broadcast, RwLock};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::{Stream, StreamExt};

#[derive(Clone)]
struct WebState {
    glossary: Arc<RwLock<Glossary>>,
    uploaded_epub: Arc<RwLock<Option<PathBuf>>>,
    output_epub: Arc<RwLock<Option<PathBuf>>>,
    events_tx: broadcast::Sender<String>,
    work_dir: PathBuf,
}

impl WebState {
    fn new(work_dir: PathBuf) -> Self {
        let (events_tx, _) = broadcast::channel(128);
        Self {
            glossary: Arc::new(RwLock::new(Glossary::default())),
            uploaded_epub: Arc::new(RwLock::new(None)),
            output_epub: Arc::new(RwLock::new(None)),
            events_tx,
            work_dir,
        }
    }
}

struct SseCallback {
    tx: broadcast::Sender<String>,
}

impl TranslationCallback for SseCallback {
    fn on_event(&self, event: TranslationEvent) {
        let payload = match event {
            TranslationEvent::Log { level, message } => {
                json!({ "type": "log", "level": level, "message": message })
            }
            TranslationEvent::Start {
                total_chapters,
                total_chars,
                total_segments,
            } => json!({
                "type": "start",
                "total_chapters": total_chapters,
                "total_chars": total_chars,
                "total_segments": total_segments
            }),
            TranslationEvent::ChapterStart {
                chapter_idx,
                chapter_title,
                total_batches,
            } => json!({
                "type": "chapter_start",
                "chapter_idx": chapter_idx,
                "chapter_title": chapter_title,
                "total_batches": total_batches
            }),
            TranslationEvent::BatchComplete {
                chapter_idx,
                batch_idx,
                total_batches,
                translated_count,
                is_cache,
            } => json!({
                "type": "batch_complete",
                "chapter_idx": chapter_idx,
                "batch_idx": batch_idx,
                "total_batches": total_batches,
                "translated_count": translated_count,
                "is_cache": is_cache
            }),
            TranslationEvent::ChapterComplete {
                chapter_idx,
                chapter_title,
            } => json!({
                "type": "chapter_complete",
                "chapter_idx": chapter_idx,
                "chapter_title": chapter_title
            }),
            TranslationEvent::ChapterFailed {
                chapter_idx,
                chapter_title,
                error_message,
            } => json!({
                "type": "chapter_failed",
                "chapter_idx": chapter_idx,
                "chapter_title": chapter_title,
                "error_message": error_message
            }),
            TranslationEvent::QuotaWarning { message, .. } => {
                json!({ "type": "quota_warning", "message": message })
            }
            TranslationEvent::Complete {
                output_path,
                elapsed_seconds,
                failed_chapters,
            } => json!({
                "type": "complete",
                "has_output": output_path.is_some(),
                "elapsed_seconds": elapsed_seconds,
                "failed_chapters": failed_chapters
            }),
        };
        let _ = self.tx.send(payload.to_string());
    }
}

#[derive(Debug, Deserialize)]
struct PathRequest {
    path: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GlossaryPayload {
    terms: BTreeMap<String, String>,
    notes: String,
}

#[derive(Debug, Deserialize)]
struct TranslateRequest {
    path: Option<String>,
    chapter: Option<String>,
    resume: Option<bool>,
}

fn build_router(state: WebState) -> Router {
    Router::new()
        .route("/", get(index_page))
        .route("/health", get(health_check))
        .route("/api/upload", post(upload_epub))
        .route("/api/inspect", get(inspect_uploaded).post(inspect_by_path))
        .route("/api/glossary", get(get_glossary).post(update_glossary))
        .route("/api/validate", post(validate_epub))
        .route("/api/translate", post(start_translate))
        .route("/api/events", get(sse_events))
        .route("/api/download", get(download_output))
        .with_state(state)
}

async fn index_page() -> Html<&'static str> {
    Html(
        r#"<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <title>Epubify Web UI</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; background: #111827; color: #f3f4f6; }
    .card { background: #1f2937; padding: 1rem 1.25rem; border-radius: 8px; margin-bottom: 1rem; }
    button { background: #2563eb; color: white; border: none; padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; }
    pre { background: #030712; padding: 0.75rem; border-radius: 6px; overflow-x: auto; max-height: 260px; }
  </style>
</head>
<body>
  <h1>Epubify Web UI</h1>
  <div class="card">
    <h3>1. Upload &amp; Inspect EPUB</h3>
    <input type="file" id="epubFile" accept=".epub" />
    <button onclick="uploadEpub()">Upload &amp; Inspect</button>
    <button onclick="validateEpub()">Validate EPUB</button>
    <pre id="inspectOut">Belum ada EPUB.</pre>
  </div>
  <div class="card">
    <h3>2. Progres Translasi (SSE)</h3>
    <button onclick="startTranslate()">Mulai Translasi</button>
    <a href="/api/download"><button type="button">Download Hasil</button></a>
    <pre id="eventsOut"></pre>
  </div>
  <script>
    const evSource = new EventSource('/api/events');
    evSource.onmessage = (e) => {
      const box = document.getElementById('eventsOut');
      box.textContent += e.data + '\n';
    };
    async function uploadEpub() {
      const file = document.getElementById('epubFile').files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      await fetch('/api/upload', { method: 'POST', body: fd });
      const res = await fetch('/api/inspect');
      document.getElementById('inspectOut').textContent = JSON.stringify(await res.json(), null, 2);
    }
    async function validateEpub() {
      const res = await fetch('/api/validate', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
      document.getElementById('inspectOut').textContent = JSON.stringify(await res.json(), null, 2);
    }
    async function startTranslate() {
      await fetch('/api/translate', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    }
  </script>
</body>
</html>"#,
    )
}

async fn health_check() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok" }))
}

async fn upload_epub(
    State(state): State<WebState>,
    mut multipart: Multipart,
) -> std::result::Result<Json<serde_json::Value>, (StatusCode, String)> {
    std::fs::create_dir_all(&state.work_dir)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
    {
        if field.name() == Some("file") {
            let bytes = field
                .bytes()
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let target = state.work_dir.join("uploaded.epub");
            std::fs::write(&target, &bytes)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            *state.uploaded_epub.write().await = Some(target.clone());
            return Ok(Json(
                json!({ "uploaded": target.display().to_string(), "bytes": bytes.len() }),
            ));
        }
    }

    Err((
        StatusCode::BAD_REQUEST,
        "Missing 'file' multipart field".to_string(),
    ))
}

async fn inspect_uploaded(
    State(state): State<WebState>,
) -> std::result::Result<Json<serde_json::Value>, (StatusCode, String)> {
    let path = state
        .uploaded_epub
        .read()
        .await
        .clone()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "No EPUB uploaded".to_string()))?;
    inspect_path_to_json(&path)
}

async fn inspect_by_path(
    State(state): State<WebState>,
    Json(req): Json<PathRequest>,
) -> std::result::Result<Json<serde_json::Value>, (StatusCode, String)> {
    let path = match req.path {
        Some(p) => PathBuf::from(p),
        None => state
            .uploaded_epub
            .read()
            .await
            .clone()
            .ok_or_else(|| (StatusCode::BAD_REQUEST, "No EPUB path provided".to_string()))?,
    };
    inspect_path_to_json(&path)
}

fn inspect_path_to_json(
    path: &Path,
) -> std::result::Result<Json<serde_json::Value>, (StatusCode, String)> {
    let info = TranslationRunner::inspect_epub(path)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let chapters: Vec<serde_json::Value> = info
        .chapters
        .iter()
        .map(|c| {
            json!({
                "index": c.index,
                "id": c.id,
                "href": c.href,
                "segment_count": c.segment_count,
                "char_count": c.char_count,
            })
        })
        .collect();
    Ok(Json(json!({
        "title": info.title,
        "creator": info.creator,
        "language": info.language,
        "total_segments": info.total_segments,
        "total_chars": info.total_chars,
        "chapters": chapters
    })))
}

async fn get_glossary(State(state): State<WebState>) -> Json<GlossaryPayload> {
    let g = state.glossary.read().await;
    Json(GlossaryPayload {
        terms: g.terms.clone(),
        notes: g.notes.clone(),
    })
}

async fn update_glossary(
    State(state): State<WebState>,
    Json(payload): Json<GlossaryPayload>,
) -> Json<serde_json::Value> {
    let new_glossary = Glossary::new(payload.terms, payload.notes);
    let hash = new_glossary.hash();
    let count = new_glossary.len();
    *state.glossary.write().await = new_glossary;
    Json(json!({ "status": "updated", "terms_count": count, "hash": hash }))
}

async fn validate_epub(
    State(state): State<WebState>,
    Json(req): Json<PathRequest>,
) -> std::result::Result<Json<serde_json::Value>, (StatusCode, String)> {
    let path = match req.path {
        Some(p) => PathBuf::from(p),
        None => state
            .uploaded_epub
            .read()
            .await
            .clone()
            .ok_or_else(|| (StatusCode::BAD_REQUEST, "No EPUB path provided".to_string()))?,
    };
    let report = EPUBValidator::new(&path).validate(false);
    Ok(Json(json!({
        "is_valid": report.is_valid,
        "errors": report.errors,
        "warnings": report.warnings,
        "checks_passed": report.checks_passed,
    })))
}

async fn start_translate(
    State(state): State<WebState>,
    Json(req): Json<TranslateRequest>,
) -> std::result::Result<Json<serde_json::Value>, (StatusCode, String)> {
    let input_path = match req.path {
        Some(p) => PathBuf::from(p),
        None => state
            .uploaded_epub
            .read()
            .await
            .clone()
            .ok_or_else(|| (StatusCode::BAD_REQUEST, "No EPUB path provided".to_string()))?,
    };
    let output_path = state.work_dir.join("translated.epub");
    let glossary = state.glossary.read().await.clone();
    let glossary_opt = if glossary.is_empty() && glossary.notes.is_empty() {
        None
    } else {
        Some(glossary)
    };
    let config = Config::from_env_and_overrides(Default::default());
    let options = TranslateOptions {
        chapter_filter: req.chapter,
        resume: req.resume.unwrap_or(true),
        run_validation: true,
        ..Default::default()
    };

    let state_clone = state.clone();
    let out_clone = output_path.clone();
    tokio::spawn(async move {
        let translator = create_translator(&config, glossary_opt.clone());
        let cb = SseCallback {
            tx: state_clone.events_tx.clone(),
        };
        match TranslationRunner::translate_book(
            &input_path,
            Some(&out_clone),
            &config,
            glossary_opt.as_ref(),
            translator.as_ref(),
            options,
            &cb,
        )
        .await
        {
            Ok(res) => {
                *state_clone.output_epub.write().await = res.output_path;
            }
            Err(e) => {
                let _ = state_clone
                    .events_tx
                    .send(json!({ "type": "error", "message": e.to_string() }).to_string());
            }
        }
    });

    Ok(Json(json!({ "status": "started" })))
}

async fn sse_events(
    State(state): State<WebState>,
) -> Sse<impl Stream<Item = std::result::Result<Event, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|msg| match msg {
        Ok(data) => Some(Ok(Event::default().data(data))),
        Err(_) => None,
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn download_output(State(state): State<WebState>) -> Response {
    let Some(path) = state.output_epub.read().await.clone() else {
        return (StatusCode::NOT_FOUND, "No translated EPUB ready").into_response();
    };
    match std::fs::read(&path) {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, "application/epub+zip"),
                (
                    header::CONTENT_DISPOSITION,
                    "attachment; filename=\"translated.epub\"",
                ),
            ],
            bytes,
        )
            .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().init();

    let work_dir = std::env::temp_dir().join("epubify-web");
    let app = build_router(WebState::new(work_dir));
    let addr: SocketAddr = "127.0.0.1:8080".parse().expect("valid addr");
    tracing::info!("epub-web listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
    axum::serve(listener, app).await.expect("serve");
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use serde_json::Value;
    use tower::ServiceExt;

    fn sample_epub_path() -> String {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/sample_novel.epub")
            .to_string_lossy()
            .into_owned()
    }

    #[tokio::test]
    async fn test_web_health_inspect_glossary_and_validate() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let app = build_router(WebState::new(tmp.path().to_path_buf()));

        // 1. /health
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");

        // 2. /api/inspect
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/inspect")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "path": sample_epub_path() }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["language"], "en");
        assert!(!v["chapters"].as_array().unwrap().is_empty());

        // 3. /api/glossary (POST then GET)
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/glossary")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "terms": { "Clara": "Clara" }, "notes": "Classic" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/glossary")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["terms"]["Clara"], "Clara");
        assert_eq!(v["notes"], "Classic");

        // 4. /api/validate
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/validate")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "path": sample_epub_path() }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["is_valid"], true);
    }
}
