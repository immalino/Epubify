pub mod checkpoint;
pub mod config;
pub mod epub;
pub mod error;
pub mod glossary;
pub mod runner;
pub mod text_mapper;
pub mod translator;
pub mod validator;

pub use checkpoint::{
    compute_content_hash, compute_file_hash, BatchRecord, BatchStatus, ChapterRecord,
    CheckpointManager, CheckpointSummary,
};
pub use config::{
    BilingualOrder, Config, ConfigOverrides, OnChapterFailure, OutputMode, ProficiencyLevel,
    Provider, RotateStrategy, SegmentGranularity,
};
pub use epub::{parse_chapter_filter, EPUBBook, EPUBBuilder, EPUBParser, ManifestItem, SpineItem};
pub use error::{EpubError, Result};
pub use glossary::Glossary;
pub use runner::{
    compute_batch_source_hash, compute_batch_source_hash_for_config, ChannelCallback, ChapterInfo,
    DryRunStats, EpubInspection, NoopCallback, TranslateOptions, TranslationCallback,
    TranslationEvent, TranslationResult, TranslationRunner,
};
pub use text_mapper::{
    auto_close_void_tags, clean_inner_for_prompt, sanitize_xml_entities, validate_inline_markup,
    MarkupValidationResult, ParsedXhtml, TranslatableSegment, XHTMLTextMapper, BLOCK_TAGS,
    SKIP_TAGS,
};
pub use translator::{
    create_batches, create_translator, encode_structured_payload, parse_structured_payload,
    GeminiTranslator, KeyManager, LearningNote, NoteCategory, OllamaTranslator, SegmentInput,
    SegmentTranslation, StructuredSegmentPayload, StructuredUnit, TranslationBatchResponse,
    Translator,
};
pub use validator::{EPUBValidator, ValidationReport};
