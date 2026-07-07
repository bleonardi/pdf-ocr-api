import base64
import os
import re

import anthropic

from app.models import BatchResultItem, PageTranscription

MODEL_ALIASES = {
    "fast": "claude-haiku-4-5",
    "balanced": "claude-sonnet-5",
    "quality": "claude-opus-4-8",
}
DEFAULT_MODEL_ALIAS = "balanced"

TRANSCRIPTION_PROMPT = (
    "Transcribe this PDF to plain text, preserving natural reading order "
    "(multi-column layouts read left-to-right, top-to-bottom within each column). "
    "Output one section per page, each starting on its own line with exactly "
    "`--- page N ---` (N = 1-indexed page number), followed by the transcribed text. "
    "Include headers, footers, footnotes, and captions inline where they occur. "
    "Describe figures, tables, and images in brief square brackets, e.g. "
    "[figure: bar chart of annual revenue]. Do not add commentary, summaries, "
    "or content that is not present in the document."
)

_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def resolve_model(alias: str | None) -> str:
    alias = alias or DEFAULT_MODEL_ALIAS
    if alias in MODEL_ALIASES:
        return MODEL_ALIASES[alias]
    if alias in MODEL_ALIASES.values():
        return alias
    raise ValueError(
        f"Unknown model '{alias}'. Use one of {list(MODEL_ALIASES)} "
        f"or a full model ID: {list(MODEL_ALIASES.values())}"
    )


def _document_block(pdf_bytes: bytes) -> dict:
    return {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.standard_b64encode(pdf_bytes).decode("utf-8"),
        },
    }


def _build_request(pdf_bytes: bytes, model: str) -> dict:
    return {
        "model": model,
        "max_tokens": 64000,
        "thinking": {"type": "disabled"},
        "messages": [
            {
                "role": "user",
                "content": [
                    _document_block(pdf_bytes),
                    {"type": "text", "text": TRANSCRIPTION_PROMPT},
                ],
            }
        ],
    }


_PAGE_SPLIT_RE = re.compile(r"^--- page (\d+) ---\s*$", re.MULTILINE)


def split_pages(full_text: str) -> list[PageTranscription]:
    matches = list(_PAGE_SPLIT_RE.finditer(full_text))
    if not matches:
        return [PageTranscription(page_number=1, text=full_text.strip())]

    pages = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        pages.append(
            PageTranscription(
                page_number=int(match.group(1)),
                text=full_text[start:end].strip(),
            )
        )
    return pages


def transcribe_pdf(pdf_bytes: bytes, model_alias: str | None = None) -> tuple[str, list[PageTranscription], int, int]:
    """Synchronous single-document transcription via the Messages API."""
    model = resolve_model(model_alias)
    client = get_client()
    request = _build_request(pdf_bytes, model)
    with client.messages.stream(**request) as stream:
        message = stream.get_final_message()

    full_text = "".join(block.text for block in message.content if block.type == "text")
    pages = split_pages(full_text)
    return full_text, pages, message.usage.input_tokens, message.usage.output_tokens


def build_batch_requests(files: dict[str, bytes], model_alias: str | None = None) -> list[dict]:
    """Build one Batch API request per file, keyed by filename via custom_id."""
    model = resolve_model(model_alias)
    requests = []
    for filename, pdf_bytes in files.items():
        params = _build_request(pdf_bytes, model)
        # Batches API does not accept `thinking: disabled` alongside no streaming param issues,
        # but max_tokens above 16k on non-streaming batch requests is fine — batches don't
        # have the SDK's synchronous HTTP timeout guard.
        requests.append({"custom_id": filename, "params": params})
    return requests


def parse_batch_results(client: anthropic.Anthropic, batch_id: str) -> list[BatchResultItem]:
    results = []
    for result in client.messages.batches.results(batch_id):
        filename = result.custom_id
        if result.result.type == "succeeded":
            message = result.result.message
            full_text = "".join(b.text for b in message.content if b.type == "text")
            results.append(
                BatchResultItem(
                    filename=filename,
                    status="succeeded",
                    pages=split_pages(full_text),
                    full_text=full_text,
                )
            )
        else:
            results.append(
                BatchResultItem(
                    filename=filename,
                    status=result.result.type,
                    error=getattr(result.result, "error", None) and str(result.result.error),
                )
            )
    return results
