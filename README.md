# PDF OCR API

A FastAPI + Docker wrapper for turning scanned or born-digital PDFs into
structured, page-demarcated text using Claude's vision API.

This is a from-scratch alternative to a GPU-hosted OCR pipeline: instead of
running a local vision-language model (e.g. [olmocr](https://github.com/allenai/olmocr))
on a CUDA box, the transcription call goes to a hosted Claude model. The
container is a plain `python:3.11-slim` image — no GPU, no CUDA, no multi-GB
model weights — so it builds and runs anywhere Docker runs, including a free
tier or a laptop.

## Why this exists

Local OCR pipelines are accurate but operationally heavy: a GPU host, a
multi-gigabyte model download, and a bespoke inference server just to turn a
PDF into text. This wraps the same problem in a stateless HTTP API backed by
a hosted model, which is the shape most downstream systems (a search index,
a RAG pipeline, an internal tool) actually want to call.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/ocr` | Transcribe a single PDF synchronously |
| `POST` | `/ocr/batch` | Submit 2+ PDFs for async batch transcription (50% cheaper) |
| `GET` | `/ocr/batch/{batch_id}` | Poll batch status; returns results once `ended` |

Both `/ocr` and `/ocr/batch` take a `model` query param: `fast` (Haiku 4.5),
`balanced` (Sonnet 5, default), or `quality` (Opus 4.8) — or a full Claude
model ID.

### Single PDF

```bash
curl -X POST "http://localhost:8000/ocr?model=balanced" \
  -F "file=@document.pdf"
```

Returns transcribed text split by page:

```json
{
  "filename": "document.pdf",
  "model": "balanced",
  "pages": [{"page_number": 1, "text": "..."}],
  "full_text": "--- page 1 ---\n...",
  "input_tokens": 1820,
  "output_tokens": 640
}
```

### Batch (cost-effective bulk processing)

```bash
curl -X POST "http://localhost:8000/ocr/batch?model=balanced" \
  -F "files=@a.pdf" -F "files=@b.pdf" -F "files=@c.pdf"
# => {"batch_id": "msgbatch_...", "filenames": [...], "status": "in_progress"}

curl "http://localhost:8000/ocr/batch/msgbatch_..."
# poll until "processing_status": "ended", then `results` is populated
```

Batches typically complete within an hour and cost half the per-token price
of synchronous requests — the right default for digitizing an archive rather
than serving interactive requests.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in ANTHROPIC_API_KEY
export $(cat .env | xargs)
uvicorn app.main:app --reload
```

## Run with Docker

```bash
docker build -t pdf-ocr-api .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... pdf-ocr-api
```

## Design notes

- **PDF input, not page-image rendering.** Claude's Messages API accepts a
  PDF directly as a `document` content block (up to 32MB / 600 pages) — there's
  no need for a `poppler`/`pdf2image` step to rasterize pages before sending
  them to the model.
- **Page boundaries are recovered from the model's output**, not from a
  separate vision pass — the prompt asks Claude to mark each page with a
  `--- page N ---` line, which `app/ocr.py::split_pages` parses back into
  structured results.
- **Model choice is a cost/quality dial, not fixed.** `fast`/`balanced`/`quality`
  map to Haiku 4.5 / Sonnet 5 / Opus 4.8 — pick per-document based on scan
  quality and how much transcription errors cost downstream.
