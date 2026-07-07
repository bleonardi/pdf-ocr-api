import anthropic
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from app.models import BatchStatusResponse, BatchSubmitResponse, OcrResponse
from app.ocr import build_batch_requests, get_client, parse_batch_results, transcribe_pdf

MAX_PDF_BYTES = 30 * 1024 * 1024  # stay under the API's 32MB request limit

app = FastAPI(
    title="PDF OCR API",
    description=(
        "FastAPI wrapper around Claude's vision API for PDF page transcription. "
        "No GPU or local model required — runs anywhere Docker runs."
    ),
    version="1.0.0",
)


async def _read_pdf(file: UploadFile) -> bytes:
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(400, f"'{file.filename}' is not a PDF (got {file.content_type})")
    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, f"'{file.filename}' exceeds the {MAX_PDF_BYTES // (1024 * 1024)}MB limit")
    return data


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ocr", response_model=OcrResponse)
async def ocr(
    file: UploadFile = File(...),
    model: str = Query("balanced", description="fast | balanced | quality, or a full Claude model ID"),
) -> OcrResponse:
    pdf_bytes = await _read_pdf(file)
    try:
        full_text, pages, input_tokens, output_tokens = transcribe_pdf(pdf_bytes, model)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Claude API request failed: {e}")

    return OcrResponse(
        filename=file.filename or "document.pdf",
        model=model,
        pages=pages,
        full_text=full_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


@app.post("/ocr/batch", response_model=BatchSubmitResponse)
async def submit_batch(
    files: list[UploadFile] = File(...),
    model: str = Query("balanced", description="fast | balanced | quality, or a full Claude model ID"),
) -> BatchSubmitResponse:
    if len(files) < 2:
        raise HTTPException(400, "Batch endpoint is for 2+ PDFs; use POST /ocr for a single file")

    contents: dict[str, bytes] = {}
    for f in files:
        if f.filename in contents:
            raise HTTPException(400, f"Duplicate filename '{f.filename}' — filenames are used as batch IDs")
        contents[f.filename or f"file-{len(contents)}.pdf"] = await _read_pdf(f)

    try:
        requests = build_batch_requests(contents, model)
    except ValueError as e:
        raise HTTPException(400, str(e))

    batch = get_client().messages.batches.create(requests=requests)
    return BatchSubmitResponse(
        batch_id=batch.id,
        filenames=list(contents.keys()),
        status=batch.processing_status,
    )


@app.get("/ocr/batch/{batch_id}", response_model=BatchStatusResponse)
def get_batch(batch_id: str) -> BatchStatusResponse:
    client = get_client()
    try:
        batch = client.messages.batches.retrieve(batch_id)
    except anthropic.NotFoundError:
        raise HTTPException(404, f"Batch '{batch_id}' not found")

    if batch.processing_status != "ended":
        return BatchStatusResponse(batch_id=batch_id, processing_status=batch.processing_status)

    results = parse_batch_results(client, batch_id)
    return BatchStatusResponse(batch_id=batch_id, processing_status="ended", results=results)
