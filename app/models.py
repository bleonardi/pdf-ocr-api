from pydantic import BaseModel


class PageTranscription(BaseModel):
    page_number: int
    text: str


class OcrResponse(BaseModel):
    filename: str
    model: str
    pages: list[PageTranscription]
    full_text: str
    input_tokens: int
    output_tokens: int


class BatchSubmitResponse(BaseModel):
    batch_id: str
    filenames: list[str]
    status: str


class BatchResultItem(BaseModel):
    filename: str
    status: str
    pages: list[PageTranscription] | None = None
    full_text: str | None = None
    error: str | None = None


class BatchStatusResponse(BaseModel):
    batch_id: str
    processing_status: str
    results: list[BatchResultItem] | None = None
