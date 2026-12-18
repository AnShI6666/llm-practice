"""FastAPI 的请求/响应/错误模型。"""
from pydantic import BaseModel, Field


class CitationSchema(BaseModel):
    marker: int
    chunk_id: str
    doc_id: str
    start_char: int
    end_char: int
    quote: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)
    budget: int = Field(default=8000, ge=200, le=16000)


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[CitationSchema] = Field(default_factory=list)
    invalid_markers: list[int] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    n_chunks: int


class StatusResponse(BaseModel):
    status: str


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody