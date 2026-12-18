"""FastAPI 薄封装：只做组装、校验和错误格式。"""
import logging
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse,RedirectResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.pipeline import build_pipeline, count_chunks
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    StatusResponse,
)
from core.embedding import EmbeddingError
from core.exceptions import LLMError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # 启动时只加载一次
    app.state.pipeline = build_pipeline()
    app.state.n_chunks = count_chunks()
    app.state.lock = threading.Lock()
    yield


app = FastAPI(title="llm-practice", lifespan=lifespan)


def rebuild() -> None:
    """调用现有脚本重建样例语料索引。"""
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/build_index.py",
            "--corpus",
            "data/sample_docs",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        logger.error("索引重建失败：%s", completed.stderr)
        raise RuntimeError("索引重建失败")


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(
        status="ok",
        index_loaded=True,
        n_chunks=request.app.state.n_chunks,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    result = request.app.state.pipeline.answer(req.question)
    return AskResponse(**result.model_dump())


@app.post("/index", response_model=StatusResponse)
def rebuild_index(request: Request) -> StatusResponse:
    lock = request.app.state.lock
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="索引正在重建")
    try:
        rebuild()
        request.app.state.pipeline = build_pipeline()
        request.app.state.n_chunks = count_chunks()
    finally:
        lock.release()
    return StatusResponse(status="ok")


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": "HTTP_ERROR", "message": str(exc.detail)}},
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"error": {"code": "VALIDATION_ERROR", "message": "请求参数不合法"}},
    )


@app.exception_handler(Exception)
async def handle_all(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    code = "INTERNAL_ERROR"
    status = 500
    if isinstance(exc, LLMError):
        code, status = "LLM_UNAVAILABLE", 502
    elif isinstance(exc, EmbeddingError):
        code, status = "EMBEDDING_UNAVAILABLE", 502

    logger.error("请求处理失败", exc_info=exc)
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": "服务暂时不可用，请稍后重试",
            }
        },
    )

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")