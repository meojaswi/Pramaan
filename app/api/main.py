from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from urllib.parse import unquote_plus, urlsplit, urlunsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response, status
from pydantic import HttpUrl, ValidationError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app.api.articles import read_article, submit_article
from app.api.schemas import ArticleProgress, ArticleSubmission, UrlSubmission
from app.database import database_url


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    engine = create_engine(database_url(), pool_pre_ping=True)
    app.state.engine = engine
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(title="Pramaan API", lifespan=lifespan)


def canonicalize_url(url: HttpUrl) -> str:
    if url.username is not None or url.password is not None:
        raise HTTPException(status_code=422, detail="Article URLs must not include credentials.")

    parts = urlsplit(str(url))
    # Preserve the order and encoding of all query parameters that may select article content.
    query = "&".join(
        pair for pair in parts.query.split("&")
        if not unquote_plus(pair.partition("=")[0]).casefold().startswith("utm_")
    )
    return urlunsplit(parts._replace(query=query, fragment=""))


async def limited_body(request: Request, limit: int) -> AsyncGenerator[bytes]:
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(status_code=413, detail="Request body is too large.")
        yield chunk


async def read_submission(request: Request) -> str | bytes:
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type == "application/json":
        body = bytearray()
        async for chunk in limited_body(request, MAX_JSON_BYTES):
            body.extend(chunk)
        try:
            submission = UrlSubmission.model_validate_json(body)
        except ValidationError as error:
            raise HTTPException(status_code=422, detail="Send a JSON object with an HTTP or HTTPS URL.") from error
        return canonicalize_url(submission.url)

    if media_type != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Send a JSON URL or a multipart image.")

    parser = MultiPartParser(
        request.headers, limited_body(request, MAX_IMAGE_BYTES + MULTIPART_OVERHEAD_BYTES),
        max_files=1, max_fields=0,
    )
    try:
        form = await parser.parse()
    except MultiPartException as error:
        raise HTTPException(status_code=400, detail="Send one image as multipart form data.") from error

    try:
        upload = form.get("image")
        if not isinstance(upload, UploadFile):
            raise HTTPException(status_code=422, detail="The multipart field must be named 'image'.")
        image = await upload.read(MAX_IMAGE_BYTES + 1)
    finally:
        await form.close()

    if len(image) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Images must be 10 MiB or smaller.")
    if not (
        image.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"))
        or (image.startswith(b"RIFF") and image[8:12] == b"WEBP")
    ):
        raise HTTPException(status_code=422, detail="Upload a PNG, JPEG, or WebP image.")
    return image


@app.post(
    "/articles", status_code=status.HTTP_202_ACCEPTED, response_model=ArticleSubmission,
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/json": {"schema": UrlSubmission.model_json_schema()},
        "multipart/form-data": {"schema": {
            "type": "object", "required": ["image"],
            "properties": {"image": {"type": "string", "format": "binary"}},
        }},
    }}},
)
async def create_article(request: Request, response: Response) -> ArticleSubmission:
    source = await read_submission(request)
    article = await run_in_threadpool(submit_article, request.app.state.engine, source)
    response.headers["Location"] = f"/articles/{article.id}"
    return article


@app.get("/articles/{article_id}", responses={404: {"description": "Article not found"}})
def poll_article(article_id: UUID, request: Request) -> ArticleProgress:
    article = read_article(request.app.state.engine, article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found.")
    return article


@app.get("/health", include_in_schema=False)
def health(request: Request) -> dict[str, str]:
    try:
        with request.app.state.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        raise HTTPException(status_code=503, detail="Database unavailable.") from error
    return {"status": "ok"}
