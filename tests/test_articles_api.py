from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from pydantic import HttpUrl
from sqlalchemy import text

from app.api.main import MAX_IMAGE_BYTES, app, canonicalize_url


PNG = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jX1sAAAAASUVORK5CYII=")


def test_canonical_url_keeps_content_parameters():
    url = HttpUrl("HTTPS://Example.COM:443/news?edition=2&UTM_medium=email&k=a%20b&k=c+z#quote")
    assert canonicalize_url(url) == "https://example.com/news?edition=2&k=a%20b&k=c+z"


def test_rejects_invalid_or_oversized_submissions_without_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://unused@localhost/unused")
    with TestClient(app) as client:
        assert client.post("/articles", json={"url": "ftp://example.com/news"}).status_code == 422
        assert client.post("/articles", json={"url": "https://user:pass@example.com"}).status_code == 422
        assert client.post("/articles", content="not a submission").status_code == 415
        assert client.post("/articles", files={"image": ("bad.png", b"text")}).status_code == 422
        assert client.post("/articles", files={"image": ("big.png", PNG + b"x" * MAX_IMAGE_BYTES)}).status_code == 413


def test_concurrent_submissions_share_an_id_and_one_outbox_event(postgres_engine):
    urls = [
        "https://example.com/news?edition=2",
        "https://EXAMPLE.com:443/news?utm_source=chat&edition=2#section",
    ]
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=4) as workers:
        responses = list(workers.map(lambda url: client.post("/articles", json={"url": url}), urls * 2))
        assert all(response.status_code == 202 for response in responses)
        ids = {response.json()["id"] for response in responses}
        assert len(ids) == 1
        article_id = ids.pop()
        assert {response.headers["location"] for response in responses} == {f"/articles/{article_id}"}
        assert client.get(f"/articles/{article_id}").json()["status"] == "QUEUED"

    with postgres_engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM articles")).scalar_one() == 1
        event = connection.execute(text("SELECT article_id, event_type, payload FROM outbox")).one()
        assert str(event.article_id) == event.payload["article_id"] == article_id
        assert event.event_type == "article.submitted"


def test_outbox_failure_rolls_back_article(postgres_engine):
    with postgres_engine.begin() as connection:
        connection.execute(text("ALTER TABLE outbox ADD CHECK (event_type <> 'article.submitted')"))

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/articles", json={"url": "https://example.com/news"}).status_code == 500

    with postgres_engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM articles")).scalar_one() == 0


def test_upload_and_poll_saved_progress(postgres_engine):
    with TestClient(app) as client:
        upload = client.post("/articles", files={"image": ("screen.png", PNG, "image/png")})
        repeat = client.post("/articles", files={"image": ("renamed.png", PNG, "image/png")})
        assert upload.status_code == repeat.status_code == 202
        assert upload.json() == repeat.json()
        article_id = UUID(upload.json()["id"])
        location = upload.headers["location"]
        with postgres_engine.begin() as connection:
            saved_image = connection.execute(text("SELECT image_bytes FROM articles")).scalar_one()
            assert saved_image == PNG
            assert connection.execute(text("SELECT count(*) FROM outbox")).scalar_one() == 1
            connection.execute(text("UPDATE articles SET status = 'VERIFYING'"))
            claim_id = connection.execute(text("""
                INSERT INTO claims (article_id, position, text, source_quote)
                VALUES (:article_id, 0, 'A fact', 'A fact') RETURNING id
            """), {"article_id": article_id}).scalar_one()
            connection.execute(text("""
                INSERT INTO samples (claim_id, sample_index, status, verdict, reasoning)
                VALUES (:claim_id, 0, 'COMPLETED', 'SUPPORTED', 'Evidence found.')
            """), {"claim_id": claim_id})

        partial = client.get(location).json()
        assert partial["status"] == "VERIFYING"
        assert partial["claims"][0]["verdict"] is None
        assert partial["claims"][0]["votes"][0]["verdict"] == "SUPPORTED"
        assert partial["summary"] is None
        assert "image_bytes" not in partial

        with postgres_engine.begin() as connection:
            connection.execute(text("UPDATE articles SET status = 'DONE'"))
            connection.execute(text("INSERT INTO reports VALUES (:id, 'Summary', now())"), {"id": article_id})
            connection.execute(text("""
                INSERT INTO verdicts (claim_id, verdict, confidence, justification, k)
                VALUES (:claim_id, 'SUPPORTED', 1.0, 'Evidence found.', 2)
            """), {"claim_id": claim_id})

        done = client.get(location).json()
        assert done["status"] == "DONE"
        assert done["claims"][0]["verdict"] == "SUPPORTED"
        assert done["summary"] == "Summary"
        assert client.get(f"/articles/{uuid4()}").status_code == 404
