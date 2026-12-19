from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import pytest
from confluent_kafka import Consumer, KafkaError, KafkaException, Message, TopicPartition
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.api.articles import read_article, submit_article
from app.article_jobs import claim_article, save_failure, save_report
from app.schemas import ArticleReport, Citation, ReportClaim, VerdictCounts, Vote
from app.worker import ArticleEvent, Outcome, handle_message, process_article


URL = "https://example.com/worker-test"


def make_report(url):
    sentence = "The payload landed successfully."
    citation = Citation(evidence_id="E1", url=url, snippet=sentence)
    return ArticleReport(
        url=f"{url}/", published_at=date(2024, 1, 20), article_text=sentence,
        counts=VerdictCounts(total=1, supported=0, refuted=0, unverifiable=1), summary="Test summary.",
        claims=[ReportClaim(
            claim_id=str(uuid4()), claim_text=sentence, source_quote=sentence,
            span_start=0, span_end=len(sentence), verdict="UNVERIFIABLE", confidence=0.33,
            justification="The passes did not agree.", k=3, needs_review=True, review_reason="split",
            votes=[
                Vote(sample_index=0, verdict="SUPPORTED", reasoning="One source", citations=[citation]),
                Vote(sample_index=1, verdict="UNVERIFIABLE", reasoning="Missing evidence"),
                Vote(sample_index=2, verdict=None),
            ], citations=[],
        )],
    )


@pytest.fixture
def article_message():
    event = ArticleEvent(article_id=uuid4(), event_type="article.submitted")
    message = Mock(spec=Message)
    message.error.return_value = None
    message.value.return_value = event.model_dump_json().encode()
    message.topic.return_value = "articles"
    message.partition.return_value = 4
    message.offset.return_value = 15
    return event, message


def test_commits_only_after_processing_succeeds(article_message):
    event, message = article_message
    consumer = Mock(spec=Consumer)
    consumer.commit.return_value = [TopicPartition("articles", 4, 16)]

    def process(article_id):
        assert article_id == event.article_id
        consumer.commit.assert_not_called()
        return Outcome.DONE

    handle_message(consumer, message, process)

    consumer.commit.assert_called_once_with(message=message, asynchronous=False)
    consumer.seek.assert_not_called()


@pytest.mark.parametrize("outcome", [Outcome.RETRY, Outcome.PAUSE])
def test_unfinished_article_keeps_its_offset(article_message, monkeypatch, outcome):
    _, message = article_message
    consumer = Mock(spec=Consumer)
    monkeypatch.setattr("app.worker.time.sleep", Mock())

    handle_message(consumer, message, Mock(return_value=outcome))

    consumer.commit.assert_not_called()
    position = consumer.seek.call_args.args[0]
    assert (position.topic, position.partition, position.offset) == ("articles", 4, 15)
    if outcome is Outcome.PAUSE:
        consumer.pause.assert_called_once_with([position])
    else:
        consumer.pause.assert_not_called()


def test_commit_error_is_reported_to_the_consumer_loop(article_message):
    _, message = article_message
    consumer = Mock(spec=Consumer)
    consumer.commit.return_value = [Mock(error=KafkaError(KafkaError._TIMED_OUT))]

    with pytest.raises(KafkaException):
        handle_message(consumer, message, Mock(return_value=Outcome.DONE))


def test_competing_workers_take_one_lease_and_save_one_report(postgres_engine):
    article = submit_article(postgres_engine, URL)
    running, release = Event(), Event()

    def check(url):
        running.set()
        assert release.wait(5)
        return make_report(url)

    unused = Mock()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(process_article, postgres_engine, article.id, "worker-1", check)
        try:
            assert running.wait(5)
            assert read_article(postgres_engine, article.id).status == "VERIFYING"
            assert process_article(postgres_engine, article.id, "worker-2", unused) is Outcome.RETRY
        finally:
            release.set()
        assert first.result(timeout=5) is Outcome.DONE

    assert process_article(postgres_engine, article.id, "worker-2", unused) is Outcome.DONE
    unused.assert_not_called()
    result = read_article(postgres_engine, article.id)
    assert result.status == "DONE"
    assert result.resolved_url == f"{URL}/"
    assert result.published_at == date(2024, 1, 20)
    assert result.summary == "Test summary."
    claim, = result.claims
    assert claim.review_status == "PENDING"
    assert claim.votes[0].citations[0].snippet == claim.text
    assert claim.votes[2].verdict is None
    with postgres_engine.connect() as connection:
        assert connection.execute(text("SELECT attempt_count, lease_token FROM articles")).one() == (1, None)


def test_expired_lease_cannot_finish_or_fail_article(postgres_engine):
    article_id = submit_article(postgres_engine, URL).id
    first = claim_article(postgres_engine, article_id, "same-worker")
    with postgres_engine.begin() as connection:
        connection.execute(text("UPDATE articles SET lease_until = now() - INTERVAL '1 second'"))
    second = claim_article(postgres_engine, article_id, "same-worker")

    assert first.token != second.token
    assert not save_report(postgres_engine, first, make_report(URL))
    assert not save_failure(postgres_engine, first, "stale")
    assert save_report(postgres_engine, second, make_report(URL))


def test_report_insert_failure_rolls_back_status_and_results(postgres_engine):
    article_id = submit_article(postgres_engine, URL).id
    lease = claim_article(postgres_engine, article_id, "worker-1")
    with postgres_engine.begin() as connection:
        connection.execute(text("ALTER TABLE reports ADD CHECK (summary <> 'Test summary.')"))

    with pytest.raises(IntegrityError):
        save_report(postgres_engine, lease, make_report(URL))

    result = read_article(postgres_engine, article_id)
    assert (result.status, result.claims, result.summary) == ("VERIFYING", [], None)


def test_pipeline_failure_is_saved_and_image_remains_queued(postgres_engine):
    article = submit_article(postgres_engine, URL)
    image = submit_article(postgres_engine, b"test image bytes")
    check = Mock(side_effect=ValueError("Source unavailable"))

    assert process_article(postgres_engine, article.id, "worker-1", check) is Outcome.PAUSE
    assert process_article(postgres_engine, image.id, "worker-1", check) is Outcome.PAUSE
    check.assert_called_once_with(URL)
    assert read_article(postgres_engine, article.id).status == "FAILED"
    assert read_article(postgres_engine, image.id).status == "QUEUED"
