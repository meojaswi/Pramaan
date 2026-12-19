"""Check one Kafka article at a time and commit completed work."""

import logging
import os
import signal
import socket
import time
from collections.abc import Callable
from enum import Enum, auto
from typing import Literal
from uuid import UUID, uuid4

from confluent_kafka import Consumer, KafkaException, Message, TopicPartition
from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine, create_engine

from app.article_jobs import LEASE_MINUTES, claim_article, get_article_state, save_failure, save_report
from app.database import database_url
from app.relay import ARTICLES_TOPIC
from app.schemas import ArticleReport


log = logging.getLogger(__name__)


class ArticleEvent(BaseModel):
    article_id: UUID
    event_type: Literal["article.submitted"]


class Outcome(Enum):
    DONE = auto()
    RETRY = auto()
    PAUSE = auto()


def process_article(
    engine: Engine, article_id: UUID, worker_id: str, check: Callable[[str], ArticleReport],
) -> Outcome:
    lease = claim_article(engine, article_id, worker_id)
    if lease is None:
        state = get_article_state(engine, article_id)
        if state is None:
            log.error("Article %s is missing from PostgreSQL", article_id)
            return Outcome.PAUSE
        status, has_url = state
        if status == "DONE":
            return Outcome.DONE
        if not has_url:
            log.warning("Article %s is waiting for image processing support", article_id)
            return Outcome.PAUSE
        return Outcome.RETRY

    log.info("Worker %s claimed article %s", worker_id, article_id)
    try:
        report = check(lease.source_url)
    except Exception as error:
        if not save_failure(engine, lease, type(error).__name__):
            return Outcome.RETRY
        log.error("Article %s failed (%s)", article_id, type(error).__name__)
        return Outcome.PAUSE

    if not save_report(engine, lease, report):
        log.warning("Worker %s lost the lease for article %s", worker_id, article_id)
        return Outcome.RETRY

    log.info("Worker %s completed article %s", worker_id, article_id)
    return Outcome.DONE


def handle_message(
    consumer: Consumer, message: Message, process: Callable[[UUID], Outcome],
) -> None:
    if error := message.error():
        if error.fatal():
            raise KafkaException(error)
        log.warning("Kafka poll error: %s", error)
        return

    try:
        event = ArticleEvent.model_validate_json(message.value())
    except ValidationError:
        log.error("Invalid article event on partition %s at offset %s", message.partition(), message.offset())
        outcome = Outcome.PAUSE
    else:
        outcome = process(event.article_id)

    if outcome is Outcome.DONE:
        committed = consumer.commit(message=message, asynchronous=False)
        for partition in committed:
            if partition.error is not None:
                raise KafkaException(partition.error)
        return

    # Later commits are cumulative, so keep this uncompleted record in front of newer ones.
    position = TopicPartition(message.topic(), message.partition(), message.offset())
    consumer.seek(position)
    if outcome is Outcome.PAUSE:
        consumer.pause([position])
        log.warning("Paused partition %s at uncommitted offset %s", position.partition, position.offset)
    else:
        time.sleep(1)


def main() -> None:
    from app.check import check_article

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    url = database_url()
    worker_id = f"{socket.gethostname()}-{uuid4().hex[:8]}"
    group = os.environ.get("KAFKA_WORKER_GROUP_ID", "pramaan-workers")
    consumer = Consumer({
        "bootstrap.servers": os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092"),
        "client.id": worker_id,
        "group.id": group,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
        "max.poll.interval.ms": LEASE_MINUTES * 60 * 1000,
    })
    engine = create_engine(url, pool_pre_ping=True)
    stopping = False

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    def process(article_id: UUID) -> Outcome:
        return process_article(engine, article_id, worker_id, check_article)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        consumer.subscribe([ARTICLES_TOPIC])
        log.info("Worker %s subscribed to %s in group %s", worker_id, ARTICLES_TOPIC, group)
        while not stopping:
            message = consumer.poll(1)  # Confluent delivers one record per poll.
            if message is not None and not stopping:
                handle_message(consumer, message, process)
    finally:
        consumer.close()
        engine.dispose()


if __name__ == "__main__":
    main()
