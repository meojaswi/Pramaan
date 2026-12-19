"""Publish pending PostgreSQL outbox events to Kafka."""

import json
import logging
import os
import signal
import time

from confluent_kafka import KafkaException, Producer
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError

from app.database import database_url


log = logging.getLogger(__name__)
ARTICLES_TOPIC = "articles"
DELIVERY_TIMEOUT_SECONDS = 5
POLL_INTERVAL_SECONDS = 1


class DeliveryError(RuntimeError):
    pass


def publish(producer: Producer, article_hash: str, event: dict) -> None:
    delivery = []
    producer.produce(
        ARTICLES_TOPIC,
        key=article_hash.encode("ascii"),
        value=json.dumps(event, ensure_ascii=False).encode("utf-8"),
        on_delivery=lambda error, _message: delivery.append(error),
    )
    producer.flush(DELIVERY_TIMEOUT_SECONDS + 1)
    if not delivery:
        raise DeliveryError(f"No Kafka acknowledgment for event {event['event_id']}")
    if delivery[0] is not None:
        raise DeliveryError(f"Kafka delivery failed for event {event['event_id']}: {delivery[0]}")


def publish_next(engine: Engine, producer: Producer) -> bool:
    with engine.begin() as connection:
        row = connection.execute(text("""
            SELECT outbox.id, outbox.article_id, outbox.event_type, outbox.payload, articles.article_hash
            FROM outbox
            JOIN articles ON articles.id = outbox.article_id
            WHERE outbox.published_at IS NULL AND outbox.available_at <= now()
            ORDER BY outbox.available_at, outbox.id
            LIMIT 1
            FOR UPDATE OF outbox SKIP LOCKED
        """)).mappings().one_or_none()
        if row is None:
            return False

        event = {
            "event_id": str(row["id"]),
            "event_type": row["event_type"],
            "article_id": str(row["article_id"]),
            "article_hash": row["article_hash"],
            "payload": row["payload"],
        }
        publish(producer, row["article_hash"], event)
        # A crash before this transaction commits leaves the event pending for replay.
        connection.execute(text("""
            UPDATE outbox SET published_at = clock_timestamp() WHERE id = :id
        """), {"id": row["id"]})

    log.info("Published event %s for article %s", event["event_id"], event["article_id"])
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    url = database_url()
    brokers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
    producer = Producer({
        "bootstrap.servers": brokers,
        "client.id": "pramaan-relay",
        "enable.idempotence": True,
        "acks": "all",
        "delivery.timeout.ms": DELIVERY_TIMEOUT_SECONDS * 1000,
        "partitioner": "murmur2_random",
    })
    engine = create_engine(url, pool_pre_ping=True)
    stopping = False

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        log.info("Waiting for outbox events for topic %s", ARTICLES_TOPIC)
        while not stopping:
            try:
                if publish_next(engine, producer):
                    continue
            except (DeliveryError, KafkaException, BufferError, OperationalError) as error:
                log.warning("Outbox event still pending, will retry: %s", error)
            time.sleep(POLL_INTERVAL_SECONDS)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
