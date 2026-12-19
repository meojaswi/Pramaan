import json
from unittest.mock import Mock

import pytest
from confluent_kafka import KafkaError, Producer

from app.relay import DeliveryError, publish


def test_publishes_event_with_article_hash_as_key():
    producer = Mock(spec=Producer)
    producer.flush.side_effect = lambda _: producer.produce.call_args.kwargs["on_delivery"](None, None)
    event = {"event_id": "event-1", "article_id": "article-1", "event_type": "article.submitted"}

    publish(producer, "a" * 64, event)

    message = producer.produce.call_args
    assert message.args == ("articles",)
    assert message.kwargs["key"] == b"a" * 64
    assert json.loads(message.kwargs["value"]) == event


def test_failed_delivery_raises_even_when_kafka_buffer_is_empty():
    producer = Mock(spec=Producer)

    def flush(_timeout):
        callback = producer.produce.call_args.kwargs["on_delivery"]
        callback(KafkaError(KafkaError._MSG_TIMED_OUT), None)
        return 0

    producer.flush.side_effect = flush
    with pytest.raises(DeliveryError, match="event-1"):
        publish(producer, "a" * 64, {"event_id": "event-1"})


def test_missing_delivery_callback_raises():
    producer = Mock(spec=Producer)
    producer.flush.return_value = 1

    with pytest.raises(DeliveryError, match="No Kafka acknowledgment"):
        publish(producer, "a" * 64, {"event_id": "event-1"})
