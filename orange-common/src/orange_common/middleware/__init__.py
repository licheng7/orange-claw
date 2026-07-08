"""Shared middleware helpers for Orange services."""

from orange_common.middleware.kafka_completion import (
    KafkaAgentCompletionMiddleware,
    KafkaCompletionPublisher,
)

__all__ = [
    "KafkaAgentCompletionMiddleware",
    "KafkaCompletionPublisher",
]
