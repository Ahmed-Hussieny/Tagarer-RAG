"""PERF-QUEUE-001: bounded LLM concurrency gate."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from app.core import llm


@pytest.fixture
def small_gate(monkeypatch):
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(llm, "_gate", gate)
    monkeypatch.setattr(llm, "settings", SimpleNamespace(LLM_QUEUE_TIMEOUT_SECONDS=0.05))
    return gate


def test_raises_llm_busy_when_saturated(small_gate):
    small_gate.acquire()  # occupy the only slot
    with pytest.raises(llm.LLMBusyError):
        with llm._llm_slot():
            pass
    small_gate.release()


def test_slot_released_on_exception(small_gate):
    with pytest.raises(ValueError):
        with llm._llm_slot():
            raise ValueError("boom")
    # Slot must be free again: a non-blocking acquire succeeds.
    assert small_gate.acquire(blocking=False)
    small_gate.release()


def test_gated_decorator_releases_on_failure(small_gate):
    @llm._gated
    def fail():
        raise RuntimeError("upstream down")

    with pytest.raises(RuntimeError):
        fail()
    assert small_gate.acquire(blocking=False)
    small_gate.release()


def test_llm_busy_is_runtime_error():
    assert issubclass(llm.LLMBusyError, RuntimeError)
