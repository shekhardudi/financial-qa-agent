"""ConversationRunner: multi-turn state handling — the rubric-critical behavior.

The scripted FunctionModel (conftest.scripted_model) captures every raw
request the model sees, so we can assert that turn 2's request really
contains turn 1's question and answer.
"""

from __future__ import annotations

import asyncio

from src.convfinqa.config import Settings
from src.convfinqa.conversation.runner import ConversationRunner
from src.convfinqa.models.dataset import ConvFinQARecord
from tests.conftest import scripted_model


def make_runner(record: ConvFinQARecord, values: list[float | bool]):
    from src.convfinqa.agent.agent import build_agent

    settings = Settings(model="test", prompt_version="v1")
    agent = build_agent(settings)
    model, captured = scripted_model(values)
    runner = ConversationRunner(record.doc, record.id, settings, agent=agent)
    return runner, agent, model, captured


def test_turn_two_request_carries_turn_one_q_and_a(record: ConvFinQARecord) -> None:
    runner, agent, model, captured = make_runner(record, [206588.0, 25587.0])
    with agent.override(model=model):
        asyncio.run(runner.ask("what is the net cash from operating activities in 2009?"))
        asyncio.run(runner.ask("what is the difference?"))

    assert len(captured) == 2
    turn2_request = repr(captured[1])
    # Turn 1's question AND its structured answer must be in turn 2's context.
    assert "in 2009?" in turn2_request
    assert "206588" in turn2_request
    assert "what is the difference?" in turn2_request


def test_history_grows_and_answers_recorded(record: ConvFinQARecord) -> None:
    runner, agent, model, _ = make_runner(record, [206588.0])
    assert runner.history == []
    with agent.override(model=model):
        answer = asyncio.run(runner.ask("q1"))
    assert answer.value == 206588.0
    assert runner.answers[0].value == 206588.0
    assert len(runner.history) > 0  # request + response persisted for turn 2


def test_trace_kept_per_turn_with_config_stamp(record: ConvFinQARecord) -> None:
    runner, agent, model, _ = make_runner(record, [206588.0])
    with agent.override(model=model):
        asyncio.run(runner.ask("q1"))
    trace = runner.traces[0]
    assert trace.answer.value == 206588.0
    assert trace.model == "test"
    assert trace.prompt_version == "v1"
    assert trace.latency_s is not None


def test_history_property_returns_copy(record: ConvFinQARecord) -> None:
    runner, agent, model, _ = make_runner(record, [1.0])
    with agent.override(model=model):
        asyncio.run(runner.ask("q1"))
    view = runner.history
    view.clear()
    assert len(runner.history) > 0  # internal history untouched
