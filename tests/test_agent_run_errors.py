# pyright: reportPrivateUsage=false
"""Tests for recoverable Pydantic AI agent-run errors in the REPL."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any, cast

from pydantic_ai import Agent, ModelMessage
from pydantic_ai.exceptions import AgentRunError, ToolRetriesExceeded
from pydantic_ai.messages import ModelRequest, UserPromptPart

from magi.io import OTYPE_ERROR, ReaderWriter
from magi.repl import MagiRepl
from magi.session import NoOpSessionManager


class _RecordingIO:
    def __init__(self, prompts: list[str | None] | None = None) -> None:
        self.outputs: list[tuple[str, str]] = []
        self._prompts = iter(prompts or [])

    def read(self) -> str | None:
        return next(self._prompts, None)

    def readapproval(self) -> bool:
        return False

    def write(self, otype: str, data: str) -> None:
        self.outputs.append((otype, data))

    def writeln(self, otype: str, data: str) -> None:
        self.outputs.append((otype, data + "\n"))

    def endresult(self) -> None:
        pass


class _FailingEventStream:
    def __init__(self, error: AgentRunError) -> None:
        self._error = error

    async def __aenter__(self) -> "_FailingEventStream":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    def __aiter__(self) -> "_FailingEventStream":
        return self

    async def __anext__(self) -> object:
        raise self._error


class _FailingAgent:
    def __init__(self, error: AgentRunError) -> None:
        self._error = error
        self.calls = 0

    async def __aenter__(self) -> "_FailingAgent":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    def run_stream_events(
        self, *args: object, **kwargs: Any
    ) -> _FailingEventStream:
        self.calls += 1
        return _FailingEventStream(self._error)


class AgentRunErrorHandlingTests(unittest.TestCase):
    def _tool_retry_error(self) -> ToolRetriesExceeded:
        return ToolRetriesExceeded(
            "Tool 'gridcraft_screenshot' exceeded max retries count of 1.",
            tool_name="gridcraft_screenshot",
            max_retries=1,
            last_cause="model_retry",
        )

    def _make_repl(
        self, agent: _FailingAgent, io: _RecordingIO
    ) -> MagiRepl:
        return MagiRepl(
            agent=cast(Agent[None], cast(object, agent)),
            io=cast(ReaderWriter, cast(object, io)),
            session_manager=NoOpSessionManager(),
        )

    def test_tool_retries_exceeded_is_reported_and_preserves_history(self) -> None:
        io = _RecordingIO()
        agent = _FailingAgent(self._tool_retry_error())
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="earlier")])
        ]

        result = asyncio.run(self._make_repl(agent, io)._run_prompt("hello", history))

        self.assertEqual(agent.calls, 1)
        self.assertEqual(result, history)
        errors = [text for otype, text in io.outputs if otype == OTYPE_ERROR]
        self.assertEqual(len(errors), 1)
        self.assertIn("gridcraft_screenshot", errors[0])
        self.assertIn("Progress so far was preserved", errors[0])
        self.assertIn("Check the tool error", errors[0])

    def test_interactive_session_continues_after_tool_error(self) -> None:
        io = _RecordingIO(["first", "second", None])
        agent = _FailingAgent(self._tool_retry_error())

        asyncio.run(self._make_repl(agent, io).run_interactive())

        self.assertEqual(agent.calls, 2)
        errors = [text for otype, text in io.outputs if otype == OTYPE_ERROR]
        self.assertEqual(len(errors), 2)

    def test_other_agent_run_errors_are_recoverable(self) -> None:
        io = _RecordingIO()
        agent = _FailingAgent(AgentRunError("The model request failed."))

        result = asyncio.run(self._make_repl(agent, io)._run_prompt("hello", []))

        self.assertEqual(result, [])
        errors = [text for otype, text in io.outputs if otype == OTYPE_ERROR]
        self.assertEqual(len(errors), 1)
        self.assertIn("The model request failed.", errors[0])
        self.assertIn("Resolve the error", errors[0])


if __name__ == "__main__":
    _ = unittest.main()
