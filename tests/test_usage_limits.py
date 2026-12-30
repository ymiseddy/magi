# pyright: reportPrivateUsage=false
"""Tests for configurable Pydantic AI usage limits."""

from __future__ import annotations

import asyncio
import os
import unittest
from contextlib import redirect_stderr
from io import StringIO
from typing import Any, cast
from unittest.mock import patch

from pydantic_ai import Agent, ModelMessage
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits

from magi.ioc import _resolve_usage_limits
from magi.io import OTYPE_ERROR, ReaderWriter
from magi.repl import MagiRepl
from magi.session import NoOpSessionManager


class _StopRun(Exception):
    pass


class _RecordingAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, Any]]] = []

    def run_stream_events(self, *args: object, **kwargs: Any) -> object:
        self.calls.append((args, kwargs))
        raise _StopRun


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
    async def __aenter__(self) -> "_FailingEventStream":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    def __aiter__(self) -> "_FailingEventStream":
        return self

    async def __anext__(self) -> object:
        raise UsageLimitExceeded(
            "The next request would exceed the request_limit of 2"
        )


class _LimitReachedAgent:
    def __init__(self) -> None:
        self.calls = 0

    async def __aenter__(self) -> "_LimitReachedAgent":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    def run_stream_events(self, *args: object, **kwargs: Any) -> _FailingEventStream:
        self.calls += 1
        return _FailingEventStream()


class ResolveUsageLimitsTests(unittest.TestCase):
    def test_omitted_uses_pydantic_default(self) -> None:
        self.assertIsNone(_resolve_usage_limits({}))

    def test_positive_integer_overrides_request_limit(self) -> None:
        limits = _resolve_usage_limits({"request_limit": 200})
        self.assertIsNotNone(limits)
        assert limits is not None
        self.assertEqual(limits.request_limit, 200)

    def test_null_disables_request_limit(self) -> None:
        limits = _resolve_usage_limits({"request_limit": None})
        self.assertIsNotNone(limits)
        assert limits is not None
        self.assertIsNone(limits.request_limit)

    def test_invalid_values_warn_and_use_default(self) -> None:
        for value in (0, -1, True, "200"):
            with self.subTest(value=value):
                stderr = StringIO()
                with redirect_stderr(stderr):
                    limits = _resolve_usage_limits({"request_limit": value})
                self.assertIsNone(limits)
                self.assertIn("request_limit", stderr.getvalue())


class ReplUsageLimitsTests(unittest.TestCase):
    def test_usage_limits_are_passed_to_agent_runs(self) -> None:
        agent = _RecordingAgent()
        limits = UsageLimits(request_limit=120)
        repl = MagiRepl(
            agent=cast(Agent[None], cast(object, agent)),
            io=ReaderWriter.non_interactive(),
            session_manager=NoOpSessionManager(),
            usage_limits=limits,
        )

        with self.assertRaises(_StopRun):
            asyncio.run(repl._run_prompt("hello", []))

        self.assertEqual(len(agent.calls), 1)
        _args, kwargs = agent.calls[0]
        self.assertIs(kwargs["usage_limits"], limits)


class ReplUsageLimitHandlingTests(unittest.TestCase):
    def test_usage_limit_is_reported_and_preserves_history(self) -> None:
        io = _RecordingIO()
        agent = _LimitReachedAgent()
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="earlier")])
        ]
        repl = MagiRepl(
            agent=cast(Agent[None], cast(object, agent)),
            io=cast(ReaderWriter, cast(object, io)),
            session_manager=NoOpSessionManager(),
            usage_limits=UsageLimits(request_limit=2),
        )

        result = asyncio.run(repl._run_prompt("hello", history))

        self.assertEqual(agent.calls, 1)
        self.assertEqual(result, history)
        errors = [text for otype, text in io.outputs if otype == OTYPE_ERROR]
        self.assertEqual(len(errors), 1)
        self.assertIn("request_limit of 2", errors[0])
        self.assertIn("Progress so far was preserved", errors[0])
        self.assertIn("magi.yaml", errors[0])

    def test_real_agent_usage_limit_keeps_captured_messages(self) -> None:
        io = _RecordingIO()
        repl = MagiRepl(
            agent=Agent(TestModel(), output_type=str),
            io=cast(ReaderWriter, cast(object, io)),
            session_manager=NoOpSessionManager(),
            usage_limits=UsageLimits(request_limit=0),
        )

        with patch.dict(os.environ, {"PYDANTIC_AI_NO_BANNER": "1"}):
            result = asyncio.run(repl._run_prompt("hello", []))

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], ModelRequest)
        errors = [text for otype, text in io.outputs if otype == OTYPE_ERROR]
        self.assertEqual(len(errors), 1)
        self.assertIn("request_limit of 0", errors[0])

    def test_interactive_session_continues_after_usage_limit(self) -> None:
        io = _RecordingIO(["first", "second", None])
        agent = _LimitReachedAgent()
        repl = MagiRepl(
            agent=cast(Agent[None], cast(object, agent)),
            io=cast(ReaderWriter, cast(object, io)),
            session_manager=NoOpSessionManager(),
            usage_limits=UsageLimits(request_limit=2),
        )

        asyncio.run(repl.run_interactive())

        self.assertEqual(agent.calls, 2)
        errors = [text for otype, text in io.outputs if otype == OTYPE_ERROR]
        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    _ = unittest.main()
