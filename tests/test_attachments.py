# pyright: reportPrivateUsage=false
"""Tests for CLI and interactive prompt attachments."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from pydantic_ai import Agent, AgentRunResult, AgentRunResultEvent, DeferredToolRequests, ModelMessage
from pydantic_ai.messages import BinaryContent, ModelRequest, TextContent, UserPromptPart

from magi.arguments import CommandArguments
from magi.ioc import Dependencies
from magi.io import OTYPE_ERROR, OTYPE_PROMPT, ReaderWriter
from magi.repl import MagiRepl
from magi.session import FileSessionManager, NoOpSessionManager


class _StopRun(Exception):
    pass


class _RecordingIO:
    def __init__(self) -> None:
        self.outputs: list[tuple[str, str]] = []

    def read(self) -> str | None:
        return None

    def readapproval(self) -> bool:
        return True

    def write(self, otype: str, data: str) -> None:
        self.outputs.append((otype, data))

    def writeln(self, otype: str, data: str) -> None:
        self.outputs.append((otype, data + "\n"))

    def endresult(self) -> None:
        pass

    def messages(self, otype: str) -> list[str]:
        return [text for kind, text in self.outputs if kind == otype]


class _RecordingAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, Any]]] = []

    def run_stream_events(self, *args: object, **kwargs: Any) -> object:
        self.calls.append((args, kwargs))
        raise _StopRun


class _ScriptedEventStream:
    def __init__(self, events: list[object]) -> None:
        self._events = iter(events)

    async def __aenter__(self) -> "_ScriptedEventStream":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    def __aiter__(self) -> "_ScriptedEventStream":
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._events)
        except StopIteration:
            raise StopAsyncIteration


class _ScriptedAgent:
    def __init__(self, streams: list[list[object]]) -> None:
        self._streams = list(streams)
        self.calls: list[tuple[tuple[object, ...], dict[str, Any]]] = []

    def run_stream_events(self, *args: object, **kwargs: Any) -> _ScriptedEventStream:
        self.calls.append((args, kwargs))
        return _ScriptedEventStream(self._streams.pop(0))


def _make_repl(
    agent: object,
    io: _RecordingIO,
    *,
    initial_attachments: list[Path] | None = None,
) -> MagiRepl:
    return MagiRepl(
        agent=cast(Agent[None], cast(object, agent)),
        io=cast(ReaderWriter, cast(object, io)),
        session_manager=NoOpSessionManager(),
        initial_attachments=initial_attachments,
    )


class AttachmentCommandLineTests(unittest.TestCase):
    def test_attach_is_repeatable(self) -> None:
        args = CommandArguments(
            ["--attach", "first.txt", "--attach", "second.png", "-q", "hello"]
        )

        self.assertEqual(args.attach, ["first.txt", "second.png"])
        self.assertEqual(args.query, "hello")

    def test_dependencies_pass_cli_attachments_to_repl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.txt"
            _ = path.write_text("notes", encoding="utf-8")
            args = CommandArguments(["--attach", str(path), "-q", "hello"])
            dependencies = Dependencies({}, args, isatty=False)
            dependencies._agent = cast(
                Agent[None], cast(object, _RecordingAgent())
            )

            repl = dependencies.magi_session

        self.assertEqual(len(repl._pending_attachments), 1)
        attachment = repl._pending_attachments[0]
        self.assertIsInstance(attachment, TextContent)
        assert isinstance(attachment, TextContent)
        self.assertIn("notes", attachment.content)


class AttachmentLoadingTests(unittest.TestCase):
    def test_text_file_is_inlined_with_path_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            _ = path.write_text("print('hello')\n", encoding="utf-8")
            agent = _RecordingAgent()
            io = _RecordingIO()
            repl = _make_repl(agent, io, initial_attachments=[path])

            with self.assertRaises(_StopRun):
                asyncio.run(repl._run_prompt("Explain this file", []))

        args, _kwargs = agent.calls[0]
        user_prompt = cast(list[object], args[0])
        self.assertEqual(user_prompt[0], "Explain this file")
        attachment = user_prompt[1]
        self.assertIsInstance(attachment, TextContent)
        assert isinstance(attachment, TextContent)
        self.assertIn(f"Attached file: {path}", attachment.content)
        self.assertIn("print('hello')", attachment.content)

    def test_image_and_pdf_use_binary_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            png_path = root / "screenshot.png"
            pdf_path = root / "document.pdf"
            png_data = b"\x89PNG\r\n\x1a\nfake-png-data"
            pdf_data = b"%PDF-1.7\nASCII-looking PDF bytes"
            _ = png_path.write_bytes(png_data)
            _ = pdf_path.write_bytes(pdf_data)
            agent = _RecordingAgent()
            repl = _make_repl(agent, _RecordingIO(), initial_attachments=[png_path, pdf_path])

            with self.assertRaises(_StopRun):
                asyncio.run(repl._run_prompt("Review these", []))

        args, _kwargs = agent.calls[0]
        user_prompt = cast(list[object], args[0])
        self.assertEqual(len(user_prompt), 3)

        png = user_prompt[1]
        self.assertIsInstance(png, BinaryContent)
        assert isinstance(png, BinaryContent)
        self.assertEqual(png.media_type, "image/png")
        self.assertEqual(png.data, png_data)

        pdf = user_prompt[2]
        self.assertIsInstance(pdf, BinaryContent)
        assert isinstance(pdf, BinaryContent)
        self.assertEqual(pdf.media_type, "application/pdf")
        self.assertEqual(pdf.data, pdf_data)

    def test_unknown_binary_file_falls_back_to_octet_stream(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.unknown"
            data = b"\xff\x00\xfe\x01"
            _ = path.write_bytes(data)
            agent = _RecordingAgent()
            repl = _make_repl(agent, _RecordingIO(), initial_attachments=[path])

            with self.assertRaises(_StopRun):
                asyncio.run(repl._run_prompt("Inspect this", []))

        args, _kwargs = agent.calls[0]
        attachment = cast(list[object], args[0])[1]
        self.assertIsInstance(attachment, BinaryContent)
        assert isinstance(attachment, BinaryContent)
        self.assertEqual(attachment.media_type, "application/octet-stream")
        self.assertEqual(attachment.data, data)

    def test_missing_initial_attachment_reports_error_without_aborting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.txt"
            agent = _RecordingAgent()
            io = _RecordingIO()
            repl = _make_repl(agent, io, initial_attachments=[missing])

            with self.assertRaises(_StopRun):
                asyncio.run(repl._run_prompt("Continue", []))

        self.assertEqual(agent.calls[0][0][0], "Continue")
        errors = io.messages(OTYPE_ERROR)
        self.assertEqual(len(errors), 1)
        self.assertIn("file not found", errors[0])

    def test_binary_content_round_trips_through_session_storage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text_path = root / "notes.txt"
            png_path = root / "image.png"
            _ = text_path.write_text("notes", encoding="utf-8")
            _ = png_path.write_bytes(b"\x89PNG\r\n\x1a\nimage")
            repl = _make_repl(
                _RecordingAgent(),
                _RecordingIO(),
                initial_attachments=[text_path, png_path],
            )
            attachments = repl._take_pending_attachments()
            history: list[ModelMessage] = [
                ModelRequest(
                    parts=[
                        UserPromptPart(content=["look", *attachments]),
                    ]
                )
            ]
            manager = FileSessionManager("attachments")

            previous = Path.cwd()
            try:
                os.chdir(root)
                manager.save(history)
                loaded = manager.load()
            finally:
                os.chdir(previous)

        message = loaded[0]
        self.assertIsInstance(message, ModelRequest)
        assert isinstance(message, ModelRequest)
        part = message.parts[0]
        self.assertIsInstance(part, UserPromptPart)
        assert isinstance(part, UserPromptPart)
        content = part.content
        assert isinstance(content, list)
        self.assertIsInstance(content[1], TextContent)
        self.assertIsInstance(content[2], BinaryContent)
        assert isinstance(content[2], BinaryContent)
        self.assertEqual(content[2].data, b"\x89PNG\r\n\x1a\nimage")


class AttachSlashCommandTests(unittest.TestCase):
    def test_attach_is_listed_in_help(self) -> None:
        io = _RecordingIO()
        repl = _make_repl(_RecordingAgent(), io)

        _ = asyncio.run(repl._run_prompt("/help", []))

        self.assertIn("/attach", "".join(io.messages(OTYPE_PROMPT)))

    def test_attach_queues_file_for_next_prompt_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.txt"
            _ = path.write_text("important notes", encoding="utf-8")
            agent = _RecordingAgent()
            io = _RecordingIO()
            repl = _make_repl(agent, io)

            result = asyncio.run(repl._run_prompt(f"/attach {path}", []))
            self.assertEqual(result, [])
            self.assertEqual(agent.calls, [])

            with self.assertRaises(_StopRun):
                asyncio.run(repl._run_prompt("first prompt", []))
            with self.assertRaises(_StopRun):
                asyncio.run(repl._run_prompt("second prompt", []))

        first_prompt = cast(list[object], agent.calls[0][0][0])
        self.assertEqual(first_prompt[0], "first prompt")
        self.assertIsInstance(first_prompt[1], TextContent)
        self.assertEqual(agent.calls[1][0][0], "second prompt")
        self.assertTrue(io.messages(OTYPE_PROMPT))

    def test_attach_without_path_reports_usage(self) -> None:
        io = _RecordingIO()
        repl = _make_repl(_RecordingAgent(), io)

        asyncio.run(repl._run_prompt("/attach", []))

        errors = io.messages(OTYPE_ERROR)
        self.assertEqual(len(errors), 1)
        self.assertIn("/attach PATH", errors[0])

    def test_attach_missing_file_reports_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.txt"
            io = _RecordingIO()
            repl = _make_repl(_RecordingAgent(), io)

            asyncio.run(repl._run_prompt(f"/attach {missing}", []))

        errors = io.messages(OTYPE_ERROR)
        self.assertEqual(len(errors), 1)
        self.assertIn("file not found", errors[0])


class AttachmentContinuationTests(unittest.TestCase):
    def test_attachments_are_not_resent_on_deferred_tool_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.txt"
            _ = path.write_text("context", encoding="utf-8")
            agent = _ScriptedAgent(
                [
                    [AgentRunResultEvent(result=AgentRunResult(DeferredToolRequests()))],
                    [AgentRunResultEvent(result=AgentRunResult("done"))],
                ]
            )
            repl = _make_repl(
                agent,
                _RecordingIO(),
                initial_attachments=[path],
            )

            result = asyncio.run(repl._run_prompt("do the work", []))

        self.assertEqual(result, [])
        first_prompt = cast(list[object], agent.calls[0][0][0])
        self.assertEqual(first_prompt[0], "do the work")
        self.assertIsInstance(first_prompt[1], TextContent)
        self.assertIsNone(agent.calls[1][0][0])


if __name__ == "__main__":
    _ = unittest.main()
