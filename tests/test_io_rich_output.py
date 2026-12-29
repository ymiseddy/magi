"""Tests for the Rich terminal outputter's streaming behavior.

The outputter used to redraw all accumulated Markdown through ``rich.live``
after every streamed delta.  Once a response grew taller than the terminal that
meant clearing and repainting the whole viewport on every token, which caused
visible flicker.  These tests use a short terminal height and a long stream to
assert that output is append-only: no cursor-up or erase-line control sequences
are ever emitted, while completed Markdown blocks still appear as they arrive.
"""

from __future__ import annotations

import io
import re
import unittest
from contextlib import redirect_stderr

from rich.console import Console

from magi.io import OTYPE_PROMPT, OTYPE_RESULT, OTYPE_THINKING, RichConsoleOutputter

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _make_console(buffer: io.StringIO) -> Console:
    return Console(
        file=buffer,
        force_terminal=True,
        width=100,
        height=8,
        color_system="standard",
    )


def _plain_text(output: str) -> str:
    return _ANSI_ESCAPE.sub("", output)


class RichConsoleOutputterTests(unittest.TestCase):
    def test_long_stream_never_rewrites_previous_lines(self) -> None:
        buffer = io.StringIO()
        outputter = RichConsoleOutputter(console=_make_console(buffer))

        for index in range(40):
            outputter.write(
                OTYPE_RESULT,
                f"Paragraph {index}: {'content ' * 8}\n\n",
            )
        outputter.endresult()

        raw = buffer.getvalue()
        self.assertNotIn("\x1b[1A", raw)
        self.assertNotIn("\x1b[2K", raw)

        plain = _plain_text(raw)
        for index in range(40):
            self.assertIn(f"Paragraph {index}:", plain)

    def test_completed_blocks_stream_while_partial_block_is_flushed_at_end(self) -> None:
        buffer = io.StringIO()
        outputter = RichConsoleOutputter(console=_make_console(buffer))

        outputter.write(OTYPE_RESULT, "First paragraph\n\n")
        self.assertIn("First paragraph", _plain_text(buffer.getvalue()))

        outputter.write(OTYPE_RESULT, "Second paragraph")
        self.assertNotIn("Second paragraph", _plain_text(buffer.getvalue()))

        outputter.endresult()
        self.assertIn("Second paragraph", _plain_text(buffer.getvalue()))

    def test_blank_lines_inside_fenced_code_do_not_split_the_block(self) -> None:
        buffer = io.StringIO()
        outputter = RichConsoleOutputter(console=_make_console(buffer))

        outputter.write(OTYPE_RESULT, "```python\nvalue = 1\n\n")
        self.assertNotIn("value = 1", _plain_text(buffer.getvalue()))

        outputter.write(OTYPE_RESULT, "value = 2\n```\n\n")
        plain = _plain_text(buffer.getvalue())
        self.assertIn("value = 1", plain)
        self.assertIn("value = 2", plain)

    def test_prompt_is_written_directly_to_stderr(self) -> None:
        buffer = io.StringIO()
        stderr = io.StringIO()
        outputter = RichConsoleOutputter(console=_make_console(buffer))

        with redirect_stderr(stderr):
            outputter.write(OTYPE_PROMPT, "> ")

        self.assertEqual(buffer.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "> ")

    def test_thinking_can_be_suppressed(self) -> None:
        buffer = io.StringIO()
        outputter = RichConsoleOutputter(think=False, console=_make_console(buffer))

        outputter.write(OTYPE_THINKING, "hidden reasoning\n\n")
        outputter.endresult()

        self.assertEqual(buffer.getvalue(), "")

    def test_endresult_resets_stream_state(self) -> None:
        buffer = io.StringIO()
        outputter = RichConsoleOutputter(console=_make_console(buffer))

        outputter.write(OTYPE_RESULT, "First response")
        outputter.endresult()
        first_length = len(buffer.getvalue())

        outputter.write(OTYPE_RESULT, "Second response")
        outputter.endresult()
        second_output = buffer.getvalue()[first_length:]

        self.assertIn("Second response", _plain_text(second_output))
        self.assertNotIn("First response", _plain_text(second_output))


if __name__ == "__main__":
    unittest.main()
