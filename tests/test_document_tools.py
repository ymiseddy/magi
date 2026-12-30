"""Tests for the built-in Markdown document conversion tool."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest import mock
from xml.sax.saxutils import escape
from typing_extensions import override

from magi.agent_builder import (
    OpenAIAgentBuilder,
    SAFE_BY_DESIGN_TOOLS,
    ToolApprovalPolicy,
)
from magi.tools import convert_to_markdown

if TYPE_CHECKING:
    from pydantic_ai import RunContext

_CTX = cast("RunContext[None]", cast(object, None))


def _write_docx(path: Path, text: str) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    document = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p></w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document)


def _write_pdf(path: Path, text: str) -> None:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects.append(
        b"<< /Length "
        + str(len(stream)).encode("ascii")
        + b" >>\nstream\n"
        + stream
        + b"\nendstream"
    )

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    _ = path.write_bytes(output)


class ConvertToMarkdownTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    root: Path
    _previous_cwd: str

    @override
    def __init__(self, method_name: str = "runTest") -> None:
        super().__init__(method_name)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.addCleanup(self._tmp.cleanup)
        self._previous_cwd = os.getcwd()

    @override
    def setUp(self) -> None:
        os.chdir(self.root)
        self.addCleanup(os.chdir, self._previous_cwd)

    def _convert(self, relative_path: str, max_chars: int | None = None) -> str:
        return asyncio.run(convert_to_markdown(_CTX, relative_path, max_chars))

    def _touch(self, name: str) -> Path:
        path = self.root / name
        _ = path.write_bytes(b"placeholder")
        return path

    def test_converts_docx_to_markdown(self) -> None:
        _write_docx(self.root / "notes.docx", "Hello from a Word document")

        result = self._convert("notes.docx")

        self.assertIn("Hello from a Word document", result)

    def test_converts_pdf_to_markdown(self) -> None:
        _write_pdf(self.root / "report.pdf", "Hello from a PDF")

        result = self._convert("report.pdf")

        self.assertIn("Hello from a PDF", result)

    def test_disables_plugins_and_truncates_output(self) -> None:
        source = self._touch("document.pdf")
        converter = mock.MagicMock()
        converter.convert.return_value = mock.Mock(markdown="0123456789")

        with mock.patch("markitdown.MarkItDown", return_value=converter) as markitdown:
            result = self._convert("document.pdf", max_chars=5)

        markitdown.assert_called_once_with(enable_plugins=False)
        converter.convert.assert_called_once_with(source)
        self.assertEqual(result, "[truncated to 5 chars]\n01234")

    def test_empty_conversion_reports_no_content(self) -> None:
        self._touch("scan.pdf")
        converter = mock.MagicMock()
        converter.convert.return_value = mock.Mock(markdown="  \n")

        with mock.patch("markitdown.MarkItDown", return_value=converter):
            result = self._convert("scan.pdf")

        self.assertEqual(
            result, "(no content could be extracted from the document)"
        )

    def test_conversion_failure_is_returned_as_error(self) -> None:
        self._touch("broken.docx")
        converter = mock.MagicMock()
        converter.convert.side_effect = RuntimeError("bad document")

        with mock.patch("markitdown.MarkItDown", return_value=converter):
            result = self._convert("broken.docx")

        self.assertEqual(result, "Error converting file to Markdown: bad document")

    def test_rejects_absolute_paths_traversal_and_symlink_escapes(self) -> None:
        _write_docx(self.root / "notes.docx", "Hello")
        absolute = (self.root / "notes.docx").resolve()

        with tempfile.TemporaryDirectory() as outside:
            outside_path = Path(outside) / "outside.docx"
            _write_docx(outside_path, "Outside")
            link = self.root / "escape.docx"
            link.symlink_to(outside_path)

            cases = {
                str(absolute): "Error: Path must be relative and cannot traverse outside the project.",
                "../outside.docx": "Error: Path must be relative and cannot traverse outside the project.",
                "escape.docx": "Error: Target path must be within the project directory.",
            }
            for relative_path, expected in cases.items():
                with self.subTest(path=relative_path):
                    self.assertEqual(self._convert(relative_path), expected)

    def test_rejects_missing_files_and_directories(self) -> None:
        (self.root / "docs").mkdir()

        self.assertEqual(self._convert("missing.pdf"), "Error: File does not exist.")
        self.assertEqual(self._convert("docs"), "Error: Path is not a file.")

    def test_rejects_non_positive_max_chars(self) -> None:
        self._touch("document.pdf")

        for limit in (0, -1):
            with self.subTest(limit=limit):
                self.assertEqual(
                    self._convert("document.pdf", max_chars=limit),
                    "Error: max_chars must be positive.",
                )

    def test_builder_registers_tool(self) -> None:
        builder = (
            OpenAIAgentBuilder()
            .with_url("http://localhost:1/v1")
            .with_api_key("test")
            .using_model("test")
            .with_tools()
        )

        agent = builder.build()
        tool_names: set[str] = set()
        for toolset in agent.toolsets:
            tools = getattr(toolset, "tools", None)
            if isinstance(tools, dict):
                tool_names.update(cast(dict[str, object], tools))

        self.assertIn("convert_to_markdown", tool_names)

    def test_tool_requires_approval_by_default(self) -> None:
        self.assertNotIn("convert_to_markdown", SAFE_BY_DESIGN_TOOLS)
        self.assertTrue(ToolApprovalPolicy().requires_approval("convert_to_markdown"))


if __name__ == "__main__":
    _ = unittest.main()
