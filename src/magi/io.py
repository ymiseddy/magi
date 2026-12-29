
from abc import ABC, abstractmethod
import sys
from typing_extensions import override
from rich.console import Console
from rich.markdown import Markdown

# Output types

# Output type for the final result of the agent's reasoning process. This is
# the only output type that should be written to standard out. Ideally, this
# should be the only output type that is written to standard out, and all other
# output types should be written to standard error, but this is not strictly
# required. The main requirement is that the final result of the agent's
# reasoning process is written to standard out, and all other output types are
# written to standard error or suppressed entirely.
OTYPE_RESULT = "result"

# Output type for error messages. This should be written to standard error.
OTYPE_ERROR = "error"

# Output type for intermediate thinking steps. This should either be written to
# standard error or standard out, or suppressed entirely, depending on the
# implementation of the outputter.
OTYPE_THINKING = "thinking"

# Output type for promting the user for input. This should be written to
# standard error.
OTYPE_PROMPT = "prompt"

class InputOutput(ABC):
    @abstractmethod
    def read(self) -> str|None:
        """Read input data."""
        pass

    @abstractmethod
    def readapproval(self) -> bool:
        """Read approval from the user."""
        pass

    @abstractmethod
    def write(self, otype: str, data: str) -> None:
        """Write output data to standard out."""
        pass

    @abstractmethod
    def writeln(self, otype: str, data: str) -> None:
        """Write output data to standard out with a newline."""
        pass

    @abstractmethod
    def endresult(self) -> None:
        """End the result output stream."""
        pass

class Reader(ABC):
    @abstractmethod
    def read(self) -> str|None:
        """Read input data."""
        pass

class Approver(ABC):
    @abstractmethod
    def readapproval(self) -> bool:
        """Read approval from the user."""
        pass
class Writer(ABC):
    @abstractmethod
    def write(self, otype: str, data: str) -> None:
        """Write output data to standard out."""
        pass

    @abstractmethod
    def writeln(self, otype: str, data: str) -> None:
        """Write output data to standard out with a newline."""
        pass

    @abstractmethod
    def endresult(self) -> None:
        """End the result output stream."""
        pass

class ReaderWriter(InputOutput):
    def __init__(self, reader: Reader, writer: Writer, approver: Approver) -> None:
        self._reader: Reader = reader
        self._writer: Writer = writer
        self._approver: Approver = approver

    @override
    def read(self) -> str|None:
        return self._reader.read()

    @override
    def readapproval(self) -> bool:
        return self._approver.readapproval()


    @override
    def write(self, otype: str, data: str) -> None:
        self._writer.write(otype, data)

    @override
    def writeln(self, otype: str, data: str) -> None:
        self._writer.writeln(otype, data)

    @override
    def endresult(self) -> None:
        self._writer.endresult()

    @staticmethod
    def console() -> "ReaderWriter":
        return ReaderWriter(ConsoleInputter(), ConsoleOutputter(), ConsoleApprover())

    @staticmethod
    def console_always_approve() -> "ReaderWriter":
        return ReaderWriter(ConsoleInputter(), ConsoleOutputter(), AlwaysApprove())

    @staticmethod
    def non_interactive() -> "ReaderWriter":
        return ReaderWriter(FailInputter(), ConsoleOutputter(), FailApprover())

    @staticmethod
    def rich() -> "ReaderWriter":
        return ReaderWriter(ConsoleInputter(), RichConsoleOutputter(), ConsoleApprover())


class FailInputter(Reader):
    @override
    def read(self) -> str|None:
        raise RuntimeError("Input is not supported in this context.")

class FailApprover(Approver):
    @override
    def readapproval(self) -> bool:
        raise RuntimeError("Approval is not supported in this context.")

class ConsoleInputter(Reader):
    @override
    def read(self) -> str|None:
        try:
            res = input()
        except EOFError:
            # Ctrl-D (or a closed stdin) ends the input stream: report it the
            # same way an empty line is reported so the REPL exits cleanly
            # instead of dying with a traceback.
            return None
        if res == "":
            return None
        return res

class ConsoleApprover(Approver):
    @override
    def readapproval(self) -> bool:
        while True:
            try:
                response = input().strip().lower()
            except EOFError:
                # No answer can ever arrive now. Approval is a safety gate, so
                # fail closed and deny rather than letting EOFError escape as a
                # traceback from inside the agent loop.
                print(
                    "\nNo input available; treating this approval as denied.",
                    file=sys.stderr,
                )
                return False
            if response in ("y", "yes"):
                return True
            elif response in ("n", "no"):
                return False
            else:
                print("Invalid input. Please enter 'y' or 'n'.")


class AlwaysApprove(Approver):
    @override
    def readapproval(self) -> bool:
        return True

class ConsoleOutputter(Writer):
    @override
    def write(self, otype: str, data: str) -> None:
        if otype != OTYPE_RESULT:
            _ = sys.stderr.write(f"{data}")
            _ = sys.stderr.flush()
        else:
            _ = sys.stdout.write(f"{data}")
            _ = sys.stdout.flush()

    @override
    def writeln(self, otype: str, data: str) -> None:
        self.write(otype, f"{data}\n")

    @override
    def endresult(self) -> None:
        """End the result output stream."""
        pass

class RichConsoleOutputter(Writer):

    def __init__(self, think: bool = True, console: Console | None = None) -> None:
        super().__init__()
        self._console: Console = console if console is not None else Console()
        self._partial_line: str = ""
        self._block_lines: list[str] = []
        self._fence: tuple[str, int] | None = None
        self._has_output: bool = False
        self._separator_pending: bool = False
        self._think: bool = think

    @staticmethod
    def _fence_marker(line: str) -> tuple[str, int] | None:
        stripped = line.lstrip(" ")
        if len(line) - len(stripped) > 3 or not stripped:
            return None

        character = stripped[0]
        if character not in ("`", "~"):
            return None

        length = len(stripped) - len(stripped.lstrip(character))
        if length < 3:
            return None
        return character, length

    @classmethod
    def _closes_fence(cls, line: str, fence: tuple[str, int]) -> bool:
        character, minimum_length = fence
        marker = cls._fence_marker(line)
        if marker is None or marker[0] != character or marker[1] < minimum_length:
            return False

        stripped = line.lstrip(" ").rstrip(" \t")
        return len(stripped) == marker[1]

    def _flush_block(self) -> None:
        if not self._block_lines:
            return

        if self._separator_pending:
            self._console.print()

        self._console.print(Markdown("\n".join(self._block_lines)))
        self._block_lines.clear()
        self._has_output = True
        self._separator_pending = False

    def _consume_line(self, line: str) -> None:
        if self._fence is not None:
            self._block_lines.append(line)
            if self._closes_fence(line, self._fence):
                self._fence = None
            return

        fence = self._fence_marker(line)
        if fence is not None:
            self._fence = fence
            self._block_lines.append(line)
            return

        if not line.strip():
            self._flush_block()
            if self._has_output:
                self._separator_pending = True
            return

        self._block_lines.append(line)

    def _append_markdown(self, data: str) -> None:
        self._partial_line += data
        lines = self._partial_line.split("\n")
        self._partial_line = lines.pop()
        for line in lines:
            if line.endswith("\r"):
                line = line[:-1]
            self._consume_line(line)

    def _flush_partial_line(self) -> None:
        if self._partial_line:
            self._consume_line(self._partial_line)
            self._partial_line = ""

    def _reset(self) -> None:
        self._partial_line = ""
        self._block_lines.clear()
        self._fence = None
        self._has_output = False
        self._separator_pending = False

    @override
    def write(self, otype: str, data: str) -> None:
        if otype == OTYPE_PROMPT:
            _ = sys.stderr.write(f"{data}")
            _ = sys.stderr.flush()
        elif otype == OTYPE_THINKING and not self._think:
            return
        else:
            self._append_markdown(data)

    @override
    def writeln(self, otype: str, data: str) -> None:
        self.write(otype, f"{data}\n")
        if otype != OTYPE_PROMPT and not (otype == OTYPE_THINKING and not self._think):
            self._flush_partial_line()
            self._flush_block()

    @override
    def endresult(self) -> None:
        """End the result output stream."""
        self._flush_partial_line()
        self._flush_block()
        self._reset()

