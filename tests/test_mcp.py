# pyright: reportPrivateUsage=false
"""Tests for MCP configuration, toolset construction, and stdio integration."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.mcp import MCPToolset, StdioTransport, StreamableHttpTransport
from pydantic_ai.toolsets import (
    AbstractToolset,
    ApprovalRequiredToolset,
    PrefixedToolset,
)

from magi.agent_builder import OpenAIAgentBuilder, ToolApprovalPolicy
from magi.io import ReaderWriter
from magi.mcp import (
    StreamableHTTPServerConfig,
    StdioServerConfig,
    build_mcp_toolsets,
    load_mcp_servers,
)
from magi.repl import MagiRepl
from magi.session import NoOpSessionManager


class RecordingIO:
    """Minimal ReaderWriter that records everything written."""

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

    def text(self) -> str:
        return "".join(data for _, data in self.outputs)


def _build_agent(
    toolsets: Sequence[AbstractToolset[None]], policy: ToolApprovalPolicy | None = None
) -> Agent[None]:
    builder = (
        OpenAIAgentBuilder()
        .with_url("http://127.0.0.1:11434/v1")
        .with_api_key("test-key")
        .using_model("test-model")
        .with_tool_approval(policy or ToolApprovalPolicy())
        .with_mcp_toolsets(toolsets)
    )
    return builder.build()


class McpConfigTests(unittest.TestCase):
    def test_no_mcp_section_returns_empty_list(self) -> None:
        self.assertEqual(load_mcp_servers({}), [])

    def test_parses_stdio_and_streamable_http_servers(self) -> None:
        cwd = Path.cwd().resolve()
        servers = load_mcp_servers(
            {
                "mcp": {
                    "servers": {
                        "local": {
                            "transport": "stdio",
                            "command": "python",
                            "args": ["server.py", "--flag"],
                            "env": {"LOG_LEVEL": "debug"},
                            "cwd": str(cwd),
                            "tool_prefix": "loc",
                            "init_timeout": 10,
                            "read_timeout": 30,
                        },
                        "remote": {
                            "transport": "streamable-http",
                            "url": "https://mcp.example.com/mcp",
                            "headers": {"Authorization": "Bearer token"},
                            "init_timeout": 2.5,
                            "read_timeout": 15,
                        },
                        "disabled": {"enabled": False, "command": "ignored"},
                    }
                }
            }
        )

        self.assertEqual(
            servers,
            [
                StdioServerConfig(
                    name="local",
                    prefix="loc",
                    command="python",
                    args=("server.py", "--flag"),
                    env={"LOG_LEVEL": "debug"},
                    cwd=cwd,
                    init_timeout=10.0,
                    read_timeout=30.0,
                ),
                StreamableHTTPServerConfig(
                    name="remote",
                    prefix="remote",
                    url="https://mcp.example.com/mcp",
                    headers={"Authorization": "Bearer token"},
                    init_timeout=2.5,
                    read_timeout=15.0,
                ),
            ],
        )

    def test_infers_transport_from_command_or_url(self) -> None:
        servers = load_mcp_servers(
            {
                "mcp": {
                    "servers": {
                        "local": {"command": "python", "args": ["server.py"]},
                        "remote": {"url": "https://mcp.example.com/mcp"},
                    }
                }
            }
        )
        self.assertIsInstance(servers[0], StdioServerConfig)
        self.assertIsInstance(servers[1], StreamableHTTPServerConfig)

    def test_rejects_legacy_and_invalid_transports(self) -> None:
        cases = [
            {"transport": "sse", "url": "http://localhost:8000/sse"},
            {"transport": "http", "url": "http://localhost:8000/mcp"},
            {"transport": "streamable-http", "command": "python"},
            {"command": "python", "url": "https://example.com/mcp"},
            {},
        ]
        for server in cases:
            with self.subTest(server=server):
                with self.assertRaises(ValueError):
                    _ = load_mcp_servers({"mcp": {"servers": {"bad": server}}})

    def test_rejects_unknown_options(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown option.*extra"):
            _ = load_mcp_servers(
                {"mcp": {"servers": {"bad": {"command": "python", "extra": True}}}}
            )
        with self.assertRaisesRegex(ValueError, "unknown option.*server"):
            _ = load_mcp_servers({"mcp": {"server": {}}})

    def test_rejects_unresolved_environment_placeholders(self) -> None:
        cases = [
            {"command": "${MISSING}"},
            {"command": "python", "args": ["${MISSING}"]},
            {"command": "python", "env": {"TOKEN": "${MISSING}"}},
            {"url": "https://${MISSING}/mcp"},
            {"url": "https://example.com/mcp", "headers": {"X": "${MISSING}"}},
        ]
        for server in cases:
            with self.subTest(server=server):
                with self.assertRaisesRegex(
                    ValueError, "unresolved environment variable placeholder"
                ):
                    _ = load_mcp_servers({"mcp": {"servers": {"bad": server}}})

    def test_rejects_invalid_urls_and_credentials(self) -> None:
        for url in (
            "ftp://example.com/mcp",
            "not-a-url",
            "http://user:secret@example.com/mcp",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    _ = load_mcp_servers(
                        {"mcp": {"servers": {"remote": {"url": url}}}}
                    )

    def test_prefix_validation_and_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "tool_prefix explicitly"):
            _ = load_mcp_servers(
                {"mcp": {"servers": {"bad name": {"command": "python"}}}}
            )

        servers = load_mcp_servers(
            {
                "mcp": {
                    "servers": {
                        "bad name": {
                            "command": "python",
                            "tool_prefix": "valid_prefix",
                        }
                    }
                }
            }
        )
        self.assertEqual(servers[0].prefix, "valid_prefix")

        with self.assertRaisesRegex(ValueError, "also used by"):
            _ = load_mcp_servers(
                {
                    "mcp": {
                        "servers": {
                            "one": {"command": "python", "tool_prefix": "dup"},
                            "two": {"command": "python", "tool_prefix": "dup"},
                        }
                    }
                }
            )

    def test_rejects_invalid_cwd_timeout_and_enabled_values(self) -> None:
        cases = [
            ({"command": "python", "cwd": "/definitely/not/a/real/dir"}, "existing directory"),
            ({"command": "python", "init_timeout": 0}, "positive number"),
            ({"command": "python", "read_timeout": float("nan")}, "positive number"),
            ({"command": "python", "enabled": "yes"}, "true or false"),
        ]
        for server, pattern in cases:
            with self.subTest(server=server):
                with self.assertRaisesRegex(ValueError, pattern):
                    _ = load_mcp_servers({"mcp": {"servers": {"bad": server}}})


class McpToolsetTests(unittest.TestCase):
    def test_builds_new_mcp_transports_with_configuration(self) -> None:
        cwd = Path.cwd().resolve()
        toolsets = build_mcp_toolsets(
            {
                "mcp": {
                    "servers": {
                        "local": {
                            "command": "python",
                            "args": ["server.py"],
                            "env": {"LOG_LEVEL": "debug"},
                            "cwd": str(cwd),
                            "tool_prefix": "loc",
                            "init_timeout": 7,
                            "read_timeout": 11,
                        },
                        "remote": {
                            "url": "https://mcp.example.com/mcp",
                            "headers": {"X-Token": "secret"},
                            "transport": "streamable-http",
                        },
                    }
                }
            }
        )

        self.assertEqual(len(toolsets), 2)
        local = toolsets[0]
        remote = toolsets[1]
        self.assertIsInstance(local, PrefixedToolset)
        self.assertIsInstance(remote, PrefixedToolset)
        assert isinstance(local, PrefixedToolset)
        assert isinstance(remote, PrefixedToolset)
        self.assertEqual(local.prefix, "loc")
        self.assertEqual(remote.prefix, "remote")

        local_mcp = local.wrapped
        remote_mcp = remote.wrapped
        self.assertIsInstance(local_mcp, MCPToolset)
        self.assertIsInstance(remote_mcp, MCPToolset)
        assert isinstance(local_mcp, MCPToolset)
        assert isinstance(remote_mcp, MCPToolset)
        self.assertEqual(local_mcp.id, "local")
        self.assertEqual(remote_mcp.id, "remote")

        local_transport = cast(StdioTransport, local_mcp.client.transport)
        self.assertIsInstance(local_transport, StdioTransport)
        assert isinstance(local_transport, StdioTransport)
        self.assertEqual(local_transport.command, "python")
        self.assertEqual(local_transport.args, ["server.py"])
        self.assertEqual(local_transport.env, {"LOG_LEVEL": "debug"})
        self.assertEqual(local_transport.cwd, str(cwd))
        self.assertFalse(local_transport.keep_alive)

        local_options = local_mcp._client_options
        assert local_options is not None
        self.assertEqual(local_options["init_timeout"], 7.0)
        self.assertEqual(local_options["read_timeout"], 11.0)

        remote_transport = cast(StreamableHttpTransport, remote_mcp.client.transport)
        self.assertIsInstance(remote_transport, StreamableHttpTransport)
        assert isinstance(remote_transport, StreamableHttpTransport)
        self.assertEqual(remote_transport.url, "https://mcp.example.com/mcp")
        self.assertEqual(remote_transport.headers, {"X-Token": "secret"})

    def test_builder_applies_approval_policy_to_prefixed_mcp_tools(self) -> None:
        toolsets = build_mcp_toolsets(
            {
                "mcp": {
                    "servers": {
                        "helper": {
                            "command": "python",
                            "tool_prefix": "helper",
                        }
                    }
                }
            }
        )
        policy = ToolApprovalPolicy(
            approved_tools=frozenset({"helper_safe"}),
            require_approval_tools=frozenset({"helper_danger"}),
        )
        agent = _build_agent(toolsets, policy)
        approval_toolsets = [
            toolset
            for toolset in agent.toolsets
            if isinstance(toolset, ApprovalRequiredToolset)
        ]
        self.assertEqual(len(approval_toolsets), 1)
        wrapper = approval_toolsets[0]
        check = wrapper.approval_required_func
        context = cast(RunContext[None], cast(object, None))

        self.assertFalse(check(context, ToolDefinition(name="helper_safe"), {}))
        self.assertTrue(check(context, ToolDefinition(name="helper_danger"), {}))
        self.assertTrue(check(context, ToolDefinition(name="helper_other"), {}))

    def test_stdio_server_tools_are_listed_with_prefix_and_approval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "server.py"
            script_source = "\n".join(
                [
                    "from mcp.server import MCPServer",
                    "",
                    "server = MCPServer('magi-test')",
                    "",
                    "@server.tool()",
                    "def echo(text: str) -> str:",
                    '    """Echo the provided text."""',
                    "    return text",
                    "",
                    "if __name__ == '__main__':",
                    "    server.run()",
                    "",
                ]
            )
            _ = script.write_text(
                script_source,
                encoding="utf-8",
            )
            toolsets = build_mcp_toolsets(
                {
                    "mcp": {
                        "servers": {
                            "helper": {
                                "command": sys.executable,
                                "args": [str(script)],
                                "cwd": str(root),
                                "tool_prefix": "helper",
                                "init_timeout": 20,
                                "read_timeout": 20,
                            }
                        }
                    }
                }
            )
            policy = ToolApprovalPolicy()
            agent = _build_agent(toolsets, policy)
            io = RecordingIO()
            repl = MagiRepl(
                agent=agent,
                io=cast(ReaderWriter, cast(object, io)),
                session_manager=NoOpSessionManager(),
                mcp_requires_approval=policy.requires_approval,
            )

            async def list_tools() -> None:
                await asyncio.wait_for(
                    repl.run_non_interactive("/tools"), timeout=30
                )

            _ = asyncio.run(list_tools())

        output = io.text()
        self.assertIn("Available tools:", output)
        tool_line = next(
            (line for line in output.splitlines() if "helper_echo" in line), ""
        )
        self.assertTrue(tool_line, f"output did not include helper_echo: {output}")
        self.assertIn("Echo the provided text.", tool_line)
        self.assertIn("(requires approval)", tool_line)


if __name__ == "__main__":
    _ = unittest.main()
