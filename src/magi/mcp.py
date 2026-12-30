"""MCP server configuration and Pydantic AI toolset construction."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from pydantic_ai.mcp import MCPToolset, StdioTransport, StreamableHttpTransport
from pydantic_ai.toolsets import AbstractToolset

TRANSPORT_STDIO = "stdio"
TRANSPORT_STREAMABLE_HTTP = "streamable-http"
SUPPORTED_TRANSPORTS = frozenset({TRANSPORT_STDIO, TRANSPORT_STREAMABLE_HTTP})

DEFAULT_INIT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 300.0

_PREFIX_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_UNRESOLVED_ENV_RE = re.compile(r"\$\{[^}]+\}")


@dataclass(frozen=True)
class StdioServerConfig:
    name: str
    prefix: str
    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    cwd: Path | None = None
    init_timeout: float = DEFAULT_INIT_TIMEOUT
    read_timeout: float = DEFAULT_READ_TIMEOUT


@dataclass(frozen=True)
class StreamableHTTPServerConfig:
    name: str
    prefix: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict[str, str])
    init_timeout: float = DEFAULT_INIT_TIMEOUT
    read_timeout: float = DEFAULT_READ_TIMEOUT


MCPServerConfig = StdioServerConfig | StreamableHTTPServerConfig


def _as_mapping(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping.")

    result: dict[str, object] = {}
    for key, item in cast(Mapping[object, object], value).items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{path} keys must be non-empty strings.")
        result[key] = item
    return result


def _reject_unresolved(value: str, path: str) -> None:
    if _UNRESOLVED_ENV_RE.search(value):
        raise ValueError(
            f"{path} contains an unresolved environment variable placeholder."
        )


def _string(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string.")
    result = value.strip()
    _reject_unresolved(result, path)
    return result


def _optional_string(value: object, path: str) -> str | None:
    if value is None:
        return None
    return _string(value, path)


def _string_list(value: object, path: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{path} must be a list of strings.")

    result: list[str] = []
    for index, item in enumerate(cast(list[object] | tuple[object, ...], value)):
        if not isinstance(item, str):
            raise ValueError(f"{path}[{index}] must be a string.")
        _reject_unresolved(item, f"{path}[{index}]")
        result.append(item)
    return tuple(result)


def _string_mapping(value: object, path: str) -> dict[str, str]:
    if value is None:
        return {}
    mapping = _as_mapping(value, path)
    result: dict[str, str] = {}
    for key, item in mapping.items():
        if not isinstance(item, str):
            raise ValueError(f"{path}.{key} must be a string.")
        _reject_unresolved(item, f"{path}.{key}")
        result[key] = item
    return result


def _timeout(value: object, path: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a positive number.")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{path} must be a positive number.")
    return result


def _cwd(value: object, path: str) -> Path | None:
    raw = _optional_string(value, path)
    if raw is None:
        return None
    result = Path(raw).expanduser()
    if not result.is_absolute():
        result = (Path.cwd() / result).resolve()
    if not result.is_dir():
        raise ValueError(f"{path} must be an existing directory: {result}")
    return result


def _url(value: object, path: str) -> str:
    result = _string(value, path)
    parsed = urlsplit(result)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{path} must be an http(s) URL with a host.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{path} must not contain credentials; use headers instead.")
    return result


def _prefix(raw_name: str, value: object, path: str) -> str:
    result = _optional_string(value, path) or raw_name
    if not _PREFIX_RE.fullmatch(result):
        raise ValueError(
            f"{path} must match {_PREFIX_RE.pattern}; set tool_prefix explicitly when "
            + "the server name is not a valid tool prefix."
        )
    return result


def _check_unknown_keys(raw: dict[str, object], allowed: set[str], path: str) -> None:
    unknown = sorted(key for key in raw if key not in allowed)
    if unknown:
        raise ValueError(f"{path} has unknown option(s): {', '.join(unknown)}")


def load_mcp_servers(config: Mapping[str, object]) -> list[MCPServerConfig]:
    """Parse and validate the ``mcp.servers`` configuration section."""
    raw_mcp = config.get("mcp")
    if raw_mcp is None:
        return []

    mcp_section = _as_mapping(raw_mcp, "mcp")
    _check_unknown_keys(mcp_section, {"servers"}, "mcp")
    raw_servers = mcp_section.get("servers", {})
    server_map = _as_mapping(raw_servers, "mcp.servers")

    servers: list[MCPServerConfig] = []
    prefixes: dict[str, str] = {}

    for name, raw_value in server_map.items():
        path = f"mcp.servers.{name}"
        raw = _as_mapping(raw_value, path)

        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"{path}.enabled must be true or false.")
        if not enabled:
            continue

        transport_obj = raw.get("transport")
        if transport_obj is None:
            has_command = "command" in raw
            has_url = "url" in raw
            if has_command and not has_url:
                transport = TRANSPORT_STDIO
            elif has_url and not has_command:
                transport = TRANSPORT_STREAMABLE_HTTP
            else:
                raise ValueError(
                    f"{path} must set exactly one of command or url, or specify "
                    + "transport explicitly."
                )
        elif isinstance(transport_obj, str):
            transport = transport_obj.strip().lower()
        else:
            raise ValueError(f"{path}.transport must be a string.")

        if transport not in SUPPORTED_TRANSPORTS:
            supported = ", ".join(sorted(SUPPORTED_TRANSPORTS))
            raise ValueError(
                f"{path}.transport must be one of {supported}; got {transport!r}."
            )

        prefix = _prefix(name, raw.get("tool_prefix"), f"{path}.tool_prefix")
        if prefix in prefixes:
            raise ValueError(
                f"{path}.tool_prefix '{prefix}' is also used by "
                + f"mcp.servers.{prefixes[prefix]}."
            )
        prefixes[prefix] = name

        init_timeout = _timeout(
            raw.get("init_timeout"), f"{path}.init_timeout", DEFAULT_INIT_TIMEOUT
        )
        read_timeout = _timeout(
            raw.get("read_timeout"), f"{path}.read_timeout", DEFAULT_READ_TIMEOUT
        )
        common = {"enabled", "transport", "tool_prefix", "init_timeout", "read_timeout"}

        if transport == TRANSPORT_STDIO:
            _check_unknown_keys(
                raw, common | {"command", "args", "env", "cwd"}, path
            )
            servers.append(
                StdioServerConfig(
                    name=name,
                    prefix=prefix,
                    command=_string(raw.get("command"), f"{path}.command"),
                    args=_string_list(raw.get("args"), f"{path}.args"),
                    env=_string_mapping(raw.get("env"), f"{path}.env"),
                    cwd=_cwd(raw.get("cwd"), f"{path}.cwd"),
                    init_timeout=init_timeout,
                    read_timeout=read_timeout,
                )
            )
        else:
            _check_unknown_keys(raw, common | {"url", "headers"}, path)
            servers.append(
                StreamableHTTPServerConfig(
                    name=name,
                    prefix=prefix,
                    url=_url(raw.get("url"), f"{path}.url"),
                    headers=_string_mapping(raw.get("headers"), f"{path}.headers"),
                    init_timeout=init_timeout,
                    read_timeout=read_timeout,
                )
            )

    return servers


def build_mcp_toolsets(config: Mapping[str, object]) -> list[AbstractToolset[None]]:
    """Build prefixed Pydantic AI MCP toolsets from Magi configuration."""
    toolsets: list[AbstractToolset[None]] = []
    for server in load_mcp_servers(config):
        if isinstance(server, StdioServerConfig):
            transport = StdioTransport(
                command=server.command,
                args=list(server.args),
                env=dict(server.env),
                cwd=str(server.cwd) if server.cwd is not None else None,
                keep_alive=False,
            )
            base = MCPToolset(
                transport,
                id=server.name,
                init_timeout=server.init_timeout,
                read_timeout=server.read_timeout,
            )
        else:
            transport = StreamableHttpTransport(
                url=server.url,
                headers=dict(server.headers),
            )
            base = MCPToolset(
                transport,
                id=server.name,
                init_timeout=server.init_timeout,
                read_timeout=server.read_timeout,
            )

        toolsets.append(cast(AbstractToolset[None], base.prefixed(server.prefix)))
    return toolsets
