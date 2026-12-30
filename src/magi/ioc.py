import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, cast
from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits


from .repl import MagiRepl
from .session import FileSessionManager, NoOpSessionManager, SessionManager
from .io import ReaderWriter
from .arguments import CommandArguments
from .sandbox import (
    MODE_AUTO,
    MODE_REQUIRE,
    MODES,
    SandboxSettings,
    available as sandbox_available,
    configure as configure_sandbox,
    settings as sandbox_settings,
)

if TYPE_CHECKING:
    from .agent_builder import ToolApprovalPolicy

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that can perform tasks for the user."
    " You have access to tools and can use them to accomplish tasks."
    " Always try to use tools when appropriate, and be sure to follow"
    " the instructions provided by the user."
)

DEFAULT_REQUEST_LIMIT = 50


def _string_dict(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None

    result: dict[str, str] = {}
    for key, item in cast(dict[object, object], value).items():
        if isinstance(key, str) and isinstance(item, str):
            result[key] = item
    return result


def _object_dict(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None

    result: dict[str, object] = {}
    for key, item in cast(dict[object, object], value).items():
        if isinstance(key, str):
            result[key] = item
    return result


def _string_list(value: object) -> list[str]:
    """Normalize a YAML list of strings, ignoring non-string entries."""
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple, set, frozenset)):
        return []
    return [
        item
        for item in cast(Iterable[object], value)
        if isinstance(item, str) and item.strip()
    ]


def _available_model_names(config: dict[str, object]) -> list[str]:
    models_cfg = _object_dict(config.get("models"))
    if models_cfg is None:
        return []

    return sorted(models_cfg.keys())


def _available_system_prompt_names(config: dict[str, object]) -> list[str]:
    prompts_cfg = _string_dict(config.get("system_prompts"))
    if prompts_cfg is None:
        return []

    return sorted(prompts_cfg.keys())


def _require_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Model config field '{key}' must be a string.")
    return value


def _resolve_system_prompt(args: CommandArguments, config: dict[str, object]) -> str:
    """
    Determine which system prompt to use based on CLI arguments and configuration.
    Prefers prompts defined under system_prompts, falls back to legacy system_prompt
    string, and ultimately uses DEFAULT_SYSTEM_PROMPT.
    """
    prompts_cfg = _string_dict(config.get("system_prompts"))
    requested_key = args.system_prompt or ("watch" if args.watch else None)
    if prompts_cfg:
        default_key_obj = config.get("default_system_prompt")
        default_key = default_key_obj if isinstance(default_key_obj, str) else None
        prompt_key = requested_key or default_key

        if prompt_key is None and len(prompts_cfg) == 1:
            prompt_key = next(iter(prompts_cfg.keys()))

        if prompt_key is not None:
            prompt_value = prompts_cfg.get(prompt_key)
            if prompt_value is not None:
                return prompt_value
            print(f"Warning: system prompt '{prompt_key}' not found; using available default.", file=sys.stderr)

        if default_key and default_key in prompts_cfg:
            return prompts_cfg[default_key]

        # Fall back to the first prompt defined in the map.
        return next(iter(prompts_cfg.values()))

    legacy_prompt = config.get("system_prompt")
    if isinstance(legacy_prompt, str):
        if requested_key:
            print(
                f"Warning: system prompt key '{requested_key}' provided but system_prompts are not configured; using legacy system_prompt value.",
                file=sys.stderr,
            )
        return legacy_prompt

    return DEFAULT_SYSTEM_PROMPT


def _resolve_usage_limits(config: dict[str, object]) -> UsageLimits | None:
    """Build per-run Pydantic AI usage limits from config.

    Omitting ``request_limit`` keeps Pydantic AI's default. Setting it to
    ``null`` disables the request cap, and a positive integer overrides it.
    """
    if "request_limit" not in config:
        return None

    raw_limit = config.get("request_limit")
    if raw_limit is None:
        return UsageLimits(request_limit=None)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit <= 0:
        print(
            "Warning: request_limit must be a positive integer or null; "
            + f"using the default of {DEFAULT_REQUEST_LIMIT}.",
            file=sys.stderr,
        )
        return None
    return UsageLimits(request_limit=raw_limit)




TOOL_APPROVAL_KEYS = frozenset(
    {"auto_approve", "approved_tools", "require_approval", "auto_approve_skills"}
)


def _resolve_tool_approval_policy(config: dict[str, object]) -> "ToolApprovalPolicy":
    """
    Build the per-tool approval policy from the `tool_approval` config section,
    falling back to the legacy top level `auto_approve` flag. Malformed or
    misspelled entries are reported so a typo does not silently change nothing.
    """
    from .agent_builder import ToolApprovalPolicy

    section = config.get("tool_approval")
    if section is None:
        return ToolApprovalPolicy.from_config(config)

    if not isinstance(section, dict):
        print(
            "Warning: 'tool_approval' must be a mapping; ignoring it.",
            file=sys.stderr,
        )
        return ToolApprovalPolicy(auto_approve_all=config.get("auto_approve") is True)

    unknown_keys = sorted(
        key
        for key in cast(dict[object, object], section)
        if isinstance(key, str) and key not in TOOL_APPROVAL_KEYS
    )
    if unknown_keys:
        message = (
            f"Warning: unknown tool_approval key(s) {', '.join(unknown_keys)}; "
            f"expected one of {', '.join(sorted(TOOL_APPROVAL_KEYS))}."
        )
        print(message, file=sys.stderr)

    return ToolApprovalPolicy.from_config(config)


SANDBOX_KEYS = frozenset({"mode", "network", "writable_paths"})


def _resolve_sandbox_settings(config: dict[str, object]) -> SandboxSettings:
    """
    Build the sandbox settings from the `sandbox` config section. Unknown keys
    and bad values are reported and fall back to the defaults, so a typo cannot
    silently change how commands are executed.
    """
    raw_section = config.get("sandbox")
    if raw_section is None:
        return SandboxSettings()

    section = _object_dict(raw_section)
    if section is None:
        print("Warning: 'sandbox' must be a mapping; ignoring it.", file=sys.stderr)
        return SandboxSettings()

    unknown_keys = sorted(key for key in section if key not in SANDBOX_KEYS)
    if unknown_keys:
        print(
            f"Warning: unknown sandbox key(s) {', '.join(unknown_keys)}; expected "
            + f"one of {', '.join(sorted(SANDBOX_KEYS))}.",
            file=sys.stderr,
        )

    mode_raw = section.get("mode", MODE_AUTO)
    mode = MODE_AUTO
    if isinstance(mode_raw, str) and mode_raw.strip().lower() in MODES:
        mode = mode_raw.strip().lower()
    else:
        print(
            f"Warning: sandbox.mode must be one of {', '.join(MODES)}; using "
            + f"'{MODE_AUTO}'.",
            file=sys.stderr,
        )

    network_raw = section.get("network", True)
    network = network_raw is not False

    writable_paths = tuple(
        Path(entry).expanduser() for entry in _string_list(section.get("writable_paths"))
    )

    return SandboxSettings(
        mode=mode, network=network, writable_paths=writable_paths
    )


class Dependencies:
    def __init__(self, config: dict[str, object], args: CommandArguments, isatty: bool=False) -> None:
        self._config: dict[str, object] = config
        self._args: CommandArguments = args

        self._agent: Agent[None] | None = None
        self._approval_policy: "ToolApprovalPolicy | None" = None
        self._io: ReaderWriter | None = None
        self._session_manager: SessionManager | None = None
        self._isatty: bool = isatty

    @property
    def approval_policy(self) -> "ToolApprovalPolicy":
        if self._approval_policy is None:
            approval_policy = _resolve_tool_approval_policy(self._config)
            if self._args.auto_approve:
                # -y on the command line wins over anything configured in magi.yaml.
                approval_policy = approval_policy.approve_everything()
            self._approval_policy = approval_policy
        return self._approval_policy


    def __build_agent(self) -> Agent[None]:
        
        default_model = self._config.get("default_model")
        model_name = self._args.model or (default_model if isinstance(default_model, str) else "deepseek-reasoner")
        models_cfg = _object_dict(self._config.get("models"))
        if models_cfg is None:
            raise ValueError("Config must define a 'models' mapping.")

        raw_model = _object_dict(models_cfg.get(model_name))
        if raw_model is None:
            raise ValueError(f"Model '{model_name}' not found in config.")

        system_prompt = _resolve_system_prompt(self._args, self._config)
        from .agent_builder import OpenAIAgentBuilder
        from .mcp import build_mcp_toolsets

        approval_policy = self.approval_policy
        mcp_toolsets = build_mcp_toolsets(self._config)

        configure_sandbox(_resolve_sandbox_settings(self._config))
        if sandbox_settings().mode == MODE_REQUIRE and not sandbox_available():
            print(
                "Warning: sandbox.mode is 'require' but bubblewrap is unavailable; "
                + "bash calls will refuse to run. Install bwrap or use mode: auto.",
                file=sys.stderr,
            )

        builder = OpenAIAgentBuilder() \
            .with_url(_require_str(raw_model, "base_url")) \
            .with_api_key(_require_str(raw_model, "api_key")) \
            .with_system_prompt(system_prompt) \
            .using_model(_require_str(raw_model, "model")) \
            .with_tool_approval(approval_policy) \
            .with_tools() \
            .maybe_with_skills() \
            .with_mcp_toolsets(mcp_toolsets)

        agent = builder.build()
        return agent

    @property
    def agent(self) -> Agent[None]:
        if self._agent is None:
            self._agent = self.__build_agent()

        return self._agent

    @property
    def io(self) -> ReaderWriter:
        if self._io is None:
            if not self._isatty:
                self._io = ReaderWriter.non_interactive()
            else:
                self._io = ReaderWriter.rich()

        return self._io

    @property
    def session_manager(self) -> SessionManager:
        if self._session_manager is None:
            if self._args.no_session:
                self._session_manager = NoOpSessionManager()
            else:
                session_name = self._args.session or "default"
                self._session_manager = FileSessionManager(session_name)

        return self._session_manager

    @property
    def magi_session(self) -> MagiRepl:
        return MagiRepl(
            agent=self.agent,
            io=self.io,
            session_manager=self.session_manager,
            available_models=_available_model_names(self._config),
            available_system_prompts=_available_system_prompt_names(self._config),
            default_system_prompt=(
                cast(str, self._config.get("default_system_prompt"))
                if isinstance(self._config.get("default_system_prompt"), str)
                else None
            ),
            mcp_requires_approval=self.approval_policy.requires_approval,
            usage_limits=_resolve_usage_limits(self._config),
            initial_attachments=[
                Path(path).expanduser() for path in (self._args.attach or [])
            ],
        )

