# Magi

Magi is a small CLI for running a configurable LLM agent against your local project. It supports:

- interactive chat in the terminal
- one-shot prompts from `-q` or stdin
- local file attachments for prompts
- persisted session history
- approval-gated local tools
- MCP servers over stdio or streamable HTTP
- optional skill loading from `.skills/`
- a watch mode that reacts to `AI!` comments in files

## Requirements

- Python 3.12+
- `uv`
- a reachable model endpoint (the shipped default is local `ollama`; hosted
  models also need their API key set)

## Install

```bash
uv sync
```

This project defines a console script named `magi`. You can run it through `uv`, through the checked-in launcher script, or through `just`.

## Configuration

Magi loads environment variables from `.env` and YAML config from `magi.yaml`.

The default repo config (`magi.yaml`) sets `default_model: ollama` and defines
these model entries:

- `ollama` (default) via the local OpenAI-compatible endpoint at
  `http://localhost:11434/v1` (no API key required)
- `deepseek-reasoner` via `DEEPSEEK_API_KEY`
- `deepseek-chat` via `DEEPSEEK_API_KEY`
- `glm-5` via `OPENROUTER_API_KEY`

Example `.env` (needed for the hosted models and the DeepSeek tools):

```dotenv
DEEPSEEK_API_KEY=...
OPENROUTER_API_KEY=...
```

YAML values can reference environment variables with `${VAR_NAME}`.

Config discovery order:

1. `./magi.yaml`
2. `~/.config/magi/magi.yaml`
3. bundled `magi.yaml` files found with the package

Later files override earlier keys (nested mappings are merged). Pass
`-c/--config PATH` to load a single explicit file instead of using discovery.

Key config fields:

- `default_model`: model alias used when `-m/--model` is omitted
- `default_system_prompt`: default key inside `system_prompts`
- `system_prompts`: named prompts selectable with `-p/--system-prompt` (when
  absent, a legacy single-string `system_prompt` is used)
- `tool_approval`: per-tool approval rules (see [Tool Approval](#tool-approval))
- `sandbox`: bubblewrap sandbox settings (see [Sandbox](#sandbox))
- `mcp`: MCP server definitions (see [MCP Servers](#mcp-servers))
- `request_limit`: maximum model requests in one agent run (defaults to 50;
  `null` disables the cap)
- `models`: map of model aliases to `base_url`, `api_key`, and upstream `model`

## Usage

Show help:

```bash
uv run magi --help
```

Run interactively:

```bash
uv run magi
```

Run a one-shot prompt:

```bash
uv run magi -q "Summarize the architecture of this repository."
```

Pipe a prompt over stdin:

```bash
echo "Review this project structure." | uv run magi
```

Use a specific model and system prompt:

```bash
uv run magi -m deepseek-chat -p code_review -q "Review the latest changes."
```

Use a specific config file:

```bash
uv run magi -c ./magi.local.yaml -q "Hello"
```

Run without loading or saving session history:

```bash
uv run magi -S -q "Ephemeral run"
```

Auto-approve tool and skill calls:

```bash
uv run magi -y
```

Alternative entrypoints:

```bash
./magi -q "Hello"
just run -- -q "Hello"
```

## Attachments

Attach local files to the initial prompt with the repeatable `--attach` option:

```bash
uv run magi -q "Explain this code and screenshot." \
  --attach src/magi/repl.py \
  --attach screenshot.png
```

The option also works for interactive and stdin sessions; attachments are
sent with the first model prompt. In an interactive session, use `/attach` to
queue files for the next prompt instead of sending them immediately:

```text
> /attach src/magi/repl.py notes.md
Attached 2 files for the next prompt: src/magi/repl.py, notes.md
> Summarize these files.
```

UTF-8 text and code files are inlined as labeled text content. Images, PDFs,
and other binary files are sent to Pydantic AI as `BinaryContent` entries. The
selected model must support the attached modality; unsupported inputs are
reported through the normal recoverable agent-error path. Attachments are
included in persisted session history, so large binary files can make the
session JSON substantially larger.

## Run Limits

Pydantic AI limits each agent run to 50 model requests by default. When the
limit is reached, Magi stops the current run, preserves the progress made so
far, and returns to the prompt instead of exiting. Raise the limit for long
multi-tool or MCP workflows:

```yaml
request_limit: 200
```

Set `request_limit: null` to disable the cap. The limit applies to one agent
run, not across session turns, so a follow-up prompt such as `continue` can
resume from the preserved history with a fresh run budget.

Other Pydantic AI run failures, such as a tool exceeding its retry limit or a
model API error, are handled the same way: Magi reports the failure, preserves
the progress made before it, and keeps the interactive session open.

## Tool Approval

Tool and skill calls are confirmed by the user before they run unless they are
safe by construction or auto-approved. The `tool_approval` section of
`magi.yaml` lets you auto-approve individual tools so harmless ones (reads,
searches) run without prompting while destructive ones (`bash`, `edit_file`)
stay gated:

```yaml
tool_approval:
  # Approve every tool call without prompting.
  auto_approve: false

  # Tools that never require approval.
  approved_tools:
    - read_file
    - convert_to_markdown
    - deepseek_search
    - deepseek_fetch

  # Tools that always prompt, even when `auto_approve` is true.
  require_approval:
    - bash
    - edit_file

  # Load skills without prompting (skills are approval-gated by default).
  auto_approve_skills: false
```

Precedence for a single tool, highest first:

1. listed under `require_approval` — always prompt
2. listed under `approved_tools` — never prompt
3. safe by construction — never prompt (`bash_readonly`, see
   [Read-Only Shell](#read-only-shell))
4. `auto_approve: true` — never prompt, for all tools
5. otherwise — prompt

Tool names match the names shown by `/tools`. The `approved_tools` and
`require_approval` lists apply to the built-in tools: `bash`, `bash_readonly`,
`read_file`, `edit_file`, `convert_to_markdown`, `deepseek_search`, and
`deepseek_fetch`. When skills are loaded, the skill tools (`list_skills`,
`load_skill`, `read_skill_resource`, and `run_skill_script`) are gated together
by `auto_approve_skills`. MCP tools are matched by their prefixed names
(`<tool_prefix>_<tool_name>`, for example `fs_read_file`) and require approval
by default.

Two things override the config:

- `-y/--auto-approve` on the command line approves every tool and skill call
  for that run, ignoring `require_approval`.
- A legacy top-level `auto_approve: true` key behaves like
  `tool_approval.auto_approve: true`, but only when
  `tool_approval.auto_approve` is not set. Prefer the `tool_approval` section.

When stdin or stdout is not a TTY (for example piped or redirected runs), Magi
uses a non-interactive IO that cannot answer approval prompts. Use `-y` or
list the tools under `approved_tools` in config for those runs.

## MCP Servers

Magi supports the MCP 2026-07-28 revision over `stdio` and `streamable-http`
transports. Legacy SSE and pre-2026 transport APIs are intentionally not
supported. Configure servers under `mcp.servers` in `magi.yaml`:

```yaml
mcp:
  servers:
    filesystem:
      # transport is optional when command/url is unambiguous.
      transport: stdio
      command: uvx
      args: ["mcp-server-filesystem", "."]
      env:
        LOG_LEVEL: info
      cwd: .
      tool_prefix: fs
      init_timeout: 5
      read_timeout: 300

    docs:
      transport: streamable-http
      url: https://mcp.example.com/mcp
      headers:
        Authorization: "Bearer ${DOCS_MCP_TOKEN}"
      tool_prefix: docs
```

Each server exposes its tools to the agent as
`<tool_prefix>_<server_tool_name>`. The prefix defaults to the server key; set
`tool_prefix` explicitly if the key is not a valid prefix (for example, when it
contains spaces). Prefixes can be used in `tool_approval.approved_tools` and
`tool_approval.require_approval`, and `/tools` lists the discovered MCP tools
with their current approval status.

Details:

- `transport` accepts `stdio` and `streamable-http`. When omitted, `command`
  selects `stdio` and `url` selects `streamable-http`; setting both is invalid.
- `enabled: false` skips a server entry.
- `command`, `args`, `env`, `cwd`, `url`, and `headers` support `${VAR}` config
  expansion. Unresolved placeholders fail validation instead of being passed to
  the server.
- `init_timeout` defaults to 5 seconds and `read_timeout` to 300 seconds.
  Relative `cwd` values resolve against Magi's current working directory.
- MCP tools follow the same approval policy as built-in tools and require
  approval by default. Use `-y`, `auto_approve`, or list the prefixed tool names
  under `tool_approval.approved_tools` for non-interactive runs.
- MCP connections are opened for the duration of an interactive session, an
  agent run, or watch mode, and stdio subprocesses are stopped on exit.

## Read-Only Shell

`bash_readonly` is for inspection: reading files, searching, listing, and
read-only `git`. It never asks for approval because it cannot change anything.

The catch with "is this bash command safe?" is that any check on the string is
a guess about how a *second* parser (`sh -c`) will read it. `shlex.split`
turns `echo hi; rm -rf /` into `["echo", "hi;", ...]` and `c\\at f` into
`["cat", "f"]`, so an `argv[0]` check approves exactly the wrong things. So
`bash_readonly` does not parse-and-hope: it tokenises the command itself,
validates it, and then executes an argv list with `shell=False`. No shell ever
sees the input, so what runs is what was checked.

Accepted:

- One pipeline of up to 5 stages joined with `|`.
- Read-only programs include `cat`, `head`, `tail`, `wc`, `ls`, `tree`, `stat`,
  `file`, `du`, `df`, `nl`, `cut`, `tr`, `sort`, `uniq`, `grep`, `rg`, `find`,
  `diff`, `jq`, `egrep`, `fgrep`, checksums, `od`, `hexdump`, `strings`,
  `column`, `date`, `uname`, `which`, `pwd`, `echo`, `printf`, `tac`,
  `basename`, `dirname`, `realpath`, `readlink`, `fold`, `expand`, `unexpand`,
  `rev`, `paste`, `join`, `comm`, `hostname`, `id`, `whoami`, `printenv`,
  `numfmt`, and read-only `git` (`log`, `show`, `diff`, `status`, `blame`,
  `grep`, `ls-files`, `rev-parse`, `describe`, ...).
- Paths inside the project. `..` escapes, `~`, and absolute or relative paths
  (including symlinks) that resolve outside the project are refused, so a
  "harmless" `cat` cannot read `~/.ssh/id_rsa`. Absolute paths that resolve
  inside the project are allowed.

Refused, with a message explaining the alternative: `;`, `&&`, `||`,
redirects, `$(...)`, backticks, `$VAR`, unquoted globs, `cd`, environment
prefixes (`FOO=bar cmd`), anything not on the allowlist (`rm`, `sed -i`,
`xargs`, `curl`, `python`, `bash`, ...), flag forms that write or exec (`sort
-o`, `find -delete`/`-exec`, `rg --pre`, `uniq FILE OUT`, `tail -f`,
`git -c`), and `git` subcommands that change the repository.

Quotes are literal and passed straight to the program, which is what makes
`rg -g '*.py' needle` work: the glob reaches ripgrep untouched.

## Sandbox

`bash` can additionally run inside [bubblewrap](https://github.com/containers/bubblewrap):
the project directory is writable, everything else is read-only, and `$HOME`
points at a throwaway directory unless you bind the real home directory through
`writable_paths`. `bash_readonly` uses the sandbox whenever it is available and
not disabled, without network access, as a second line of defence behind the
allowlist.

```yaml
sandbox:
  mode: auto      # auto | require | off
  network: true   # network for `bash`; `bash_readonly` never gets it
  writable_paths: []   # extra directories to bind read-write
```

`auto` sandboxes when `bwrap` is present and runs unsandboxed otherwise,
`require` refuses to run the shell tools without it, and `off` disables the
sandbox everywhere (the `bash_readonly` allowlist still applies).

The sandbox limits blast radius; it is not a permission system. Approved
commands still execute for real, so `mode: off` restores the previous
behaviour exactly.

## Sessions

Session history is stored in `.sessions/<session>.json`.

Use a named session:

```bash
uv run magi -s main
uv run magi -s code-review
```

Available in-chat slash commands:

- `/help`
- `/models`
- `/prompts`
- `/tools`
- `/history`
- `/save`
- `/load`
- `/export [path]`
- `/clear`

`/export` writes the text of the most recent agent response to a Markdown
file. Pass a path as the argument (`.md` is appended when no extension is
given); it defaults to `response.md` in the current directory.

## Watch Mode

Watch mode uses `watchdog` filesystem events to watch the current project and
ignores hidden files/directories and `.gitignore`d paths. When a changed file
contains a comment line ending with `AI!`, Magi sends that file to the agent
using the `watch` system prompt.

Start watch mode:

```bash
uv run magi -W
```

Example trigger:

```python
# Refactor this function to avoid duplicate API calls AI!
```

Notes:

- files under hidden directories like `.sessions/`, and files whose names start
  with `.`, are skipped
- `.gitignore` is respected
- editor backup files ending in `~` are skipped
- the watcher uses OS filesystem events via `watchdog`; it does not poll

## Built-In Tools

The agent is wired with these built-in tools:

- `bash`: run a shell command (60 second timeout; sandboxed when available)
- `bash_readonly`: run an allowlisted read-only command without a shell and
  without approval (see [Read-Only Shell](#read-only-shell))
- `read_file`: read a file from the current project (default limit 20,000
  characters; accepts an optional `max_chars`)
- `convert_to_markdown`: convert a PDF, Office document, Outlook message, or
  other supported file from the current project to Markdown with MarkItDown
  (default limit 20,000 characters; accepts an optional `max_chars`)
- `edit_file`: apply search/replace style edits to a file within the project.
  Patch markers are parsed leniently, so any run of three or more `<`, `=` or
  `>` characters works (labels are optional and case-insensitive), which keeps
  smaller models like Qwen from failing on an off-by-one marker width
- `deepseek_search`: web search through the DeepSeek Search API (requires
  `DEEPSEEK_API_KEY`)
- `deepseek_fetch`: fetch a web page as Markdown through the DeepSeek Fetch
  API (requires `DEEPSEEK_API_KEY`)

Tools require approval according to the `tool_approval` section of `magi.yaml`
(see [Tool Approval](#tool-approval)); `bash_readonly` is safe by construction
and does not prompt. Pass `-y` to disable approval prompts for the current run.

If any `.skills/` directory is found, Magi loads skills from it. It checks the
project root, `~/.skills`, and the package directory (`src/magi/.skills`).
Skills are approval-gated unless `auto_approve_skills` or `-y` is set.

## Development

Run the type checker:

```bash
uv run basedpyright
```

Run the test suite:

```bash
just test
# or directly:
uv run python -m unittest discover -s tests -t . -v
```

Convenience commands:

```bash
just run -- -q "Hello"
just lint
just test
```

## Project Layout

```text
src/magi/__init__.py       CLI entrypoint
src/magi/arguments.py      argument parsing
src/magi/config.py         YAML config loading and env expansion
src/magi/ioc.py            dependency wiring (config, agent, IO, session)
src/magi/agent_builder.py  model/tool/skill assembly and approval policy
src/magi/mcp.py            MCP server config and toolset construction
src/magi/repl.py           interactive loop, slash commands, watch mode
src/magi/session.py        session persistence
src/magi/io.py             console/rich/document IO abstraction
src/magi/tools.py          built-in tool implementations
src/magi/safe_shell.py     read-only command validation
src/magi/sandbox.py        bubblewrap sandbox wrapping
tests/                     unit tests
```

## Current Limitations

- The CLI parser exposes a positional `filename` argument, but the current entrypoint does not read prompt text from that file. Use `-q` or stdin instead.
- `--clear-session` appears in `--help`, but it is not currently handled in `main()`.
- The `session` key in `magi.yaml` is not currently read; use `-s/--session` to choose the session name.
