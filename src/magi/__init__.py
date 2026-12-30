import asyncio
import os
import sys
from collections.abc import Coroutine
from pathlib import Path

import dotenv


from .ioc import Dependencies
from .arguments import CommandArguments
from . import config


def _run_async(coro: Coroutine[object, object, None], isatty: bool) -> None:
    try:
        asyncio.run(coro)
    except KeyboardInterrupt:
        if isatty:
            print(file=sys.stderr)


def main() -> None:
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    prompt = None
    isatty = sys.stdin.isatty() and sys.stdout.isatty()
    if not isatty:
        prompt = sys.stdin.read()

    _ = dotenv.load_dotenv()
    args = CommandArguments(sys.argv[1:]) 
    if args.query:
        prompt = args.query
    if args.config:
        config_path = Path(args.config).expanduser()
        if not config_path.is_file():
            print(f"Error: config file not found: {config_path}", file=sys.stderr)
            raise SystemExit(1)
        cfg = config.load_config([str(config_path)])
    else:
        cfg = config.load_config()

    deps = Dependencies(cfg, args, isatty)
    magi_session = deps.magi_session
    if args.watch:
        _run_async(magi_session.watch(), isatty)
        return

    _run_async(magi_session.run(prompt, isatty), isatty)
