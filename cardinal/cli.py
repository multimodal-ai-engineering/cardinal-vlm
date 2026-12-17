"""Command-line entry point.

Only the standard library is imported at the top so `cardinal --version` is instant and
works without the model stack. Each command imports what it needs. Every command except
`setup` runs inside `no_network()`; `serve` may also listen on 127.0.0.1.
"""

import argparse
import sys
from pathlib import Path

from cardinal import __version__


def cmd_setup(args) -> int:
    from cardinal.model_setup import run_setup

    return run_setup()


def cmd_index(args) -> int:
    from cardinal.indexer import run_index

    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"error: not a folder: {folder}", file=sys.stderr)
        return 2
    run_index(folder, full=args.full)
    return 0


def cmd_captions(args) -> int:
    from cardinal.caption_index import run_captions

    return run_captions(args.year, args.limit, args.device)


def cmd_excluded(args) -> int:
    from cardinal.store import excluded_items

    items = excluded_items()
    for path, reason in items:
        print(f"{reason:<11} {path}")
    print(f"{len(items)} excluded. Use `cardinal include <path>` to bring one back.")
    return 0


def cmd_include(args) -> int:
    from cardinal.store import include

    path = str(Path(args.path).expanduser().resolve())
    if not include(path):
        print(f"error: not in the index: {path}", file=sys.stderr)
        return 1
    print(f"Included {path}")
    return 0


def cmd_cards(args) -> int:
    from cardinal.make_cards import run_cards

    only = set(args.only.split(",")) if args.only else None
    run_cards(year=args.year, places_enabled=args.places, only=only)
    return 0


def cmd_film(args) -> int:
    from cardinal.documentary import run_film

    music = Path(args.music).expanduser() if args.music else None
    if music is not None and not music.is_file():
        print(f"error: not a file: {music}", file=sys.stderr)
        return 2
    try:
        run_film(args.command, year=args.year, style=args.style, take=args.take, music=music,
                 letterbox=args.letterbox, places_enabled=args.places, query_text=args.query,
                 explain=args.explain)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


def cmd_serve(args) -> int:
    from cardinal.serve import run_serve

    return run_serve(args.port)


def add_film_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by `documentary` and `trailer`."""
    from cardinal.styles import STYLES  # standard library only, so start-up stays fast

    parser.add_argument("--year", type=int, help="year to film (default: latest indexed)")
    parser.add_argument("--style", default="documentary", choices=list(STYLES))
    parser.add_argument("--take", type=int, default=1,
                        help="take number: other shots and order, the same for the same number")
    parser.add_argument("--music", help="music file; cuts follow its beat (default: no audio)")
    parser.add_argument("--letterbox", action="store_true", help="2.39:1 black bars")
    parser.add_argument("--places", action="store_true",
                        help="show the city, at city level (off by default)")
    parser.add_argument("--query", help='film one theme, for example "race day"')
    parser.add_argument("--explain", action="store_true",
                        help="write every candidate shot's scores to a local JSON and TSV file")


def cmd_read(args) -> int:
    from cardinal.read import run_read

    path = Path(args.file).expanduser()
    if not path.is_file():
        print(f"error: not a file: {path}", file=sys.stderr)
        return 2
    model = Path(args.model).expanduser() if args.model else None
    try:
        return run_read(path, args.question, args.pages, args.max_tokens, args.max_new_tokens,
                        model, args.device, chat=args.chat)  # fmt: skip
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def cmd_ask(args) -> int:
    from cardinal.read import run_ask

    model = Path(args.model).expanduser() if args.model else None
    try:
        return run_ask(args.question, args.max_tokens, args.max_new_tokens, model, args.device)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def add_model_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by `read` and `ask`. Defaults live in cardinal/read.py."""
    from cardinal.read import DEFAULT_MAX_NEW, DEFAULT_MAX_TOKENS

    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="tokens per model call, prompt plus answer "
                             f"(default {DEFAULT_MAX_TOKENS}, at most 8192)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW,
                        help=f"longest answer per call (default {DEFAULT_MAX_NEW})")
    parser.add_argument("--model", help="model folder (default: <data root>/models/track-b)")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")  # fmt: skip


def cmd_forget(args) -> int:
    from cardinal import paths

    root = paths.data_root()
    if not root.exists():
        print(f"Nothing to delete at {root}")
        return 0
    if not args.yes:
        answer = input(f"Delete {root} (index, models, run stats)? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Kept.")
            return 1
    paths.forget()
    print(f"Deleted {root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cardinal", description="Build your own year in review.")
    parser.add_argument("--version", action="version", version=f"cardinal {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("setup", help="download the pinned model files (the only network step)")
    index = sub.add_parser("index", help="index a folder of photos and videos")
    index.add_argument("folder")
    index.add_argument("--full", action="store_true",
                       help="re-read every file, even ones already indexed and unchanged")
    captions = sub.add_parser("captions", help="caption indexed items so --query also searches text")
    captions.add_argument("--year", type=int, help="only this year (default: every indexed year)")
    captions.add_argument("--limit", type=int, help="caption at most this many items per year")
    captions.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    sub.add_parser("excluded", help="list items excluded by default")
    include = sub.add_parser("include", help="include an excluded item")
    include.add_argument("path")
    cards = sub.add_parser("cards", help="render your year as 9:16 cards")
    cards.add_argument("--year", type=int, help="year to render (default: latest indexed)")
    cards.add_argument("--places", action="store_true",
                       help="show city-level places (off by default)")
    cards.add_argument("--only", help="comma-separated card ids to render")
    read = sub.add_parser("read", help="answer a question about a PDF or an image")
    read.add_argument("file")
    read.add_argument("--question", default=None,
                      help='what to ask (default: "Summarize this document.")')
    read.add_argument("--pages", help="pages to read, for example 1-3 or 2,5-7 (PDF only)")
    read.add_argument("--chat", action="store_true",
                      help="keep the model loaded and answer questions one after another")
    add_model_options(read)
    ask = sub.add_parser("ask", help="ask the language model a question, no image")
    ask.add_argument("question")
    add_model_options(ask)
    documentary = sub.add_parser("documentary", help="make a 2-3 minute film of your year")
    add_film_options(documentary)
    trailer = sub.add_parser("trailer", help="make a 60-second cut of the documentary")
    add_film_options(trailer)
    serve = sub.add_parser("serve", help="a local page to pick cards and edit chapter titles")
    serve.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765)")
    forget = sub.add_parser("forget", help="delete all Cardinal data on this machine")
    forget.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    return parser


COMMANDS = {
    "setup": cmd_setup,
    "index": cmd_index,
    "captions": cmd_captions,
    "excluded": cmd_excluded,
    "include": cmd_include,
    "cards": cmd_cards,
    "read": cmd_read,
    "ask": cmd_ask,
    "documentary": cmd_film,
    "trailer": cmd_film,
    "serve": cmd_serve,
    "forget": cmd_forget,
}
NETWORK_ALLOWED = {"setup"}
# serve listens on 127.0.0.1; it still cannot connect anywhere (offline.py).
LOOPBACK_LISTENER = {"serve"}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    command = COMMANDS[args.command]
    if args.command in NETWORK_ALLOWED:
        return command(args)
    from cardinal.offline import no_network

    with no_network(loopback_listener=args.command in LOOPBACK_LISTENER):
        return command(args)


if __name__ == "__main__":
    raise SystemExit(main())
