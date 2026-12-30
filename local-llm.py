#!/usr/bin/env python3
"""Stateless Local LLM CLI worker (zero external dependencies).

Designed for Claude Code to offload token-heavy, repetitive, or sensitive
local tasks (summarization, extraction, log/config parsing) to a local
OpenAI-compatible server (Ollama, LM Studio, llama-server) and write results
directly to disk so large outputs do not bloat Claude Code's context window.

Environment variables (all optional):
    LOCAL_LLM_BASE_URL  Default: http://127.0.0.1:11434/v1  (Ollama)
                        LM Studio typical: http://127.0.0.1:1234/v1
    LOCAL_LLM_MODEL     Default: qwen3.5:14b
    LOCAL_LLM_API_KEY   Default: local  (not sensitive for local servers)
    LOCAL_LLM_TIMEOUT   Default: 300    (seconds per request)

Examples:
    # 1. Check local server & list available model IDs
    python3 local-llm.py --check

    # 2. Summarize a single file directly to disk (Claude sees 1 summary line)
    python3 local-llm.py -i report.md -p "Extract key risks as 5 bullets" -o summary.md

    # 3. Batch-process a folder of configs/notes (append per-file sections)
    python3 local-llm.py -i ./data/raw --glob "*.txt" -p "Summarize anomalies" -o ./data/processed/summary.md

    # 4. Short inline extraction printed to stdout
    cat app.log | python3 local-llm.py -i - -p "List unique error types" --stdout
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

LOG = logging.getLogger("local-llm")

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen3.5:14b"
DEFAULT_API_KEY = "local"
DEFAULT_SYSTEM = (
    "You are a concise, precise local processing assistant. "
    "Output only the requested result with no filler or preamble."
)
DEFAULT_MAX_CHARS = 40_000
DEFAULT_TIMEOUT = 300


def _build_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def check_models(base_url: str, api_key: str, timeout: int) -> int:
    """Ping /models endpoint and log available model IDs."""
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(url, headers=_build_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=min(timeout, 15)) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        LOG.error("Cannot reach local LLM at %s: %s", url, exc)
        return 1
    except json.JSONDecodeError as exc:
        LOG.error("Invalid JSON from %s: %s", url, exc)
        return 1

    models = [item.get("id", "<unknown>") for item in payload.get("data", [])]
    if not models:
        LOG.warning("Connected to %s, but no models were returned.", url)
        return 0
    LOG.info("Connected to %s (%d model(s)):", url, len(models))
    for model_id in models:
        sys.stdout.write(f"{model_id}\n")
    return 0


def call_chat_completion(
    *,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_content: str,
    temperature: float,
    max_tokens: int | None,
    timeout: int,
) -> str:
    """Send a single stateless chat completion request."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers=_build_headers(api_key), method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc}") from exc

    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices returned by {model}")
    message = choices[0].get("message") or {}
    return (message.get("content") or "").strip()


def resolve_inputs(raw_inputs: list[str], pattern: str) -> list[Path | None]:
    """Expand files, directories, and '-' (stdin) into an ordered list."""
    targets: list[Path | None] = []
    for raw in raw_inputs:
        if raw == "-":
            targets.append(None)
            continue
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_dir():
            matched = sorted(p for p in path.glob(pattern) if p.is_file())
            if not matched:
                LOG.warning("No files matched '%s' inside %s", pattern, path)
            targets.extend(matched)
        else:
            targets.append(path)
    return targets


def read_target(target: Path | None, max_chars: int) -> tuple[str, str]:
    """Read target text and truncate safely if it exceeds max_chars."""
    if target is None:
        label = "<stdin>"
        text = sys.stdin.read()
    else:
        label = str(target)
        text = target.read_text(encoding="utf-8", errors="replace")

    if len(text) > max_chars:
        LOG.warning(
            "Truncated %s from %d to %d chars (--max-chars)", label, len(text), max_chars
        )
        text = text[:max_chars] + "\n\n[...truncated...]"
    return label, text


def write_results(results: Iterable[tuple[str, str]], output_path: Path) -> int:
    """Write formatted results to output_path and return total chars written."""
    items = list(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(items) == 1:
        content = items[0][1] + "\n"
    else:
        sections = [f"## {label}\n\n{body}\n" for label, body in items]
        content = "\n---\n\n".join(sections)
    output_path.write_text(content, encoding="utf-8")
    return len(content)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stateless local LLM CLI worker (write-to-disk first)."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Ping local /models endpoint and print available model IDs.",
    )
    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        default=[],
        help="Input file(s), directory, or '-' for stdin.",
    )
    parser.add_argument(
        "--glob",
        default="*",
        help="Glob pattern when an input is a directory (default: '*').",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        help="Task instruction sent to the local LLM.",
    )
    parser.add_argument(
        "--prompt-file",
        help="Read task instruction from a file instead of --prompt.",
    )
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM,
        help="Override system prompt.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output file path (recommended to avoid bloating caller context).",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print result to stdout (only use for short outputs).",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LOCAL_LLM_BASE_URL", DEFAULT_BASE_URL),
        help=f"OpenAI-compatible base URL (default: env or {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LOCAL_LLM_MODEL", DEFAULT_MODEL),
        help=f"Model ID (default: env or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("LOCAL_LLM_API_KEY", DEFAULT_API_KEY),
        help="API key if required by server (prefer LOCAL_LLM_API_KEY env var).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default: 0.1).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max output tokens.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Max input chars per file before truncation (default: {DEFAULT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=int(os.getenv("LOCAL_LLM_TIMEOUT", str(DEFAULT_TIMEOUT))),
        help=f"Request timeout in seconds (default: {DEFAULT_TIMEOUT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check:
        return check_models(args.base_url, args.api_key, args.timeout)

    if args.prompt_file:
        instruction = Path(args.prompt_file).expanduser().read_text(encoding="utf-8").strip()
    elif args.prompt:
        instruction = args.prompt.strip()
    else:
        parser.error("Provide --prompt or --prompt-file (or use --check).")

    if not args.output and not args.stdout:
        parser.error("Provide --output <file> (recommended) or --stdout.")

    if not args.input:
        parser.error("Provide at least one --input path or '-' for stdin.")

    try:
        targets = resolve_inputs(args.input, args.glob)
    except FileNotFoundError as exc:
        LOG.error("%s", exc)
        return 1

    if not targets:
        LOG.error("No input files to process.")
        return 1

    start = time.monotonic()
    total_in = 0
    results: list[tuple[str, str]] = []

    for idx, target in enumerate(targets, start=1):
        label, text = read_target(target, args.max_chars)
        total_in += len(text)
        user_content = f"### Task\n{instruction}\n\n### Source ({label})\n{text}"
        try:
            reply = call_chat_completion(
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                system_prompt=args.system,
                user_content=user_content,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
        except RuntimeError as exc:
            LOG.error("[%d/%d] Failed on %s: %s", idx, len(targets), label, exc)
            return 1
        results.append((label, reply))

    elapsed = time.monotonic() - start
    total_out = 0

    if args.output:
        out_path = Path(args.output).expanduser()
        total_out = write_results(results, out_path)
        LOG.info(
            "Done: %d item(s) | model=%s | in=%d chars | out=%d chars | %.1fs | output=%s",
            len(results),
            args.model,
            total_in,
            total_out,
            elapsed,
            out_path,
        )

    if args.stdout:
        if len(results) == 1:
            sys.stdout.write(results[0][1] + "\n")
        else:
            for label, body in results:
                sys.stdout.write(f"## {label}\n\n{body}\n\n")
        if not args.output:
            total_out = sum(len(body) for _, body in results)
            LOG.info(
                "Done: %d item(s) | model=%s | in=%d chars | out=%d chars | %.1fs",
                len(results),
                args.model,
                total_in,
                total_out,
                elapsed,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
