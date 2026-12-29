"""Ask a model the questions over the real service and grade the answers.

    python -m evals.mcp.run --model sonnet --model haiku

Starts the app on a made-up database and runs Claude Code headless with no
tools but the MCP server's. Uses your Claude sign-in and costs usage. Results
go to ``~/projects/evals/yet-another-portfolio/mcp/``, never into the repo.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yap.core import mcp_token

from evals.mcp.cases import cases
from evals.mcp.dataset import build
from evals.mcp.grade import Case, grade
from evals.mcp.judge import judge

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path.home() / "projects" / "evals" / "yet-another-portfolio" / "mcp"
PREFIX = "mcp__yap__"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serve(folder: Path, port: int) -> subprocess.Popen[bytes]:
    log = (folder / "server.log").open("wb")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "yap/app.py",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    for _ in range(90):
        if server.poll() is not None:
            break
        try:
            url = f"http://127.0.0.1:{port}/_stcore/health"
            with urllib.request.urlopen(url, timeout=2):
                return server
        except OSError:
            time.sleep(1)
    server.terminate()
    log.close()
    # The folder is temporary, so the reason has to be said now.
    tail = (folder / "server.log").read_text(errors="replace")[-2000:]
    raise RuntimeError(f"the app did not start:\n{tail}")


def parse(stream: str) -> dict[str, Any]:
    """Tools called, what they returned and the answer, from stream-json."""
    called: list[dict[str, Any]] = []
    seen: list[str] = []
    final: dict[str, Any] = {}
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = (event.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_use":
                name = str(block["name"]).removeprefix(PREFIX)
                called.append({"tool": name, "arguments": block.get("input")})
            elif block.get("type") == "tool_result":
                seen.append(json.dumps(block.get("content"), ensure_ascii=False))
        if event.get("type") == "result":
            final = event
    return {
        "calls": called,
        "seen": "\n".join(seen).replace("\\n", " ").replace('\\"', '"'),
        "answer": str(final.get("result", "")),
        "error": not final or bool(final.get("is_error")),
        "cost_usd": float(final.get("total_cost_usd") or 0.0),
    }


def ask(case: Case, model: str, mcp_config: Path, folder: Path) -> dict[str, Any]:
    started = time.monotonic()
    command = [
        "claude",
        "-p",
        case.question,
        "--model",
        model,
        "--mcp-config",
        str(mcp_config),
        "--strict-mcp-config",
        # No shell or files: the answer can only come from the server.
        "--tools",
        "",
        "--allowedTools",
        "mcp__yap",
        "--setting-sources",
        "project",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--max-budget-usd",
        "0.50",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    try:
        done = subprocess.run(
            command,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        stream, errors = done.stdout, done.stderr
    except subprocess.TimeoutExpired:
        stream, errors = "", "timed out"
    run = parse(stream)
    run.update(
        seconds=round(time.monotonic() - started, 1),
        stream=stream,
        stderr=errors[-2000:],
    )
    return run


def report(rows: list[dict[str, Any]], note: str) -> str:
    lines = ["# MCP eval", "", note, ""]
    for model in dict.fromkeys(row["model"] for row in rows):
        mine = [row for row in rows if row["model"] == model]
        passed = sum(row["passed"] for row in mine)
        cost = sum(row["cost_usd"] for row in mine)
        lines.append(f"- **{model}**: {passed}/{len(mine)} passed, ${cost:.2f}")
    lines += [
        "",
        "| case | model | result | tools | s | why |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        why = "; ".join(row["failures"]).replace("|", "\\|")
        if row["ungrounded"]:
            why += f" (ungrounded: {row['ungrounded']})"
        tools = ", ".join(call["tool"] for call in row["calls"]) or "none"
        verdict = "pass" if row["passed"] else "FAIL"
        lines.append(
            f"| {row['case']} | {row['model']} | {verdict} | {tools} | "
            f"{row['seconds']} | {why} |"
        )
    return "\n".join(lines) + "\n"


def save(out: Path, rows: list[dict[str, Any]], commit: str) -> None:
    (out / "result.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (out / "report.md").write_text(report(rows, f"Commit {commit}."))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="repeatable")
    parser.add_argument("--case", action="append", help="only these case ids")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    models = args.model or ["sonnet"]
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    out = RESULTS / f"{stamp}-{platform.node().removeprefix('cc-')}"

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        os.environ["YAP_CONFIG"] = str(folder / "config.toml")
        os.environ["YAP_DB"] = str(folder / "yap.db")
        (folder / "config.toml").write_text(f'[sync]\nlog_dir = "{folder / "logs"}"\n')
        build(folder / "yap.db")
        every = cases(folder / "yap.db")
        if unknown := set(args.case or []) - {c.id for c in every}:
            parser.error(f"unknown case: {', '.join(sorted(unknown))}")
        wanted = [c for c in every if not args.case or c.id in args.case]
        # Only now: a refused run leaves no empty folder behind.
        (out / "transcripts").mkdir(parents=True)
        token = mcp_token.create(days=1)
        port = _free_port()
        mcp_config = folder / "mcp.json"
        mcp_config.touch(mode=0o600)
        mcp_config.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "yap": {
                            "type": "http",
                            "url": f"http://127.0.0.1:{port}/mcp",
                            "headers": {"Authorization": f"Bearer {token}"},
                        }
                    }
                }
            )
        )
        work = folder / "work"
        work.mkdir()
        server = _serve(folder, port)
        rows = []
        try:
            for model in models:
                for number in range(1, args.repeat + 1):
                    for case in wanted:
                        run = ask(case, model, mcp_config, work)
                        name = f"{case.id}.{model}.{number}.jsonl"
                        (out / "transcripts" / name).write_text(run.pop("stream"))
                        result = grade(
                            case,
                            run["answer"],
                            [c["tool"] for c in run["calls"]],
                            run.pop("seen"),
                        )
                        if run["error"]:
                            result.failures.insert(0, "the run itself failed")
                        elif case.no_guess:
                            guess = judge(case.question, run["answer"], work)
                            if guess is None:
                                result.failures.append("the judge gave no verdict")
                            elif guess:
                                result.failures.append(f"guesses: {guess}")
                        rows.append(
                            {
                                "case": case.id,
                                "model": model,
                                "repeat": number,
                                "question": case.question,
                                "passed": result.passed,
                                **asdict(result),
                                **run,
                            }
                        )
                        # After every answer: an interrupted run keeps what it paid for.
                        save(out, rows, commit)
                        print(
                            f"{model:8} {case.id:24} "
                            f"{'pass' if result.passed else 'FAIL'} "
                            f"{'; '.join(result.failures)}",
                            flush=True,
                        )
        finally:
            server.terminate()
            server.wait(timeout=30)

    print(f"\n{sum(r['passed'] for r in rows)}/{len(rows)} passed. {out}")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
