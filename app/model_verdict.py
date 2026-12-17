"""Entry point of the daily Model check: runs app.model_check, then decides red or warning.

fingerprint() hashes the text of model_check.py, so any edit there makes the live service drop
its tested chains until the next check publishes again. The alarm rules live here instead.

For each role (generation, contextualizer), a test that keeps the old chains turns the run red when
a model of that role's chain:
- failed this test and was already recorded as failed: two judged failures in a row (a test that
  could not judge it in between does not clear it), or
- failed this test while no other model of the same chain passed it: visitors may get no answer.

Otherwise a quality failure is a warning. It stays recorded in chain.json's ``failed_models``
until the model passes a test or leaves the chain. A kept chain is tested again 20 hours after the
test (model_check.due's retry), so the next daily run measures again. A day with no test never
turns red for a recorded failure alone. A published chain holds only models that passed, so a
publication is never red for quality. Every other red reason of model_check.run stays as it is:
no compatible previous selection, a role whose models were all withdrawn, no key when a test is
due, a refused or management key, a key rejected during the test, or no eligible model at all.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from app import model_check
from app.model_selection import ROLES

#: model_check.due's reason for testing a chain the last test kept.
RETRY = "retrying the last inconclusive qualification"
ADVICE = (
    "To measure again, run Model check by hand with force. If the model keeps failing, pin a "
    "working list in OPENROUTER_MODELS (or OPENROUTER_CONTEXTUALIZER_MODELS) on Render. "
    "See 'How the OpenRouter path works' in the README."
)
_due = model_check.due


def recorded(record: dict[str, Any] | None) -> dict[str, list[str]]:
    """Quality failures a chain.json records, by role.

    The previous file is read as it is, even when model_check ignored it as invalid, so a
    malformed record counts as no record instead of breaking the verdict.
    """
    failed = (record or {}).get("failed_models")
    if not isinstance(failed, dict):
        return {}
    return {
        role: list(failed[role])
        for role in ROLES
        if isinstance(failed.get(role), list) and failed[role]
    }


def names(failed: dict[str, list[str]]) -> str:
    return "; ".join(f"{role}: {', '.join(models)}" for role, models in failed.items())


def unresolved(previous: dict[str, Any] | None) -> bool:
    """Replaces model_check.unresolved: a recorded quality failure alone is not red."""
    return previous is None or bool(previous.get("unavailable_roles"))


def due(
    previous: dict[str, Any] | None, listing: list[str], now: datetime, force: bool
) -> str | None:
    """model_check.due, which already retests a kept chain after 20 hours; only the reason changes."""
    reason = _due(previous, listing, now, force)
    if reason == RETRY and (failed := recorded(previous)):
        return f"a model of the chain failed its last test ({names(failed)}); testing it again"
    return reason


def judge(
    chains: dict[str, list[str]], reports: list[dict[str, Any]]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Per role, the chain's models this test judged failed and those that passed.

    Same reading as model_check.retain: a role is failed only by a case with the outcome "failed".
    Inconclusive cases (rate limits, timeouts, server errors) judge nothing.
    """
    by_model = {report["model"]: report for report in reports}
    failed: dict[str, list[str]] = {}
    passed: dict[str, list[str]] = {}
    for role in ROLES:
        cases = model_check.CASES[:3] if role == "generation" else ("contextualizer",)
        for model in chains.get(role, []):
            report = by_model.get(model)
            if report is None:
                continue
            if role in report["roles"]:
                passed.setdefault(role, []).append(model)
            elif any(
                result["case"] in cases and result["outcome"] == "failed"
                for result in report["results"]
            ):
                failed.setdefault(role, []).append(model)
    return failed, passed


def verdict(
    before: dict[str, Any] | None, after: dict[str, Any] | None
) -> tuple[list[str], list[str]]:
    """Red reasons and warnings for a run that started from ``before`` and wrote ``after``."""
    if after is None:
        return [], []
    failed: dict[str, list[str]] = {}
    passed: dict[str, list[str]] = {}
    # A test that kept the old chains moved "attempted" and left "tested" alone.
    if (
        before is not None
        and after.get("tested") == before.get("tested")
        and after.get("attempted") != before.get("attempted", before.get("tested"))
    ):
        failed, passed = judge(after["chains"], after.get("attempt_reports") or [])
    prior = recorded(before)
    red: list[str] = []
    warnings: list[str] = []
    for role in ROLES:
        for model in failed.get(role, []):
            if model in prior.get(role, []):
                red.append(
                    f"Two failures in a row: {model} failed the {role} test again; "
                    "it had already failed the last test that judged it."
                )
            elif not passed.get(role):
                red.append(
                    f"No other model passed: {model} failed the {role} test and no other model "
                    f"of the {role} chain passed it, so visitors may get no right answer."
                )
            else:
                warnings.append(
                    f"{model} failed the {role} test; {', '.join(passed[role])} of the same chain "
                    "passed it, so visitors still get answers. The failure is recorded in "
                    "chain.json. The next daily run tests it again and turns red if it fails again."
                )
        for model in recorded(after).get(role, []):
            if model not in failed.get(role, []):
                warnings.append(
                    f"{model} failed its last judged {role} test and stays recorded in chain.json "
                    "until it passes one. A test is due 20 hours after the last one, so the next "
                    "daily run tests it again and turns red if it fails again."
                )
    return red, warnings


def warn(message: str) -> None:
    """Prints a yellow annotation and adds the message to the summary; the run stays green."""
    model_check.say(message)
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::warning title=Model check warning::{escaped}")


def read(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


@contextmanager
def rules() -> Iterator[None]:
    """Puts this module's unresolved() and due() in model_check for one run."""
    saved = model_check.unresolved, model_check.due
    model_check.unresolved, model_check.due = unresolved, due
    try:
        yield
    finally:
        model_check.unresolved, model_check.due = saved


async def run(args: argparse.Namespace) -> int:
    # The file as it was before model_check.retain() adds today's failures to it.
    before = read(args.previous)
    with rules():
        status = await model_check.run(args)
    if status:
        return status
    # No out file: the catalogue was unreadable and the previous file still stands.
    after = read(args.out) or before
    red, warnings = verdict(before, after)
    for message in warnings:
        warn(message)
    if red:
        return model_check.say(" ".join([*red, ADVICE]), error=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily model discovery, test and verdict.")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/chain.json"))
    parser.add_argument("--force", action="store_true")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
