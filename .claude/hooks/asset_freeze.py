#!/usr/bin/env python3
"""PreToolUse guard: refuse edits to the frozen deployed assets (G0) and to the
sealed evaluation populations (G6).

Both gates are written down — ROADMAP §8, and every wave plan's Global
Constraints ("git diff --stat main..HEAD -- assets/models ... must be empty") —
but until now they were enforced by a human remembering to run that diff. This
turns them into a refusal at the moment of the write.

stdin:  the PreToolUse hook payload (JSON)
stdout: a hook decision (JSON) when the path is frozen; nothing otherwise

Deliberate escape hatch: set CHEM_ALLOW_ASSET_WRITE=1 for the session that is
actually approved to re-wire a deployed asset (Wave 5 Task 3 was such a case,
and it ended in "do not wire it"). The hatch is the audit trail — a wiring
commit should be traceable to a session that had to ask for it.

Not covered: writes made by a shell command (`python -m src.models...`, `cp`).
Those regenerate caches under data/, not assets/, and the gate for them is
reproduce.sh plus the same git diff. This hook covers the editor path only.
"""
import json
import os
import sys

# Repo-relative, matched as prefixes (directories) or exact paths (files).
FROZEN_DIRS = (
    "assets/models/",       # the deployed binder gate + isoform regressors (G0)
    "assets/library/",      # the wide library the deployed screen ranks (G0)
)
FROZEN_FILES = (
    "assets/jak/JAK1.parquet",             # deployed training labels (G0)
    "assets/jak/JAK2.parquet",
    "assets/jak/JAK3.parquet",
    "assets/jak/sealed_negatives.parquet",  # scoring-only population (G6)
    "assets/jak/eval_split.parquet",        # round-0 sealed eval split (N11/G6)
)


def frozen_reason(rel: str) -> str | None:
    for d in FROZEN_DIRS:
        if rel.startswith(d):
            return f"{d} is a frozen deployed asset (G0)."
    if rel in FROZEN_FILES:
        if "sealed" in rel or "eval_split" in rel:
            return f"{rel} is a sealed evaluation population (G6) — scoring only."
        return f"{rel} is a frozen deployed asset (G0)."
    return None


def main() -> int:
    if os.environ.get("CHEM_ALLOW_ASSET_WRITE") == "1":
        return 0
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0  # never block on a payload we cannot read

    path = (payload.get("tool_input") or {}).get("file_path")
    if not isinstance(path, str) or not path:
        return 0

    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    try:
        rel = os.path.relpath(os.path.realpath(path), os.path.realpath(root))
    except Exception:
        return 0
    rel = rel.replace(os.sep, "/")

    reason = frozen_reason(rel)
    if reason is None:
        return 0

    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": (
                f"{reason} Editing it breaks the gate the deployed funnel's "
                "numbers rest on. Regenerate it through its script "
                "(scripts/reproduce.sh) instead, or — if this session is the "
                "approved wiring decision — re-run with CHEM_ALLOW_ASSET_WRITE=1."
            ),
        }
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
