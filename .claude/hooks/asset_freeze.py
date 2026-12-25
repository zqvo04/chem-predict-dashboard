#!/usr/bin/env python3
"""PreToolUse guard: refuse writes to the frozen deployed assets (G0) and to the
sealed evaluation populations (G6), from the editor and from the shell.

Both gates are written down — ROADMAP §8, and every wave plan's Global
Constraints ("git diff --stat main..HEAD -- assets/models ... must be empty") —
but until now they were enforced by a human remembering to run that diff. This
turns them into a refusal at the moment of the write.

Two paths reach these files and both are checked:

  Edit|Write|MultiEdit|NotebookEdit   tool_input.file_path, matched exactly
  Bash                                tool_input.command, matched as text

The shell check is deliberately narrow. It denies a frozen path used as a
redirect target (`> f`, `>> f`), as the destination of `cp`/`mv`/`install`/`ln`
(their last argument), or anywhere in a command that only destroys or rewrites in
place (`rm`, `truncate`, `shred`, `sed -i`, `tee`, `dd`). Reading a frozen file
is never blocked, because scoring against a sealed population is the whole reason
it exists.

What the shell check cannot see: a script that writes the path from inside
(`python scripts/foo.py`, where foo.py opens it). That surface is covered
elsewhere rather than here — `seal_measured_negatives.py` and `seal_eval_split.py`
both refuse to overwrite an existing seal, and the last line of defence is still
`git diff --stat main..HEAD -- assets/`. A new script that writes under assets/
has to carry its own refusal; this hook will not catch it.

stdin:  the PreToolUse hook payload (JSON)
stdout: a hook decision (JSON) when the write is frozen; nothing otherwise

Deliberate escape hatch: set CHEM_ALLOW_ASSET_WRITE=1 for the session that is
actually approved to re-wire a deployed asset (Wave 5 Task 3 was such a case,
and it ended in "do not wire it"). The hatch is the audit trail — a wiring
commit should be traceable to a session that had to ask for it.
"""
import json
import os
import re
import shlex
import sys

# Repo-relative, matched as prefixes (directories) or exact paths (files).
FROZEN_DIRS = (
    "assets/models/",       # the deployed binder gate + isoform regressors (G0)
    "assets/library/",      # the wide library the deployed screen ranks (G0)
    # The committed external-overlap reports. `external_overlap_audit.py` carries its
    # own refusal to overwrite one, which is what covers the write this hook cannot
    # see; this covers the door the hook *can* see — an editor or a `sed -i` straight
    # into a published claim, which met no guard at all. Regenerating a report is a
    # deliberate act that starts by deleting it, and that `rm` is refused here: run it
    # with CHEM_ALLOW_ASSET_WRITE=1, which is the audit trail the hatch exists to be.
    "assets/overlap/",
    # The Davis kinase audit sets (design §7). Sealed, not deployed: nine of the
    # thirteen targets have no model yet, which is why they could be sealed at all, and
    # the seal's whole value is that it was written before the models scored on it.
    # `kinase_audit_seal.py` refuses to overwrite one from inside Python; this covers
    # the editor and the shell.
    "assets/kinase_audit/",
)
# Frozen directories whose files are scoring-only populations rather than deployed
# assets. The two reasons are not interchangeable: a reader told "deployed asset"
# about a seal goes looking for a deployment the seal is not part of, and misses that
# rewriting it would retrofit the population a model is measured against.
SEALED_DIRS = (
    "assets/kinase_audit/",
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
            if d in SEALED_DIRS:
                return f"{d} is a sealed evaluation population (G6) — scoring only."
            return f"{d} is a frozen deployed asset (G0)."
    if rel in FROZEN_FILES:
        if "sealed" in rel or "eval_split" in rel:
            return f"{rel} is a sealed evaluation population (G6) — scoring only."
        return f"{rel} is a frozen deployed asset (G0)."
    return None


# Commands that only destroy or rewrite in place: any frozen path among their
# arguments is a write. (`sed -i` is caught by the -i flag, checked separately.)
_DESTRUCTIVE = {"rm", "truncate", "shred", "tee", "dd", "unlink"}
# Commands whose LAST argument is the destination; earlier ones are sources.
_COPY_LIKE = {"cp", "mv", "install", "ln", "rsync"}


def _frozen_in(token: str) -> str | None:
    """The frozen path a shell token names, if any. Tokens are repo-relative or
    absolute; both are reduced the same way file_path is."""
    cleaned = token.strip().strip("'\"")
    if not cleaned or cleaned.startswith("-"):
        return None
    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    try:
        rel = os.path.relpath(os.path.realpath(os.path.join(root, cleaned)),
                              os.path.realpath(root)).replace(os.sep, "/")
    except Exception:
        return None
    return frozen_reason(rel)


_REDIRECT = re.compile(r"^\d?>>?$")


def shell_reason(command: str) -> str | None:
    """Why this shell command must not run, or None. Narrow by design: a read of
    a frozen file is allowed, only a write to one is refused.

    Everything below works on shlex tokens rather than the raw string, so a frozen
    path that is merely *quoted* — inside an echo, a commit message, a JSON blob —
    stays one token and is never read as a redirect target or an argv entry."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()

    # Redirect targets: `> f`, `>>f`, `1> f`. A `>` inside quotes is part of its
    # own token and does not match, which is the point.
    for i, tok in enumerate(tokens):
        target = None
        if _REDIRECT.match(tok):
            target = tokens[i + 1] if i + 1 < len(tokens) else None
        else:
            head = re.match(r"^\d?>>?", tok)
            if head and len(tok) > head.end():
                target = tok[head.end():]
        if target:
            reason = _frozen_in(target)
            if reason:
                return reason

    # Split on separators so each simple command is judged on its own.
    simple: list[list[str]] = [[]]
    for tok in tokens:
        if tok in (";", "&&", "||", "|", "&"):
            simple.append([])
        else:
            simple[-1].append(tok)

    for argv in simple:
        if not argv:
            continue
        name = os.path.basename(argv[0])
        args = argv[1:]
        if name in _DESTRUCTIVE:
            for tok in args:
                reason = _frozen_in(tok)
                if reason:
                    return reason
        elif name == "sed" and any(a.startswith("-i") for a in args):
            for tok in args:
                reason = _frozen_in(tok)
                if reason:
                    return reason
        elif name in _COPY_LIKE:
            positional = [a for a in args if not a.startswith("-")]
            if positional:
                reason = _frozen_in(positional[-1])
                if reason:
                    return reason
    return None


def main() -> int:
    if os.environ.get("CHEM_ALLOW_ASSET_WRITE") == "1":
        return 0
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0  # never block on a payload we cannot read

    tool_input = payload.get("tool_input") or {}

    if payload.get("tool_name") == "Bash":
        command = tool_input.get("command")
        if not isinstance(command, str) or not command:
            return 0
        reason = shell_reason(command)
        if reason is None:
            return 0
    else:
        path = tool_input.get("file_path")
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
