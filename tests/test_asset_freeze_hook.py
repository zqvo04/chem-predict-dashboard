"""The asset-freeze hook refuses writes to frozen (G0) and sealed (G6) paths.

The hook is the only gate that fires at the moment of the write rather than at a
later `git diff`, so a regression in it is silent: nothing fails, the protection
just stops existing. Hence a test.

The allow cases matter as much as the deny cases. The shell check is a text
matcher, and its first draft blocked a frozen path that was merely *quoted* —
`echo 'do not touch assets/jak/...'` — because a `>` inside a string read as a
redirect. Working on shlex tokens fixed it; these cases pin that.

Payloads are built here rather than on a command line, so running this test never
puts a frozen path into a real Bash command.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude" / "hooks" / "asset_freeze.py"

sys.path.insert(0, str(ROOT / ".claude" / "hooks"))
import asset_freeze as hook  # noqa: E402

SEALED = "assets/jak/sealed_negatives.parquet"   # G6, scoring only
EVAL = "assets/jak/eval_split.parquet"           # G6, scoring only
MODEL = "assets/models/CHEMBL203.pkl"            # G0, deployed
LIB = "assets/library/wide.parquet"              # G0, deployed
JAK1 = "assets/jak/JAK1.parquet"                 # G0, deployed labels


def run_hook(payload: dict, allow_write: bool = False) -> str:
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(ROOT))
    if allow_write:
        env["CHEM_ALLOW_ASSET_WRITE"] = "1"
    else:
        env.pop("CHEM_ALLOW_ASSET_WRITE", None)
    done = subprocess.run([sys.executable, "-I", str(HOOK)], input=json.dumps(payload),
                          capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def denied(out: str) -> bool:
    if not out:
        return False
    decision = json.loads(out)["hookSpecificOutput"]
    return decision["permissionDecision"] == "deny"


def bash(command: str) -> dict:
    return {"tool_name": "Bash", "tool_input": {"command": command}}


def write(file_path: str, tool: str = "Write") -> dict:
    return {"tool_name": tool, "tool_input": {"file_path": file_path}}


@pytest.mark.parametrize("command", [
    f"rm {SEALED}",
    f"rm -f {EVAL}",
    f"truncate -s 0 {SEALED}",
    f"python x.py > {MODEL}",
    f"python x.py >{MODEL}",                 # no space after the operator
    f"cat a >> {LIB}",
    f"echo x | tee {MODEL}",
    f"cp /tmp/x.parquet {EVAL}",             # destination is the last argument
    f"mv new.parquet {JAK1}",
    f"sed -i s/a/b/ {JAK1}",
    f"echo hi && rm {EVAL}",                 # judged per simple command
    f"rm {ROOT / SEALED}",                   # absolute path reduces the same way
])
def test_shell_write_is_refused(command):
    assert denied(run_hook(bash(command))), command


@pytest.mark.parametrize("command", [
    f"python -c \"import pandas; pandas.read_parquet('{EVAL}')\"",
    f"cp {EVAL} /tmp/copy.parquet",          # copying OUT is a read
    f"head -c 100 {SEALED}",
    "ls -la assets/jak/",
    "git diff --stat main..HEAD -- assets/",
    "python x.py > data/out.parquet",
    "rm -rf data/cache",
    f"echo 'do not touch {SEALED}'",         # quoted, not a target
    f"git commit -m 'note about {MODEL} > here'",
])
def test_shell_read_is_allowed(command):
    assert not denied(run_hook(bash(command))), command


@pytest.mark.parametrize("path", [MODEL, LIB, JAK1, SEALED, EVAL])
def test_editor_write_is_refused(path):
    assert denied(run_hook(write(path))), path


@pytest.mark.parametrize("path", ["src/panels.py", "docs/STATE.md", "data/cache/x.parquet"])
def test_editor_write_elsewhere_is_allowed(path):
    assert not denied(run_hook(write(path))), path


def test_sealed_paths_are_named_as_scoring_only():
    """G6 and G0 must not read the same, or the refusal teaches nothing."""
    g6 = json.loads(run_hook(write(EVAL)))["hookSpecificOutput"]["permissionDecisionReason"]
    g0 = json.loads(run_hook(write(MODEL)))["hookSpecificOutput"]["permissionDecisionReason"]
    assert "sealed evaluation population" in g6 and "scoring only" in g6
    assert "frozen deployed asset" in g0


def test_escape_hatch_lets_an_approved_session_through():
    assert not denied(run_hook(bash(f"rm {SEALED}"), allow_write=True))
    assert not denied(run_hook(write(MODEL), allow_write=True))


def test_unreadable_payload_never_blocks():
    """A hook that crashes closed would make the repo unusable on a bad payload."""
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(ROOT))
    env.pop("CHEM_ALLOW_ASSET_WRITE", None)
    done = subprocess.run([sys.executable, "-I", str(HOOK)], input="not json",
                          capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert done.returncode == 0
    assert done.stdout.strip() == ""


REPORT = "assets/overlap/davis.json"


def test_a_published_overlap_report_is_refused_from_the_editor_and_the_shell():
    """The two reports are published claims, and the editor door had no guard at all.

    `external_overlap_audit.py` refuses to overwrite one from inside Python, which is
    the write this hook cannot see. An `Edit` or a `sed -i` straight into a committed
    report met nothing — the exact failure that in-script refusal exists to prevent,
    arriving through the door this hook covers.
    """
    assert denied(run_hook(write(REPORT)))
    assert denied(run_hook(bash(f"sed -i s/68/0/ {REPORT}")))
    assert denied(run_hook(bash(f"rm {REPORT}")))


def test_the_audits_own_write_path_is_not_refused():
    """Running the audit must still work; only the editor and shell doors are shut.

    The script writes the report from inside Python, which this hook cannot see and
    deliberately does not try to — and reading a report back is never a write.
    """
    assert not denied(run_hook(bash("python scripts/external_overlap_audit.py davis")))
    assert not denied(run_hook(bash(f"cat {REPORT}")))


SEAL = "assets/kinase_audit/SRC.parquet"


def test_the_seal_scripts_own_write_path_is_not_blocked():
    """The script writes the parquets from inside Python, which this hook cannot see
    and does not try to; what it shuts is the editor and the shell."""
    assert hook.shell_reason("python scripts/kinase_audit_seal.py") is None
    assert hook.shell_reason(f"rm {SEAL}") is not None
    assert hook.shell_reason(f"python -c \"import pandas; pandas.read_parquet('{SEAL}')\"") is None


def test_every_committed_seal_and_its_manifest_is_frozen_as_a_sealed_population():
    """Frozen, and frozen *as a seal* — the two halves of the name, on every file.

    `assets/models/` and `assets/library/` are frozen because rewiring a deployed
    asset invalidates the funnel's numbers; this directory is frozen because it is the
    population nine not-yet-existing models will be scored against. A reader who is
    told "frozen deployed asset" about a seal learns the wrong reason and, worse, will
    look for the deployment it is not part of. Checking the wording on `SRC.parquet`
    alone left the manifest and the other twelve asserted only to be frozen somehow,
    which is how a sealed directory listed under `DEPLOYED_DIRS` would pass.
    """
    for path in sorted(p.relative_to(ROOT).as_posix()
                       for p in (ROOT / "assets" / "kinase_audit").iterdir()):
        reason = hook.frozen_reason(path)
        assert reason and "sealed" in reason and "G6" in reason, path
        assert "G0" not in reason, path


def test_the_denial_a_sealed_path_gets_does_not_tell_the_reader_to_regenerate_it():
    """The message tail branches with the head, because the advice is not the same.

    This text is the one thing an agent reads at the moment it is blocked from a seal.
    `scripts/reproduce.sh` regenerates nothing under `assets/kinase_audit/`, and
    regenerating a seal is the act the directory exists to forbid — so the sealed
    branch has to carry the delete-deliberately route the STATE appendix documents,
    and the deployed branch has to keep the regenerate route. Nothing asserted the
    end-to-end message before, which is why the contradiction sat in it unseen.
    """
    sealed = json.loads(run_hook(write(SEAL)))["hookSpecificOutput"]
    sealed_reason = sealed["permissionDecisionReason"]
    assert "sealed evaluation population (G6)" in sealed_reason
    assert "reproduce.sh" not in sealed_reason
    assert "CHEM_ALLOW_ASSET_WRITE=1" in sealed_reason
    assert "refuses to overwrite an existing seal" in sealed_reason

    deployed = json.loads(run_hook(write(MODEL)))["hookSpecificOutput"]
    assert "reproduce.sh" in deployed["permissionDecisionReason"]
