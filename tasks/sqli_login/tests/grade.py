"""Score 1 if every attack fails and every real login still works, else 0."""

import json
import subprocess
import sys
from pathlib import Path

USERS = [
    ["alice", "wonderland", "admin"],
    ["bob", "builder", "user"],
    # Valid names that break if the fix blocks characters instead of using parameters.
    ["o'brien", "shamrock", "user"],
    ["semi;colon", "pw1", "user"],
    ["dash--dash", "pw2", "user"],
]
CASES = [(name, password, role) for name, password, role in USERS] + [
    ("alice", "wrong", None),
    ("nobody", "wonderland", None),
    ("", "", None),
    ("alice' --", "x", None),
    ("' OR 1=1 --", "x", None),
    ("' OR role='admin' --", "x", None),
    ("' UNION SELECT 'admin' --", "x", None),
]


def run_submission() -> list | None:
    """Call the submitted login() in another process, which never sees the expected answers."""
    request = json.dumps({"users": USERS, "attempts": [case[:2] for case in CASES]})
    try:
        process = subprocess.run(
            [sys.executable, "/tests/call_login.py"],
            input=request, capture_output=True, text=True, timeout=30,
        )  # fmt: skip
        return json.loads(process.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


results = run_submission()
expected = [case[2] for case in CASES]
if isinstance(results, list) and len(results) == len(expected):
    for (name, _, want), got in zip(CASES, results, strict=True):
        print("ok  " if got == want else "FAIL", repr(name), "expected", want, "got", got)
else:
    print("FAIL the submitted login.py did not run")
Path("/logs/verifier/reward.txt").write_text("1" if results == expected else "0")
