"""Regression tests for the dependency audit baseline."""

import json
import subprocess
import sys

import pytest

from scripts import dependency_audit_gate as gate


@pytest.mark.parametrize(
    ("version", "advisory", "fixes", "expected"),
    [
        ("1.0", "CVE-A", [], 0),
        ("1.0", "CVE-A", ["1.1"], 1),
        ("1.0", "CVE-A", None, 1),
        ("1.1", "CVE-A", [], 1),
        ("1.0", "CVE-B", [], 1),
    ],
)
def test_exception_only_covers_exact_unpatched_finding(
    tmp_path, monkeypatch, version, advisory, fixes, expected
):
    """Reject other advisories, changed versions and expired exceptions."""
    baseline = tmp_path / "baseline.json"
    entry = {"name": "example", "version": "1.0", "id": "CVE-A"}
    baseline.write_text(json.dumps({"vulnerabilities": [entry]}), encoding="utf-8")
    finding = {"id": advisory}
    if fixes is not None:
        finding["fix_versions"] = fixes
    dep = {"name": "example", "version": version, "vulns": [finding]}
    result = subprocess.CompletedProcess(
        ["pip-audit"], 1, stdout=json.dumps({"dependencies": [dep]}), stderr=""
    )
    monkeypatch.setattr(gate, "run_pip_audit", lambda: result)
    monkeypatch.setattr(
        sys, "argv", ["audit", "--baseline", str(baseline), "--source", "environment"]
    )
    assert gate.main() == expected


def test_default_audit_includes_jupyter(tmp_path):
    """Notebook dependencies such as Soup Sieve must stay in the CI audit."""
    lock = tmp_path / "poetry.lock"
    lock.write_text(
        '[[package]]\nname = "soupsieve"\nversion = "4.1.6"\ngroups = ["jupyter"]\n',
        encoding="utf-8",
    )
    assert gate.build_lock_requirements(lock, set(gate.DEFAULT_GROUPS)) == [
        "soupsieve==4.1.6"
    ]
