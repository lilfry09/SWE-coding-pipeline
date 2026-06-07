from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_patch_pairs  # noqa: E402
import checkout_repos  # noqa: E402
import build_context  # noqa: E402
import filter_verified_tasks  # noqa: E402
import run_dual_exec  # noqa: E402


@pytest.mark.parametrize(
    "path",
    [
        "tests/unit/test_foo.py",
        "pkg/tests/test_foo.py",
        "test_foo.py",
        "foo_test.py",
        "tests/conftest.py",
        "src/components/button.spec.ts",
    ],
)
def test_is_test_file_accepts_explicit_test_paths(path: str) -> None:
    assert build_patch_pairs.is_test_file(path)


@pytest.mark.parametrize(
    "path",
    [
        "localstack-core/localstack/services/stepfunctions/asl/component/test_state/state/common.py",
        "localstack-core/localstack/services/stepfunctions/backend/test_state/execution.py",
        "localstack-core/localstack/testing/config.py",
        "docs/spec.md",
    ],
)
def test_is_test_file_rejects_production_paths_with_test_substrings(path: str) -> None:
    assert not build_patch_pairs.is_test_file(path)


def test_split_test_fix_keeps_localstack_test_state_in_fix_patch() -> None:
    files = [
        {
            "filename": "localstack-core/localstack/services/stepfunctions/backend/test_state/execution.py",
            "patch": "@@ -1 +1 @@\n-old\n+new",
        },
        {
            "filename": "tests/aws/services/stepfunctions/v2/test_state/test_scenarios.py",
            "patch": "@@ -1 +1 @@\n-old\n+new",
        },
    ]

    test_patch, fix_patch = build_patch_pairs.split_test_fix(files)

    assert [item["filename"] for item in test_patch] == [
        "tests/aws/services/stepfunctions/v2/test_state/test_scenarios.py"
    ]
    assert [item["filename"] for item in fix_patch] == [
        "localstack-core/localstack/services/stepfunctions/backend/test_state/execution.py"
    ]


def test_suggested_test_command_extracts_markdown_checkbox_pytest() -> None:
    obj = {
        "issue_text": "- [x] Unit tests: `pytest tests/foo/test_bar.py`",
        "test_patch": [],
    }

    assert run_dual_exec.suggested_test_command(obj) == "pytest tests/foo/test_bar.py"


def test_suggested_test_command_uses_only_pytest_collectable_python_files() -> None:
    obj = {
        "issue_text": "",
        "test_patch": [
            {"filename": "tests/foo/test_bar.snapshot.json"},
            {"filename": "tests/foo/test_bar.validation.json"},
            {"filename": "tests/foo/test_bar.py"},
            {"filename": "tests/foo/conftest.py"},
        ],
    }

    assert run_dual_exec.suggested_test_command(obj) == "python -m pytest tests/foo/test_bar.py"


def test_setup_task_workspace_builds_base_test_and_base_test_fix_states(monkeypatch, tmp_path) -> None:
    calls = []

    monkeypatch.setattr(checkout_repos, "clone_repo", lambda *args, **kwargs: calls.append(("clone",)) or True)
    monkeypatch.setattr(
        checkout_repos,
        "fetch_commit",
        lambda _repo_dir, commit_sha: calls.append(("fetch", commit_sha)) or True,
    )
    monkeypatch.setattr(
        checkout_repos,
        "checkout_to_commit",
        lambda _source_dir, target_dir, commit_sha: calls.append(("checkout", target_dir.name, commit_sha)) or True,
    )
    monkeypatch.setattr(
        checkout_repos,
        "apply_patch",
        lambda repo_dir, patch_items: calls.append(
            ("apply", repo_dir.name, tuple(item["filename"] for item in patch_items))
        )
        or True,
    )

    result = checkout_repos.setup_task_workspace(
        task_id="owner/repo#1",
        repo="owner/repo",
        base_sha="base",
        head_sha="head",
        test_patch=[{"filename": "tests/test_bug.py", "patch": "@@ -1 +1 @@"}],
        fix_patch=[{"filename": "src/bug.py", "patch": "@@ -1 +1 @@"}],
        workspace_root=tmp_path / "workspaces",
        cache_dir=tmp_path / "cache",
        buggy_subdir="buggy",
        fixed_subdir="fixed",
    )

    assert result is not None
    assert result["status"] == "success"
    assert ("fetch", "head") not in calls
    assert calls[-5:] == [
        ("checkout", "buggy", "base"),
        ("apply", "buggy", ("tests/test_bug.py",)),
        ("checkout", "fixed", "base"),
        ("apply", "fixed", ("tests/test_bug.py",)),
        ("apply", "fixed", ("src/bug.py",)),
    ]


def test_f2p_verification_requires_executed_status() -> None:
    row = {
        "execution_status": "missing_checkout",
        "buggy": {"exit_code": 1},
        "fixed": {"exit_code": 0},
    }

    result = filter_verified_tasks.f2p_verification(row)

    assert result["f2p_pass"] is False
    assert result["reason"] == "not_executed"


def test_context_builder_adds_repo_tree_relevant_distractors_and_evidence(tmp_path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "src").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "src" / "bug.py").write_text("def bug():\n    return 1\n", encoding="utf-8")
    (repo_dir / "src" / "helper.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
    (repo_dir / "tests" / "test_bug.py").write_text("from src.bug import bug\n", encoding="utf-8")

    row = {
        "id": "owner/repo#1",
        "repo": "owner/repo",
        "buggy_dir": str(repo_dir),
        "issue_text": "bug should return 2",
        "run_command": "python -m pytest tests/test_bug.py",
        "buggy": {"stdout": "AssertionError: 1 != 2", "exit_code": 1},
        "fixed": {"exit_code": 0},
        "test_patch": [{"filename": "tests/test_bug.py", "patch": "@@ -1 +1 @@"}],
        "fix_patch": [{"filename": "src/bug.py", "patch": "@@ -1 +1 @@"}],
        "verification": {"f2p_pass": True},
    }

    enriched = build_context.enrich_context(row, max_distractors=2)

    assert "src/bug.py" in enriched["repo_tree"]
    assert [item["path"] for item in enriched["relevant_files"]] == ["src/bug.py"]
    assert enriched["relevant_files"][0]["content"].startswith("def bug")
    assert any(item["path"] == "src/helper.py" for item in enriched["distractor_files"])
    evidence_types = [item["type"] for item in enriched["evidence_chain"]]
    assert evidence_types[:3] == ["issue", "failing_log", "relevant_file"]
