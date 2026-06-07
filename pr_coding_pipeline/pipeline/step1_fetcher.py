#!/usr/bin/env python3
"""Collect merged PRs from GitHub that reference issues and have test changes.

Final version: Diversity optimized (shuffled repos, per-repo caps).

这个阶段负责真实 PR 数据入口：从 GitHub 抓 merged PR、过滤出带 issue 信号和
测试改动的样本，并保留 checkout 所需的 base/head/merge commit SHA。
后续 step2 才会把 files 拆成 test_patch/fix_patch。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Sequence
import random

import requests

GITHUB_API = "https://api.github.com"
MAX_RETRIES = 5
TIMEOUT_SEC = 30


def dedupe_preserve_order(items: Sequence[str]) -> List[str]:
    """Remove duplicate repo names while preserving user-provided priority order."""
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def parse_iso8601(s: str) -> datetime:
    """Parse GitHub UTC timestamp into timezone-aware datetime."""
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def to_iso8601(dt: datetime) -> str:
    """Format datetime for GitHub search query filters."""
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_session(token: str) -> requests.Session:
    """Create a GitHub API session with versioned headers and optional token."""
    sess = requests.Session()
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "pr-coding-pipeline/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    sess.headers.update(headers)
    return sess


def request_json(session: requests.Session, url: str, params: Optional[Dict] = None) -> object:
    """GET JSON with retry handling for network errors, rate limits, and 5xx responses."""
    retry = 0
    while True:
        try:
            resp = session.get(url, params=params, timeout=TIMEOUT_SEC)
        except requests.exceptions.RequestException as e:
            retry += 1
            if retry > MAX_RETRIES:
                raise RuntimeError(f"Network error retry exhausted: {url} -> {e}") from e
            wait_sec = min(60, 2 ** retry)
            print(f"[api] Network error. Retrying in {wait_sec}s... ({retry}/{MAX_RETRIES})")
            time.sleep(wait_sec)
            continue

        if resp.status_code in (200, 201):
            return resp.json()

        if resp.status_code == 401:
            raise RuntimeError(
                "HTTP 401 Unauthorized from GitHub API. "
                "Please check GITHUB_TOKEN is valid and has not expired."
            )

        if resp.status_code in (403, 429):
            # Respect GitHub rate-limit reset when provided; otherwise exponential backoff.
            reset_at = resp.headers.get("X-RateLimit-Reset")
            if reset_at and reset_at.isdigit():
                wait_sec = max(1, int(reset_at) - int(time.time()) + 1)
            else:
                wait_sec = min(60, 2 ** retry)
            print(f"[api] Rate limit hit. Waiting {wait_sec}s...")
            time.sleep(wait_sec)
            retry += 1
            if retry > MAX_RETRIES:
                raise RuntimeError(f"Rate limit retry exhausted: {url}")
            continue

        if 500 <= resp.status_code < 600:
            retry += 1
            if retry > MAX_RETRIES:
                raise RuntimeError(f"Server error {resp.status_code}: {url} -> {resp.text[:300]}")
            time.sleep(min(60, 2 ** retry))
            continue

        raise RuntimeError(f"HTTP {resp.status_code}: {url} -> {resp.text[:500]}")


def get_pr_details(
    session: requests.Session,
    repo: str,
    number: int,
    repo_stars: int,
    include_discussion_bodies: bool = False,
) -> Dict:
    """Fetch one PR's metadata and changed files in the normalized row shape."""
    pr_url = f"{GITHUB_API}/repos/{repo}/pulls/{number}"
    pr = request_json(session, pr_url)
    
    # Ensure we have the essential commit SHAs for checkout/F2P verification.
    base_sha = (pr.get("base") or {}).get("sha") or ""
    head_sha = (pr.get("head") or {}).get("sha") or ""
    merge_commit_sha = pr.get("merge_commit_sha") or ""
    
    # If merge_commit_sha is missing, use head_sha as fallback. Some repos disable merge commits
    # or return null for old PRs; keeping a fallback avoids dropping otherwise useful samples.
    if not merge_commit_sha and head_sha:
        merge_commit_sha = head_sha

    files: List[Dict] = []
    page = 1
    while True:
        # GitHub paginates changed files at 100/page. File patches are needed for step2 splitting.
        page_files = request_json(
            session,
            f"{pr_url}/files",
            params={"per_page": 100, "page": page},
        )
        if not isinstance(page_files, list) or not page_files:
            break
        files.extend(page_files)
        if len(page_files) < 100:
            break
        page += 1

    comments: List[Dict] = []
    reviews: List[Dict] = []
    if include_discussion_bodies:
        # Optional because comments/reviews cost extra API calls and are usually not needed
        # for the current patch-pair pipeline.
        comments_resp = request_json(session, f"{pr_url}/comments", params={"per_page": 100})
        reviews_resp = request_json(session, f"{pr_url}/reviews", params={"per_page": 100})
        if isinstance(comments_resp, list):
            comments = comments_resp
        if isinstance(reviews_resp, list):
            reviews = reviews_resp

    return {
        "repo": repo,
        "repo_stars": repo_stars,
        "pr_number": pr["number"],
        "id": pr["id"],
        "title": pr.get("title") or "",
        "body": pr.get("body") or "",
        "state": pr.get("state"),
        "merged": bool(pr.get("merged")),
        "merged_at": pr.get("merged_at"),
        "created_at": pr.get("created_at"),
        "updated_at": pr.get("updated_at"),
        "closed_at": pr.get("closed_at"),
        "author": (pr.get("user") or {}).get("login"),
        "base_ref": (pr.get("base") or {}).get("ref"),
        "base_sha": base_sha,
        "head_ref": (pr.get("head") or {}).get("ref"),
        "head_sha": head_sha,
        "merge_commit_sha": merge_commit_sha,
        "additions": pr.get("additions", 0),
        "deletions": pr.get("deletions", 0),
        "changed_files": pr.get("changed_files", 0),
        "comments_count": pr.get("comments", 0),
        "review_comments_count": pr.get("review_comments", 0),
        "commits_count": pr.get("commits", 0),
        "labels": [x.get("name") for x in pr.get("labels", []) if x.get("name")],
        "files": [
            # Keep compact file metadata plus patch text; the raw GitHub payload is much larger.
            {
                "filename": f.get("filename"),
                "status": f.get("status"),
                "additions": f.get("additions", 0),
                "deletions": f.get("deletions", 0),
                "changes": f.get("changes", 0),
                "patch": f.get("patch") or "",
            }
            for f in files
        ],
        "comments": [
            {
                "user": (c.get("user") or {}).get("login"),
                "body": c.get("body") or "",
            }
            for c in comments
            if isinstance(c, dict)
        ],
        "reviews": [
            {
                "user": (r.get("user") or {}).get("login"),
                "state": r.get("state"),
                "body": r.get("body") or "",
            }
            for r in reviews
            if isinstance(r, dict)
        ],
        "html_url": pr.get("html_url"),
    }


def load_seen_and_counts(output_path: str) -> Tuple[set[int], Dict[str, int]]:
    """Load existing output so interrupted collection can resume without duplicates."""
    seen: set[int] = set()
    counts: Dict[str, int] = {}
    if not os.path.exists(output_path):
        return seen, counts
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            pr_id = obj.get("id")
            if isinstance(pr_id, int):
                seen.add(pr_id)
            repo = obj.get("repo")
            if repo:
                counts[repo] = counts.get(repo, 0) + 1
    return seen, counts


def has_linked_issue_signal(pr: Dict) -> bool:
    """Detect whether a PR likely references a tracked issue."""
    body = (pr.get("body") or "").lower()
    title = (pr.get("title") or "").lower()
    linked_issue_pattern = r"(close|closes|closed|fix|fixes|fixed|resolve|resolves|resolved)\s+#\d+"
    return bool(re.search(linked_issue_pattern, body) or re.search(linked_issue_pattern, title))


def has_test_file_change(files: List[Dict]) -> bool:
    """Return whether a PR touches tests, which provides executable supervision."""
    for f in files:
        name = (f.get("filename") or "").lower()
        if (
            "test" in name
            or name.endswith("_test.py")
            or name.endswith("test_.py")
            or name.endswith("conftest.py")
        ):
            return True
    return False


def is_high_quality_pr(rec: Dict, max_changed_files: int, max_total_changes: int) -> Tuple[bool, str]:
    """Apply cheap quality filters before storing a PR for later expensive stages."""
    files = rec.get("files") or []
    if not isinstance(files, list) or not files:
        return False, "no_files"
    if int(rec.get("changed_files", 0) or 0) > max_changed_files:
        # Very broad PRs are noisy and hard to turn into focused agent tasks.
        return False, "too_many_files"
    total_changes = int(rec.get("additions", 0) or 0) + int(rec.get("deletions", 0) or 0)
    if total_changes > max_total_changes:
        return False, "too_many_changes"
    if not has_linked_issue_signal(rec):
        # Without issue/task signal, the model sees a patch without a clear user goal.
        return False, "no_issue_signal"
    if not has_test_file_change(files):
        # Tests make the sample more verifiable and useful for F2P-style training data.
        return False, "no_test_change"
    return True, "ok"


def get_repo_meta(session: requests.Session, repo: str) -> Tuple[int, str]:
    """Fetch repository stars and default branch; failure should not kill collection."""
    try:
        meta = request_json(session, f"{GITHUB_API}/repos/{repo}")
        if isinstance(meta, dict):
            return (
                int(meta.get("stargazers_count", 0) or 0),
                str(meta.get("default_branch") or "").strip(),
            )
    except Exception:
        pass
    return 0, ""


def discover_top_python_repos(session: requests.Session, min_stars: int, max_repos: int, active_within_days: int) -> List[str]:
    """Discover active popular Python repositories as a seed list."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=active_within_days)
    query = f"language:Python stars:>={min_stars} pushed:>{to_iso8601(cutoff)}"
    url = f"{GITHUB_API}/search/repositories"
    params = {"q": query, "sort": "stars", "order": "desc", "per_page": min(100, max_repos)}
    data = request_json(session, url, params=params)
    if not isinstance(data, dict):
        return []
    items = data.get("items", [])
    return [item["full_name"] for item in items if "full_name" in item][:max_repos]


def iter_repo_pr_summaries(
    session: requests.Session,
    repo: str,
    start_date: datetime,
    end_date: datetime,
    base_ref: str = "",
) -> Iterable[Dict]:
    """Yield merged PR summaries within a date window, newest first."""
    page = 1
    while True:
        params = {
            "state": "closed",
            "sort": "updated",
            "direction": "desc",
            "per_page": 100,
            "page": page,
        }
        if base_ref:
            params["base"] = base_ref
        items = request_json(
            session,
            f"{GITHUB_API}/repos/{repo}/pulls",
            params=params,
        )
        if not isinstance(items, list) or not items:
            break
        for it in items:
            if not it.get("merged_at"):
                continue
            merged_at = parse_iso8601(it["merged_at"])
            if merged_at < start_date:
                # Results are sorted desc by update time; once merged_at is too old,
                # later pages are unlikely to recover useful in-window PRs.
                return
            if merged_at <= end_date:
                yield it
        if len(items) < 100:
            break
        page += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-file", type=str, default=None)
    ap.add_argument("--repos", type=str, default=None)
    ap.add_argument("--discover-python-repos", action="store_true")
    ap.add_argument("--min-stars", type=int, default=1000)
    ap.add_argument("--max-repos", type=int, default=80)
    ap.add_argument("--active-within-days", type=int, default=730)
    ap.add_argument("--start-date", type=str, required=True)
    ap.add_argument("--end-date", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--max-prs-per-repo", type=int, default=30)
    ap.add_argument("--target-count", type=int, default=500)
    ap.add_argument("--max-changed-files", type=int, default=25)
    ap.add_argument("--max-total-changes", type=int, default=1000)
    ap.add_argument("--shuffle-repos", action="store_true")
    ap.add_argument(
        "--high-cap-repos",
        type=str,
        default="",
        help="Comma-separated repo substrings that get a higher per-repo cap (e.g. 'transformers,pytorch')",
    )
    ap.add_argument("--high-cap-limit", type=int, default=150, help="Per-repo cap for high-cap repos")
    ap.add_argument(
        "--include-discussion-bodies",
        action="store_true",
        help="Fetch full issue comment/review bodies for each PR (slower, usually unnecessary)",
    )
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    session = make_session(token)
    
    repos = []
    if args.repos:
        # Explicit repos are useful for targeted collection.
        repos.extend([r.strip() for r in args.repos.split(",") if r.strip()])
    if args.repos_file:
        # Repo files make experiments reproducible across runs.
        repos.extend([r.strip() for r in Path(args.repos_file).read_text().splitlines() if r.strip()])
    if args.discover_python_repos:
        # Discovery broadens coverage when no curated repo list is available.
        repos.extend(discover_top_python_repos(session, args.min_stars, args.max_repos, args.active_within_days))
    
    repos = dedupe_preserve_order(repos)
    if args.shuffle_repos:
        random.shuffle(repos)

    seen_ids, repo_counts = load_seen_and_counts(args.output)
    total_written = len(seen_ids)
    
    start_dt = parse_iso8601(args.start_date)
    end_dt = parse_iso8601(args.end_date)
    
    with open(args.output, "a", encoding="utf-8") as out:
        for repo in repos:
            if total_written >= args.target_count:
                break
            
            # Dynamic cap: allow higher caps for specified repos while preserving diversity
            # across the rest of the collection.
            repo_cap = args.max_prs_per_repo
            high_cap_keywords = [k.strip().lower() for k in args.high_cap_repos.split(",") if k.strip()]
            if any(kw in repo.lower() for kw in high_cap_keywords):
                repo_cap = args.high_cap_limit
            
            cur_repo_count = repo_counts.get(repo, 0)
            if cur_repo_count >= repo_cap:
                print(f"[skip] {repo} already has {cur_repo_count} PRs (cap {repo_cap})")
                continue

            repo_stars, default_branch = get_repo_meta(session, repo)
            branch_text = default_branch or "<any>"
            print(f"[collect] {repo} (stars: {repo_stars}, default_branch: {branch_text})")

            try:
                for summary in iter_repo_pr_summaries(
                    session,
                    repo,
                    start_dt,
                    end_dt,
                    base_ref=default_branch,
                ):
                    if total_written >= args.target_count or cur_repo_count >= repo_cap:
                        break

                    pr_id = summary["id"]
                    if pr_id in seen_ids:
                        # Resume-safe dedupe across interrupted runs.
                        continue

                    try:
                        full = get_pr_details(
                            session,
                            repo,
                            summary["number"],
                            repo_stars,
                            include_discussion_bodies=args.include_discussion_bodies,
                        )
                        ok, reason = is_high_quality_pr(full, args.max_changed_files, args.max_total_changes)
                        if ok:
                            # Write immediately and flush so long collection jobs can be resumed.
                            out.write(json.dumps(full, ensure_ascii=False) + "\n")
                            out.flush()
                            seen_ids.add(pr_id)
                            total_written += 1
                            cur_repo_count += 1
                            repo_counts[repo] = cur_repo_count
                            print(f"  [+] PR #{full['pr_number']} saved. Total: {total_written}")
                    except Exception as e:
                        print(f"  [!] Failed PR #{summary['number']}: {e}")
                        time.sleep(1)
            except Exception as e:
                print(f"[warn] Skip repo {repo} due to repeated API/network failures: {e}")
                time.sleep(2)
                continue

if __name__ == "__main__":
    main()
