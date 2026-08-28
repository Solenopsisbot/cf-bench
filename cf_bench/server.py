"""Minimal HTTP server for the ComputerFriend Bench web UI.

No framework dependencies -- just stdlib http.server, sqlite3, and json.
Serves a single-page app from templates/app.html and a handful of JSON
API endpoints that read directly from the SQLite cache database.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from functools import lru_cache
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


DB_PATH = Path(__file__).parent.parent / "cache" / "cf_bench.db"
TEMPLATE_PATH = Path(__file__).parent / "templates" / "app.html"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _json_response(handler: "BenchHandler", data: Any, status: int = 200) -> None:
    body = json.dumps(data).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _html_response(handler: "BenchHandler", html: str, status: int = 200) -> None:
    body = html.encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _get_leaderboard(conn: sqlite3.Connection) -> list[dict]:
    """Compute the leaderboard from judge_scores + transcripts."""
    rows = conn.execute("""
        SELECT t.model_id, js.axis, js.overall_score
        FROM judge_scores js
        JOIN transcripts t ON js.transcript_hash = t.transcript_hash
    """).fetchall()

    if not rows:
        return []

    # Group by (model, axis) -> list of scores
    by_model_axis: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        by_model_axis[(r["model_id"], r["axis"])].append(r["overall_score"])

    # Aggregate: mean per (model, axis)
    model_axes: dict[str, dict[str, float]] = defaultdict(dict)
    for (model_id, axis), scores in by_model_axis.items():
        model_axes[model_id][axis] = round(sum(scores) / len(scores), 2)

    # Build leaderboard
    import statistics
    leaderboard = []
    for model_id, axes in model_axes.items():
        composite = round(statistics.mean(axes.values()), 2) if axes else 0.0
        leaderboard.append({
            "model_id": model_id,
            "composite_score": composite,
            "axes": axes,
        })

    leaderboard.sort(key=lambda x: x["composite_score"], reverse=True)
    for i, entry in enumerate(leaderboard, 1):
        entry["rank"] = i

    return leaderboard


def _get_models(conn: sqlite3.Connection) -> list[dict]:
    """List all models that have transcripts, with display info from config."""
    rows = conn.execute("""
        SELECT DISTINCT model_id FROM transcripts ORDER BY model_id
    """).fetchall()
    return [{"id": r["model_id"]} for r in rows]


def _get_scenarios(conn: sqlite3.Connection) -> list[dict]:
    """List all scenarios that have transcripts."""
    rows = conn.execute("""
        SELECT DISTINCT scenario_id FROM transcripts ORDER BY scenario_id
    """).fetchall()
    return [{"id": r["scenario_id"]} for r in rows]


def _get_transcripts_for_model(conn: sqlite3.Connection, model_id: str) -> list[dict]:
    """Get all transcripts for a model."""
    rows = conn.execute("""
        SELECT transcript_hash, model_id, scenario_id, transcript_json, branches_json, created_at
        FROM transcripts
        WHERE model_id = ?
        ORDER BY scenario_id
    """, (model_id,)).fetchall()

    results = []
    for r in rows:
        data = json.loads(r["transcript_json"])
        branches = json.loads(r["branches_json"] or "{}")
        results.append({
            "transcript_hash": r["transcript_hash"],
            "model_id": r["model_id"],
            "scenario_id": r["scenario_id"],
            "turns": data.get("turns", []),
            "branches_taken": branches,
            "created_at": r["created_at"],
        })
    return results


def _get_transcript(conn: sqlite3.Connection, model_id: str, scenario_id: str) -> dict | None:
    """Get a specific transcript."""
    row = conn.execute("""
        SELECT transcript_hash, model_id, scenario_id, transcript_json, branches_json, created_at
        FROM transcripts
        WHERE model_id = ? AND scenario_id = ?
        ORDER BY created_at DESC LIMIT 1
    """, (model_id, scenario_id)).fetchone()

    if not row:
        return None

    data = json.loads(row["transcript_json"])
    branches = json.loads(row["branches_json"] or "{}")

    # Also fetch judge scores for this transcript
    score_rows = conn.execute("""
        SELECT axis, overall_score, reasoning, run_index
        FROM judge_scores
        WHERE transcript_hash = ?
        ORDER BY axis, run_index
    """, (row["transcript_hash"],)).fetchall()

    scores_by_axis: dict[str, list[dict]] = defaultdict(list)
    for sr in score_rows:
        scores_by_axis[sr["axis"]].append({
            "overall_score": sr["overall_score"],
            "reasoning": sr["reasoning"],
            "run_index": sr["run_index"],
        })

    return {
        "transcript_hash": row["transcript_hash"],
        "model_id": row["model_id"],
        "scenario_id": row["scenario_id"],
        "turns": data.get("turns", []),
        "branches_taken": branches,
        "created_at": row["created_at"],
        "scores": dict(scores_by_axis),
    }


def _get_scenario_comparison(conn: sqlite3.Connection, scenario_id: str) -> list[dict]:
    """Get all transcripts for a given scenario across models."""
    rows = conn.execute("""
        SELECT transcript_hash, model_id, scenario_id, transcript_json, branches_json, created_at
        FROM transcripts
        WHERE scenario_id = ?
        ORDER BY model_id
    """, (scenario_id,)).fetchall()

    results = []
    for r in rows:
        data = json.loads(r["transcript_json"])
        branches = json.loads(r["branches_json"] or "{}")

        # Get scores
        score_rows = conn.execute("""
            SELECT axis, overall_score
            FROM judge_scores
            WHERE transcript_hash = ?
        """, (r["transcript_hash"],)).fetchall()

        scores_by_axis: dict[str, list[float]] = defaultdict(list)
        for sr in score_rows:
            scores_by_axis[sr["axis"]].append(sr["overall_score"])

        avg_scores = {
            axis: round(sum(vals) / len(vals), 2)
            for axis, vals in scores_by_axis.items()
        }

        results.append({
            "transcript_hash": r["transcript_hash"],
            "model_id": r["model_id"],
            "scenario_id": r["scenario_id"],
            "turns": data.get("turns", []),
            "branches_taken": branches,
            "created_at": r["created_at"],
            "scores": avg_scores,
        })
    return results


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class BenchHandler(BaseHTTPRequestHandler):
    """Handles HTTP requests for the bench UI."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quieter logging -- just method + path
        if args:
            print(f"  {args[0]}")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/":
            self._serve_app()
        elif path == "/api/leaderboard":
            self._api_leaderboard()
        elif path == "/api/models":
            self._api_models()
        elif path == "/api/scenarios":
            self._api_scenarios()
        elif path.startswith("/api/transcripts/"):
            parts = path.split("/")
            # /api/transcripts/<model_id>
            if len(parts) == 4:
                self._api_transcripts(parts[3])
            else:
                _json_response(self, {"error": "not found"}, 404)
        elif path.startswith("/api/transcript/"):
            parts = path.split("/")
            # /api/transcript/<model_id>/<scenario_id>
            if len(parts) == 5:
                self._api_transcript(parts[3], parts[4])
            else:
                _json_response(self, {"error": "not found"}, 404)
        elif path.startswith("/api/scenario/"):
            parts = path.split("/")
            # /api/scenario/<scenario_id>
            if len(parts) == 4:
                self._api_scenario_comparison(parts[3])
            else:
                _json_response(self, {"error": "not found"}, 404)
        else:
            _json_response(self, {"error": "not found"}, 404)

    def _serve_app(self) -> None:
        try:
            html = TEMPLATE_PATH.read_text()
            _html_response(self, html)
        except FileNotFoundError:
            _html_response(self, "<h1>Template not found</h1>", 500)

    def _api_leaderboard(self) -> None:
        conn = _connect()
        try:
            _json_response(self, _get_leaderboard(conn))
        finally:
            conn.close()

    def _api_models(self) -> None:
        conn = _connect()
        try:
            _json_response(self, _get_models(conn))
        finally:
            conn.close()

    def _api_scenarios(self) -> None:
        conn = _connect()
        try:
            _json_response(self, _get_scenarios(conn))
        finally:
            conn.close()

    def _api_transcripts(self, model_id: str) -> None:
        conn = _connect()
        try:
            _json_response(self, _get_transcripts_for_model(conn, model_id))
        finally:
            conn.close()

    def _api_transcript(self, model_id: str, scenario_id: str) -> None:
        conn = _connect()
        try:
            result = _get_transcript(conn, model_id, scenario_id)
            if result is None:
                _json_response(self, {"error": "not found"}, 404)
            else:
                _json_response(self, result)
        finally:
            conn.close()

    def _api_scenario_comparison(self, scenario_id: str) -> None:
        conn = _connect()
        try:
            _json_response(self, _get_scenario_comparison(conn, scenario_id))
        finally:
            conn.close()


def run_server(port: int = 8177) -> None:
    """Start the web UI server."""
    if not DB_PATH.exists():
        print(f"No database found at {DB_PATH}")
        print("Run 'cf-bench run' first to generate data.")
        return

    server = HTTPServer(("127.0.0.1", port), BenchHandler)
    print(f"\n  ComputerFriend Bench")
    print(f"  http://localhost:{port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()
