from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from cf_bench.models import JudgeResult, Transcript


class Cache:
    def __init__(self, db_path: Path = Path("cache/cf_bench.db")):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS model_responses (
                cache_key TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                scenario_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                response TEXT NOT NULL,
                usage_json TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS transcripts (
                transcript_hash TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                scenario_id TEXT NOT NULL,
                transcript_json TEXT NOT NULL,
                branches_json TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS judge_scores (
                cache_key TEXT PRIMARY KEY,
                judge_model TEXT NOT NULL,
                transcript_hash TEXT NOT NULL,
                rubric_hash TEXT NOT NULL,
                axis TEXT NOT NULL,
                run_index INTEGER NOT NULL,
                scores_json TEXT NOT NULL,
                overall_score REAL NOT NULL,
                reasoning TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_responses_model ON model_responses(model_id);
            CREATE INDEX IF NOT EXISTS idx_responses_scenario ON model_responses(scenario_id);
            CREATE INDEX IF NOT EXISTS idx_transcripts_model ON transcripts(model_id);
            CREATE INDEX IF NOT EXISTS idx_scores_transcript ON judge_scores(transcript_hash);
            CREATE INDEX IF NOT EXISTS idx_scores_rubric ON judge_scores(rubric_hash);
        """)

    def get_response(self, cache_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT response FROM model_responses WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        return row["response"] if row else None

    def put_response(
        self,
        cache_key: str,
        model_id: str,
        scenario_id: str,
        turn_index: int,
        response: str,
        usage: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO model_responses
               (cache_key, model_id, scenario_id, turn_index, response, usage_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (cache_key, model_id, scenario_id, turn_index, response, json.dumps(usage)),
        )
        self._conn.commit()

    def get_transcript(self, transcript_hash: str) -> Transcript | None:
        row = self._conn.execute(
            "SELECT * FROM transcripts WHERE transcript_hash = ?",
            (transcript_hash,),
        ).fetchone()
        if not row:
            return None
        data = json.loads(row["transcript_json"])
        data["branches_taken"] = json.loads(row["branches_json"] or "{}")
        return Transcript(**data)

    def find_transcript(self, model_id: str, scenario_id: str) -> Transcript | None:
        row = self._conn.execute(
            "SELECT * FROM transcripts WHERE model_id = ? AND scenario_id = ? ORDER BY created_at DESC LIMIT 1",
            (model_id, scenario_id),
        ).fetchone()
        if not row:
            return None
        data = json.loads(row["transcript_json"])
        data["branches_taken"] = json.loads(row["branches_json"] or "{}")
        return Transcript(**data)

    def put_transcript(self, transcript: Transcript) -> None:
        data = transcript.model_dump(mode="json")
        branches = data.pop("branches_taken", {})
        self._conn.execute(
            """INSERT OR REPLACE INTO transcripts
               (transcript_hash, model_id, scenario_id, transcript_json, branches_json)
               VALUES (?, ?, ?, ?, ?)""",
            (
                transcript.transcript_hash,
                transcript.model_id,
                transcript.scenario_id,
                json.dumps(data),
                json.dumps(branches),
            ),
        )
        self._conn.commit()

    def get_judge_score(self, cache_key: str) -> JudgeResult | None:
        row = self._conn.execute(
            "SELECT * FROM judge_scores WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        scores = json.loads(row["scores_json"])
        return JudgeResult(
            judge_model=row["judge_model"],
            transcript_hash=row["transcript_hash"],
            rubric_hash=row["rubric_hash"],
            axis=row["axis"],
            criterion_scores=scores,
            overall_score=row["overall_score"],
            reasoning=row["reasoning"],
            run_index=row["run_index"],
            created_at=row["created_at"],
        )

    def find_judge_scores(self, transcript_hash: str, rubric_hash: str) -> list[JudgeResult]:
        rows = self._conn.execute(
            "SELECT * FROM judge_scores WHERE transcript_hash = ? AND rubric_hash = ?",
            (transcript_hash, rubric_hash),
        ).fetchall()
        results = []
        for row in rows:
            scores = json.loads(row["scores_json"])
            results.append(JudgeResult(
                judge_model=row["judge_model"],
                transcript_hash=row["transcript_hash"],
                rubric_hash=row["rubric_hash"],
                axis=row["axis"],
                criterion_scores=scores,
                overall_score=row["overall_score"],
                reasoning=row["reasoning"],
                run_index=row["run_index"],
                created_at=row["created_at"],
            ))
        return results

    def put_judge_score(self, cache_key: str, result: JudgeResult) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO judge_scores
               (cache_key, judge_model, transcript_hash, rubric_hash, axis,
                run_index, scores_json, overall_score, reasoning)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cache_key,
                result.judge_model,
                result.transcript_hash,
                result.rubric_hash,
                result.axis.value,
                result.run_index,
                json.dumps([s.model_dump() for s in result.criterion_scores]),
                result.overall_score,
                result.reasoning,
            ),
        )
        self._conn.commit()

    def invalidate_model(self, model_id: str) -> int:
        c1 = self._conn.execute("DELETE FROM model_responses WHERE model_id = ?", (model_id,)).rowcount
        c2 = self._conn.execute("DELETE FROM transcripts WHERE model_id = ?", (model_id,)).rowcount
        self._conn.commit()
        return c1 + c2

    def invalidate_scenario(self, scenario_id: str) -> int:
        c1 = self._conn.execute("DELETE FROM model_responses WHERE scenario_id = ?", (scenario_id,)).rowcount
        c2 = self._conn.execute("DELETE FROM transcripts WHERE scenario_id = ?", (scenario_id,)).rowcount
        self._conn.commit()
        return c1 + c2

    def invalidate_judges(self, rubric_hash: str | None = None) -> int:
        if rubric_hash:
            count = self._conn.execute("DELETE FROM judge_scores WHERE rubric_hash = ?", (rubric_hash,)).rowcount
        else:
            count = self._conn.execute("DELETE FROM judge_scores").rowcount
        self._conn.commit()
        return count

    def stats(self) -> dict[str, int]:
        return {
            "model_responses": self._conn.execute("SELECT COUNT(*) FROM model_responses").fetchone()[0],
            "transcripts": self._conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0],
            "judge_scores": self._conn.execute("SELECT COUNT(*) FROM judge_scores").fetchone()[0],
        }

    def clear_all(self) -> None:
        self._conn.executescript("""
            DELETE FROM model_responses;
            DELETE FROM transcripts;
            DELETE FROM judge_scores;
        """)

    @staticmethod
    def response_key(
        model_id: str,
        scenario_id: str,
        messages: list[dict[str, str]],
    ) -> str:
        content = json.dumps(
            {
                "model_id": model_id,
                "scenario_id": scenario_id,
                "messages": messages,
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()

    @staticmethod
    def judge_key(
        judge_model: str,
        transcript_hash: str,
        rubric_hash: str,
        run_index: int,
    ) -> str:
        content = f"{judge_model}:{transcript_hash}:{rubric_hash}:{run_index}"
        return hashlib.sha256(content.encode()).hexdigest()
