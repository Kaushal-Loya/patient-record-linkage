"""FastAPI service: POST /match, GET /entity/{id}, GET /health, GET /version.

/match runs the same normalise -> block (SQL, indexed) -> features -> model path as the batch
pipeline, so the online answer matches what was evaluated.
"""

from __future__ import annotations

import math
import subprocess
import time
from datetime import date
from functools import lru_cache

import polars as pl
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from prl import db
from prl.config import ROOT, settings
from prl.features import pair_features
from prl.logging import get_logger
from prl.model import PairModel
from prl.normalize import normalize_record

log = get_logger("prl.api")
app = FastAPI(
    title="Patient record linkage",
    version="0.1.0",
    description="Find the patient entity behind an incoming record. Synthetic data only.",
)


class MatchRequest(BaseModel):
    first_name: str | None = Field(None, max_length=100, examples=["Venky"])
    last_name: str | None = Field(None, max_length=100, examples=["Iyer"])
    dob: date | None = Field(None, description="ISO date, YYYY-MM-DD", examples=["1984-08-07"])
    gender: str | None = Field(None, pattern="^[MFmf]$")
    phone: str | None = Field(None, max_length=20, examples=["+91 98765 43210"])
    address: str | None = Field(None, max_length=300)
    pincode: str | None = Field(None, pattern=r"^\d{6}$")
    member_id: str | None = Field(None, max_length=20, description="full or masked member no.")
    source: str = Field("api", max_length=20)
    top_k: int = Field(5, ge=1, le=20)

    @field_validator("dob")
    @classmethod
    def dob_in_range(cls, v: date | None) -> date | None:
        if v and not (date(1900, 1, 1) <= v <= date.today()):
            raise ValueError("dob must be between 1900-01-01 and today")
        return v

    @model_validator(mode="after")
    def needs_identity(self) -> MatchRequest:
        if not (self.first_name or self.last_name):
            raise ValueError("at least one of first_name or last_name is required")
        return self


class Candidate(BaseModel):
    entity_id: str | None
    record_id: str
    score: float
    decision: str
    reasons: list[str]


class MatchResponse(BaseModel):
    matches: list[Candidate]
    candidates_considered: int
    model_version: str
    threshold: float
    elapsed_ms: float


@lru_cache(maxsize=1)
def get_model() -> PairModel:
    return PairModel.load(settings.model_dir)


@lru_cache(maxsize=1)
def git_sha() -> str:
    if settings.git_sha != "unknown":
        return settings.git_sha
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def reasons(f: dict) -> list[str]:
    out = []

    def yes(k):
        return f.get(k) == 1.0

    def no(k):
        return f.get(k) == 0.0

    if yes("dob_exact"):
        out.append("same date of birth")
    elif yes("dob_swap"):
        out.append("date of birth matches with day and month swapped")
    elif yes("dob_year_off1"):
        out.append("date of birth differs only in year (by one)")
    elif no("dob_exact"):
        out.append("date of birth differs")
    if yes("first_canon_eq"):
        out.append("same given name (after nickname mapping)")
    elif (f.get("first_jw") or 0) >= 0.9:
        out.append("given name spelled similarly")
    elif yes("initial_compat"):
        out.append("given-name initial matches")
    if (f.get("cross_jw") or 0) >= 0.9 and (f.get("first_jw") or 1) < 0.8:
        out.append("first and last names appear swapped")
    if yes("last_meta_eq"):
        out.append("surname sounds the same")
    elif no("last_meta_eq"):
        out.append("surname differs")
    for k, msg_yes, msg_no in (
        ("phone_eq", "same phone", "different phone"),
        ("member_eq", "member number suffix matches", "member number differs"),
        ("gender_eq", None, "gender differs"),
        ("pincode_eq", "same pincode", None),
    ):
        if yes(k) and msg_yes:
            out.append(msg_yes)
        elif no(k) and msg_no:
            out.append(msg_no)
    return out


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    t0 = time.perf_counter()
    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(503, "model not trained yet; run `make train`") from e
    raw = req.model_dump()
    raw.update(
        {
            "record_id": "__query__",
            "dob": req.dob.isoformat() if req.dob else None,
            "city": None,
            "record_date": None,
        }
    )
    q = normalize_record(raw)
    try:
        with db.connect() as conn:
            cands = db.fetch_candidates(conn, q)
    except Exception as e:  # database down or misconfigured: clear error, not a stack trace
        log.error("match_db_error", error=str(e))
        raise HTTPException(503, "database unavailable") from e
    results: list[Candidate] = []
    if cands:
        feats = [pair_features(q, _strip(c)) for c in cands]
        probs = model.predict(pl.DataFrame(feats).select(model.features))
        best: dict[str, Candidate] = {}
        for c, f, p in zip(cands, feats, probs, strict=True):
            key = c["entity_id"] or c["record_id"]
            if key in best and best[key].score >= p:
                continue
            decision = "match" if p >= model.threshold else ("review" if p >= 0.4 else "non-match")
            best[key] = Candidate(
                entity_id=c["entity_id"],
                record_id=c["record_id"],
                score=round(float(p), 4),
                decision=decision,
                reasons=reasons(
                    {
                        k: (None if isinstance(v, float) and math.isnan(v) else v)
                        for k, v in f.items()
                    }
                ),
            )
        results = sorted(best.values(), key=lambda c: -c.score)[: req.top_k]
    ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info(
        "match_decision",
        candidates=len(cands),
        elapsed_ms=ms,
        top=[(c.entity_id, c.score, c.decision) for c in results[:3]],
    )
    return MatchResponse(
        matches=results,
        candidates_considered=len(cands),
        model_version=model.version,
        threshold=model.threshold,
        elapsed_ms=ms,
    )


def _strip(c: dict) -> dict:
    """Postgres char(n) columns come back padded; first_initial is derived, not stored."""
    out = {k: v.strip() if isinstance(v, str) else v for k, v in c.items()}
    out["first_initial"] = bool(out.get("first_n") and len(out["first_n"]) == 1)
    return out


@app.get("/entity/{entity_id}")
def entity(entity_id: str) -> dict:
    with db.connect() as conn:
        rows = list(
            conn.execute(
                "SELECT l.record_id, l.score, l.method, l.linked_at, s.source, s.raw "
                "FROM record_entity_link l JOIN source_record s USING (record_id) "
                "WHERE l.entity_id = %s ORDER BY l.record_id",
                (entity_id,),
            )
        )
    if not rows:
        raise HTTPException(404, f"entity {entity_id} not found")
    return {"entity_id": entity_id, "records": rows}


@app.get("/health")
def health() -> dict:
    status = {"status": "ok", "database": "ok", "model": "loaded"}
    try:
        with db.connect() as conn:
            conn.execute("SELECT 1")
    except Exception as e:
        status.update(status="degraded", database=f"error: {type(e).__name__}")
    try:
        get_model()
    except FileNotFoundError:
        status.update(status="degraded", model="missing")
    return status


@app.get("/version")
def version() -> dict:
    try:
        m = get_model()
        mv, th = m.version, m.threshold
    except FileNotFoundError:
        mv, th = None, None
    return {
        "commit_sha": git_sha(),
        "model_version": mv,
        "threshold": th,
        "data_seed": settings.seed,
    }
