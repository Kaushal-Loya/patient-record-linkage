"""FastAPI service: POST /match, POST /link/batch, GET /entity/{id}, review queue, GET /health,
GET /version.

/match runs the same normalise -> block (SQL, indexed) -> features -> model path as the batch
pipeline, so the online answer matches what was evaluated.
"""

from __future__ import annotations

import math
import subprocess
import time
from datetime import date
from functools import lru_cache
from typing import Literal

import polars as pl
import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from prl import db
from prl.config import ROOT, settings
from prl.explain import reasons
from prl.features import pair_features
from prl.logging import get_logger
from prl.model import PairModel
from prl.normalize import normalize_record
from prl.review import ReviewError, resolve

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


class BatchRecord(BaseModel):
    record_id: str = Field(..., min_length=1, max_length=40, examples=["LAB-L000001"])
    source: Literal["clinic", "lab", "pharmacy", "insurer"]
    first_name: str | None = Field(None, max_length=100)
    last_name: str | None = Field(None, max_length=100)
    dob: date | None = None
    gender: str | None = Field(None, pattern="^[MFmf]$")
    phone: str | None = Field(None, max_length=20)
    address: str | None = Field(None, max_length=300)
    city: str | None = Field(None, max_length=100)
    pincode: str | None = Field(None, pattern=r"^\d{6}$")
    member_id: str | None = Field(None, max_length=20)
    record_date: date | None = None


class LinkBatchRequest(BaseModel):
    records: list[BatchRecord] = Field(..., min_length=1, max_length=5000)

    @model_validator(mode="after")
    def unique_ids(self) -> LinkBatchRequest:
        ids = [r.record_id for r in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("record_id values must be unique within a batch")
        return self


@app.post("/link/batch")
def link_batch(req: LinkBatchRequest) -> dict:
    """Link a late batch to the stored entities without rerunning everything: each record
    attaches to an existing entity, starts a new one, or goes to the review queue. Records
    already stored are skipped, so a retried batch is safe."""
    from prl.adapters import COMMON_FIELDS
    from prl.late import link_records

    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(503, "model not trained yet; run `make train`") from e
    rows = []
    for r in req.records:
        d = r.model_dump()
        d["dob"] = r.dob.isoformat() if r.dob else None
        d["record_date"] = r.record_date.isoformat() if r.record_date else None
        rows.append({k: d.get(k) for k in COMMON_FIELDS})
    raw = pl.DataFrame(rows, schema={k: pl.String for k in COMMON_FIELDS})
    try:
        with db.connect() as conn:
            return link_records(conn, raw, model)
    except psycopg.Error as e:
        log.error("link_batch_db_error", error=str(e))
        raise HTTPException(503, "database error while linking the batch") from e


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


# Raw field shown to the reviewer -> normalised column used to decide "same".
REVIEW_FIELDS = {
    "first_name": "first_n",
    "last_name": "last_n",
    "dob": "dob",
    "gender": "gender",
    "phone": "phone_n",
    "address": "address_n",
    "pincode": "pincode",
    "member_id": "member_suffix",
    "source": None,
    "record_date": None,
}


class ReviewDecision(BaseModel):
    action: Literal["accept", "reject", "undo"]
    reviewer: str = Field(..., min_length=1, max_length=100, examples=["data.steward"])
    note: str | None = Field(None, max_length=1000)


@app.get("/review")
def review_list(
    status: Literal["open", "accepted", "rejected", "superseded"] = "open",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict:
    """Review items, highest model score first (the most likely matches on top)."""
    with db.connect() as conn:
        rows = list(
            conn.execute(
                "SELECT review_id, record_a, record_b, score, kind, reasons, status, created_at, "
                "resolved_by, resolved_at FROM review_item WHERE status = %(s)s "
                "ORDER BY score DESC, review_id LIMIT %(lim)s OFFSET %(off)s",
                {"s": status, "lim": limit, "off": offset},
            )
        )
        total = conn.execute(
            "SELECT count(*) AS n FROM review_item WHERE status = %s", (status,)
        ).fetchone()["n"]
    return {"status": status, "total": total, "items": rows}


@app.get("/review/{review_id}")
def review_detail(review_id: int) -> dict:
    """One item with a field-by-field comparison of the two records and their entities."""
    with db.connect() as conn:
        item = conn.execute(
            "SELECT * FROM review_item WHERE review_id = %s", (review_id,)
        ).fetchone()
        if item is None:
            raise HTTPException(404, f"review item {review_id} not found")
        recs = {
            r["record_id"]: r
            for r in conn.execute(
                "SELECT s.record_id, s.raw, s.first_n, s.last_n, s.dob, s.gender, s.phone_n, "
                "s.address_n, s.pincode, s.member_suffix, l.entity_id, "
                "(SELECT count(*) FROM record_entity_link x WHERE x.entity_id = l.entity_id) "
                "AS entity_size FROM source_record s "
                "LEFT JOIN record_entity_link l USING (record_id) WHERE s.record_id IN (%s, %s)",
                (item["record_a"], item["record_b"]),
            )
        }
    a, b = recs[item["record_a"]], recs[item["record_b"]]

    def same(col: str | None):
        if col is None or a[col] is None or b[col] is None:
            return None
        return a[col] == b[col]

    comparison = [
        {"field": f, "a": a["raw"].get(f), "b": b["raw"].get(f), "same_after_normalising": same(c)}
        for f, c in REVIEW_FIELDS.items()
    ]
    return {
        **item,
        "comparison": comparison,
        "entity_a": {"entity_id": a["entity_id"], "records": a["entity_size"]},
        "entity_b": {"entity_id": b["entity_id"], "records": b["entity_size"]},
    }


@app.post("/review/{review_id}")
def review_decide(review_id: int, decision: ReviewDecision) -> dict:
    """accept merges the two entities, reject keeps them apart, undo reverses an accept.
    Each runs in one transaction and writes link_history."""
    try:
        with db.connect() as conn:
            out = resolve(conn, review_id, decision.action, decision.reviewer, decision.note)
    except ReviewError as e:
        raise HTTPException(e.status, str(e)) from e
    log.info("review_decision", reviewer=decision.reviewer, **out)
    return out


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send visitors of the bare URL to the interactive API docs."""
    return RedirectResponse(url="/docs")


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
