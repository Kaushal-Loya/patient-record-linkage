"""API smoke tests. Validation, /version and /health run without a database; the /match
round-trip runs only when the database and model are available (make db load link train)."""

import pytest
from fastapi.testclient import TestClient

from prl.api.main import app, reasons

client = TestClient(app)


def _db_ready() -> bool:
    r = client.get("/health").json()
    return r["database"] == "ok" and r["model"] == "loaded"


def test_version_has_sha_and_model_fields():
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert {"commit_sha", "model_version", "threshold", "data_seed"} <= body.keys()


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/docs"


def test_health_always_answers():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] in ("ok", "degraded")


@pytest.mark.parametrize(
    "body",
    [
        {"dob": "1990-01-01"},  # no name at all
        {"first_name": "Rahul", "dob": "1990-13-01"},  # impossible date
        {"first_name": "Rahul", "dob": "2999-01-01"},  # future date
        {"first_name": "Rahul", "pincode": "12ab"},  # bad pincode
        {"first_name": "Rahul", "gender": "X"},  # bad gender
    ],
)
def test_match_rejects_bad_input_with_422(body):
    assert client.post("/match", json=body).status_code == 422


def test_reasons_are_readable():
    r = reasons(
        {
            "dob_swap": 1.0,
            "dob_exact": 0.0,
            "first_canon_eq": 1.0,
            "phone_eq": 1.0,
            "gender_eq": 0.0,
        }
    )
    assert "date of birth matches with day and month swapped" in r
    assert "same phone" in r and "gender differs" in r


@pytest.mark.skipif(not _db_ready(), reason="needs Postgres with loaded data and a model")
def test_match_finds_a_stored_record():
    from prl import db

    with db.connect() as conn:
        row = conn.execute(
            "SELECT s.raw, l.entity_id FROM source_record s JOIN record_entity_link l "
            "USING (record_id) WHERE s.dob IS NOT NULL ORDER BY s.record_id LIMIT 1"
        ).fetchone()
    raw = row["raw"]
    body = {k: raw[k] for k in ("first_name", "last_name", "dob", "phone", "pincode") if raw.get(k)}
    r = client.post("/match", json=body)
    assert r.status_code == 200
    top = r.json()["matches"][0]
    assert top["entity_id"] == row["entity_id"] and top["decision"] == "match"


@pytest.mark.parametrize(
    "body",
    [
        {"action": "merge", "reviewer": "x"},  # unknown action
        {"action": "accept"},  # reviewer is required
        {"action": "accept", "reviewer": ""},  # empty reviewer
    ],
)
def test_review_decision_validates_input(body):
    assert client.post("/review/1", json=body).status_code == 422


def test_review_list_rejects_unknown_status():
    assert client.get("/review?status=maybe").status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"records": []},  # empty batch
        {"records": [{"record_id": "X1", "source": "fax", "first_name": "A"}]},  # unknown source
        {
            "records": [{"record_id": "X1", "source": "lab"}, {"record_id": "X1", "source": "lab"}]
        },  # duplicate IDs
    ],
)
def test_link_batch_validates_input(body):
    assert client.post("/link/batch", json=body).status_code == 422
