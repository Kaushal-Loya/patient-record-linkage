-- 002: indexes for the candidate-retrieval queries in prl/db.py (CANDIDATE_SQL).
-- Each one is justified by an EXPLAIN ANALYZE before/after in docs/query_plans/.

-- name_year and swap_year keys: last_meta = $1 AND birth_year = $2
CREATE INDEX idx_sr_name_year ON source_record (last_meta, birth_year);

-- phone key; most lookups are for a present phone, so skip NULLs (15% of rows)
CREATE INDEX idx_sr_phone ON source_record (phone_n) WHERE phone_n IS NOT NULL;

-- member_year key; only ~60% of records carry a member number
CREATE INDEX idx_sr_member_year ON source_record (member_suffix, birth_year)
    WHERE member_suffix IS NOT NULL;

-- dob_pin key: exact DOB (or its day/month swap) within a pincode
CREATE INDEX idx_sr_dob_pin ON source_record (dob, pincode);

-- fuzzy full-name lookup for records with a missing or wrong DOB (pg_trgm)
CREATE INDEX idx_sr_name_trgm ON source_record
    USING gin ((coalesce(first_n, '') || ' ' || coalesce(last_n, '')) gin_trgm_ops);

-- all records of an entity (GET /entity/{id}, attaching a match to its entity)
CREATE INDEX idx_link_entity ON record_entity_link (entity_id);
