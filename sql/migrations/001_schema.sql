-- 001: core schema. Three tables: immutable source records, entities, and one link per record.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE source_record (
    record_id      text PRIMARY KEY,
    source         text NOT NULL CHECK (source IN ('clinic', 'lab', 'pharmacy', 'insurer')),
    raw            jsonb NOT NULL,              -- values as received (common schema, unparsed)
    record_date    date,
    -- normalised fields (computed by prl.normalize, the same code the API uses)
    first_n        text,
    last_n         text,
    first_canon    text,
    first_meta     text,
    last_meta      text,
    dob            date CHECK (dob BETWEEN DATE '1900-01-01' AND DATE '2030-12-31'),
    birth_year     int GENERATED ALWAYS AS (extract(year FROM dob)::int) STORED,
    gender         char(1) CHECK (gender IN ('M', 'F')),
    phone_n        char(10) CHECK (phone_n ~ '^[0-9]{10}$'),
    address_n      text,
    house_no       text,
    pincode        char(6) CHECK (pincode ~ '^[0-9]{6}$'),
    member_suffix  char(4) CHECK (member_suffix ~ '^[0-9]{4}$'),
    loaded_at      timestamptz NOT NULL DEFAULT now()
);

-- Source records are immutable: corrections arrive as new records, never as edits.
CREATE FUNCTION forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'source_record is immutable (% on %)', TG_OP, OLD.record_id;
END $$;
CREATE TRIGGER source_record_immutable
    BEFORE UPDATE OR DELETE ON source_record
    FOR EACH ROW EXECUTE FUNCTION forbid_change();

CREATE TABLE entity (
    entity_id   text PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per record: the PRIMARY KEY on record_id is what guarantees a record belongs to
-- exactly one entity at a time. score/method/linked_at make every decision traceable.
CREATE TABLE record_entity_link (
    record_id   text PRIMARY KEY REFERENCES source_record (record_id),
    entity_id   text NOT NULL REFERENCES entity (entity_id),
    score       real CHECK (score BETWEEN 0 AND 1),   -- strongest edge into the entity; NULL for singletons
    method      text NOT NULL,                        -- model version, e.g. 'lgbm-v1@0.85'
    linked_at   timestamptz NOT NULL DEFAULT now()
);
