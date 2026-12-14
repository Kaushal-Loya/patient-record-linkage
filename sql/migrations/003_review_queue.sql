-- 003: review queue for uncertain pairs, and a history of every link a reviewer changes.

-- One item per pair of entities the model was unsure about. record_a/record_b are the
-- best-scoring record pair between the two entities; record_a < record_b keeps it unique.
CREATE TABLE review_item (
    review_id      bigserial PRIMARY KEY,
    record_a       text NOT NULL REFERENCES source_record (record_id),
    record_b       text NOT NULL REFERENCES source_record (record_id),
    score          real NOT NULL CHECK (score BETWEEN 0 AND 1),
    kind           text NOT NULL CHECK (kind IN ('uncertain', 'conflict_cut')),
    reasons        jsonb NOT NULL,                 -- list of plain-language reasons
    model_version  text NOT NULL,
    status         text NOT NULL DEFAULT 'open'
                   CHECK (status IN ('open', 'accepted', 'rejected', 'superseded')),
    resolved_by    text,
    resolved_at    timestamptz,
    note           text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    CHECK (record_a < record_b),
    CHECK ((status = 'open') = (resolved_at IS NULL)),
    UNIQUE (record_a, record_b)
);

-- Review queue page: open items, highest score first. Partial, so it stays small as items
-- are resolved.
CREATE INDEX idx_review_open ON review_item (score DESC, review_id) WHERE status = 'open';

-- Every reviewer-driven change of a record's entity (merge on accept, restore on undo).
CREATE TABLE link_history (
    history_id     bigserial PRIMARY KEY,
    record_id      text NOT NULL REFERENCES source_record (record_id),
    old_entity_id  text NOT NULL,
    new_entity_id  text NOT NULL,
    review_id      bigint NOT NULL REFERENCES review_item (review_id),
    action         text NOT NULL CHECK (action IN ('merge', 'undo')),
    changed_by     text NOT NULL,
    changed_at     timestamptz NOT NULL DEFAULT now()
);
-- Undo looks up the merge rows of one review item.
CREATE INDEX idx_history_review ON link_history (review_id);
