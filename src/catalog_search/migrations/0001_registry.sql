-- Artifacts that passed the validation gate, and the history of what was served.
CREATE TABLE artifacts (
    version       text PRIMARY KEY CHECK (version ~ '^[0-9a-f]{16}$'),
    metadata      jsonb NOT NULL,
    registered_at timestamptz NOT NULL DEFAULT now()
);

-- Append-only. The row with the highest id names the active artifact, so activation and
-- rollback are each one INSERT and the history is never rewritten.
CREATE TABLE activations (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version      text NOT NULL REFERENCES artifacts (version),
    reason       text NOT NULL CHECK (reason IN ('activate', 'rollback')),
    activated_at timestamptz NOT NULL DEFAULT now()
);

-- Display metadata belongs to an artifact version, so a rollback also restores it.
CREATE TABLE products (
    version      text NOT NULL REFERENCES artifacts (version) ON DELETE CASCADE,
    product_id   text NOT NULL,
    title        text NOT NULL,
    product_type text NOT NULL,
    image_path   text NOT NULL,
    PRIMARY KEY (version, product_id)
);
