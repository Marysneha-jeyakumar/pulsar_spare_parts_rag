-- Stage 3 schema. Idempotent and non-destructive: safe to run repeatedly.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS vehicle_models (
    id BIGSERIAL PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_code TEXT NOT NULL UNIQUE,
    source_document TEXT NOT NULL,
    source_document_page_count INTEGER NOT NULL CHECK (source_document_page_count > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS assemblies (
    id BIGSERIAL PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES vehicle_models(id) ON DELETE CASCADE,
    section_number INTEGER NOT NULL,
    assembly_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (model_id, section_number)
);

CREATE TABLE IF NOT EXISTS spare_parts (
    id BIGSERIAL PRIMARY KEY,
    part_number TEXT NOT NULL,
    part_number_search TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (part_number_search = upper(part_number))
);

CREATE TABLE IF NOT EXISTS assembly_parts (
    id BIGSERIAL PRIMARY KEY,
    assembly_id BIGINT NOT NULL REFERENCES assemblies(id) ON DELETE CASCADE,
    spare_part_id BIGINT NOT NULL REFERENCES spare_parts(id) ON DELETE RESTRICT,
    serial_number INTEGER NOT NULL,
    diagram_callout_number INTEGER NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    source_pdf_page INTEGER NOT NULL CHECK (source_pdf_page > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- Variant rows (different parts under one serial number) are allowed; see sql/migrations/001.
    CONSTRAINT assembly_parts_assembly_serial_part_key UNIQUE (assembly_id, serial_number, spare_part_id)
);

CREATE INDEX IF NOT EXISTS idx_assembly_parts_spare_part_id
    ON assembly_parts (spare_part_id);

-- One contextual embedding per assembly-part relationship.
CREATE TABLE IF NOT EXISTS part_embeddings (
    assembly_part_id BIGINT PRIMARY KEY REFERENCES assembly_parts(id) ON DELETE CASCADE,
    embedding VECTOR(384) NOT NULL,
    embedding_text TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- No approximate vector index (HNSW/IVFFlat): exact distance search is
-- sufficient for this dataset size. Reconsider if the catalogue grows large.
