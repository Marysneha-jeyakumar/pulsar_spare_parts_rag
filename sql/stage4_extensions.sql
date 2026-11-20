-- Stage 4: typo-tolerant keyword search. Idempotent and non-destructive.
-- No additional index: the table has 16 rows, so a sequential scan is optimal.
CREATE EXTENSION IF NOT EXISTS pg_trgm;
