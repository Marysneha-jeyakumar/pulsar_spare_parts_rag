-- Migration 001: allow variant rows that share a serial number inside one assembly.
--
-- Why: the manufacturer catalogue lists alternative parts (for example colour or supplier
-- variants) under the SAME serial number in one assembly (assemblies 14, 35 and 48: 85 rows).
-- The old constraint UNIQUE (assembly_id, serial_number) cannot hold them.
--
-- Safe: the constraint is only LOOSENED. No row is changed or removed, and the same part still
-- cannot appear twice under the same serial in the same assembly.
-- Idempotent: running it twice is harmless.
-- Reverse: sql/migrations/001_allow_variant_rows_down.sql (it refuses to run if variant rows exist).
BEGIN;

ALTER TABLE assembly_parts DROP CONSTRAINT IF EXISTS assembly_parts_assembly_id_serial_number_key;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'assembly_parts'::regclass
          AND conname = 'assembly_parts_assembly_serial_part_key'
    ) THEN
        ALTER TABLE assembly_parts
            ADD CONSTRAINT assembly_parts_assembly_serial_part_key
            UNIQUE (assembly_id, serial_number, spare_part_id);
    END IF;
END $$;

COMMIT;
