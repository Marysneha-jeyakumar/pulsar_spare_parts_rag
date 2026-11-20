-- Reverse of migration 001. Restores UNIQUE (assembly_id, serial_number).
-- It FAILS (and changes nothing) if variant rows sharing a serial number exist; in that case restore
-- the pre-ingestion backup in backups/ instead.
BEGIN;

ALTER TABLE assembly_parts DROP CONSTRAINT IF EXISTS assembly_parts_assembly_serial_part_key;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'assembly_parts'::regclass
          AND conname = 'assembly_parts_assembly_id_serial_number_key'
    ) THEN
        ALTER TABLE assembly_parts
            ADD CONSTRAINT assembly_parts_assembly_id_serial_number_key
            UNIQUE (assembly_id, serial_number);
    END IF;
END $$;

COMMIT;
