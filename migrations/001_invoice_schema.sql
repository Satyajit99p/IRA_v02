-- 001_invoice_schema.sql
-- Invoice reconciliation system-of-record schema.
-- Derived from the tables implied by v01's data/pgsql_queries.py and
-- test/assets/invoiceline_seed.sql (v01 never shipped a migration for these).

-- System-of-record invoice lines (populated by upstream billing systems / seed).
CREATE TABLE IF NOT EXISTS invoiceline (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    invoiceid TEXT NOT NULL,
    trackingnumber TEXT NOT NULL,
    invoicelinestatus TEXT NOT NULL DEFAULT 'APPROVED'
        CHECK (invoicelinestatus IN ('APPROVED', 'REJECTED', 'PENDING')),
    invoicelinestatusmsg TEXT NOT NULL DEFAULT '',
    chargetype TEXT NOT NULL,
    chargeamount NUMERIC(12, 2) NOT NULL CHECK (chargeamount >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Vendor-submitted invoice lines (persisted explicitly by the ingestion service).
CREATE TABLE IF NOT EXISTS vendorinvoiceline (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    invoicenumber TEXT NOT NULL,
    trackingnumber TEXT NOT NULL,
    chargetype TEXT NOT NULL,
    chargeamount NUMERIC(12, 2) NOT NULL CHECK (chargeamount >= 0),
    vendorname TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes matching the reconciliation query access paths (adapters/db/queries.py).
CREATE INDEX IF NOT EXISTS idx_invoiceline_invoiceid ON invoiceline (invoiceid);
CREATE INDEX IF NOT EXISTS idx_invoiceline_tracking ON invoiceline (trackingnumber);
CREATE INDEX IF NOT EXISTS idx_invoiceline_status ON invoiceline (invoicelinestatus);

CREATE INDEX IF NOT EXISTS idx_vendorinvoiceline_invoicenumber
    ON vendorinvoiceline (invoicenumber);
CREATE INDEX IF NOT EXISTS idx_vendorinvoiceline_tracking
    ON vendorinvoiceline (trackingnumber);

COMMENT ON TABLE invoiceline IS 'System-of-record invoice lines used as reconciliation ground truth';
COMMENT ON TABLE vendorinvoiceline IS 'Vendor-file invoice lines persisted explicitly during ingestion';
