-- Listing 3.1. Credit-ledger table definition with Delta Lake Change Data
-- Feed enabled (section 3.1).
--
-- Original Delta Lake / Databricks SQL text for the chapter. The runnable
-- stdlib implementation of the same contract (row-level insert / update
-- pre-image / update post-image / delete events published in the same commit
-- as the write) is listing_3_1_change_data_feed.py, which uses SQLite
-- triggers writing JSON row images to a change_feed table.

CREATE TABLE IF NOT EXISTS finance.credit_ledger (
    credit_id            STRING  NOT NULL,
    customer_id          STRING  NOT NULL,
    exposure_limit_cents BIGINT  NOT NULL,
    hold_status          STRING  NOT NULL,  -- 'none' | 'watch' | 'hold'
    region               STRING  NOT NULL,
    updated_at           TIMESTAMP NOT NULL
)
USING DELTA
PARTITIONED BY (region)
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'delta.minReaderVersion'     = '2',
    'delta.minWriterVersion'     = '5'
);

-- A credit team updating an exposure limit publishes a change event as part
-- of the same commit:
UPDATE finance.credit_ledger
SET exposure_limit_cents = 25000000, updated_at = current_timestamp()
WHERE credit_id = 'CR-1001';

-- Consumers read the feed incrementally from the last version they applied.
-- _change_type is one of 'insert', 'update_preimage', 'update_postimage',
-- 'delete'; _commit_version and _commit_timestamp order the stream.
SELECT credit_id, exposure_limit_cents, hold_status,
       _change_type, _commit_version, _commit_timestamp
FROM table_changes('finance.credit_ledger', 41)
ORDER BY _commit_version;
