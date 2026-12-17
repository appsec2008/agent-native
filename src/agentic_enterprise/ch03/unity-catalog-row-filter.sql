-- Listing 3.4. Row filter and dynamic column mask bound to an operational
-- contracts table (section 3.4).
--
-- Original Unity Catalog SQL text for the chapter. The runnable stdlib
-- implementation of the same policy (organisation row filter enforced in
-- the query before results return, per-role column masking, audit log of
-- access decisions) is listing_3_4_row_filter_mask.py.

-- Row filter: an identity sees only its own organisation's contracts.
-- Compliance officers keep cross-organisation access through the same table.
CREATE FUNCTION IF NOT EXISTS governance.contract_org_filter(org_id STRING)
RETURNS BOOLEAN
RETURN is_account_group_member('compliance')
    OR org_id = current_user_org();

ALTER TABLE operations.contracts
  SET ROW FILTER governance.contract_org_filter ON (org_id);

-- Column masks: a billing/agent identity sees the final account digits and
-- a masked contact address, never the plaintext values. Finance keeps
-- pricing; compliance keeps everything.
CREATE FUNCTION IF NOT EXISTS governance.mask_account(account_number STRING)
RETURNS STRING
RETURN CASE WHEN is_account_group_member('compliance')
            THEN account_number
            ELSE concat('****', right(account_number, 4)) END;

CREATE FUNCTION IF NOT EXISTS governance.mask_email(contact_email STRING)
RETURNS STRING
RETURN CASE WHEN is_account_group_member('compliance')
            THEN contact_email
            ELSE regexp_replace(contact_email, '^(.+?)@', '$1***@') END;

CREATE FUNCTION IF NOT EXISTS governance.mask_pricing(pricing_cents BIGINT)
RETURNS BIGINT
RETURN CASE WHEN is_account_group_member('compliance')
              OR is_account_group_member('finance')
            THEN pricing_cents ELSE NULL END;

ALTER TABLE operations.contracts
  ALTER COLUMN account_number SET MASK governance.mask_account;
ALTER TABLE operations.contracts
  ALTER COLUMN contact_email SET MASK governance.mask_email;
ALTER TABLE operations.contracts
  ALTER COLUMN pricing_cents SET MASK governance.mask_pricing;
