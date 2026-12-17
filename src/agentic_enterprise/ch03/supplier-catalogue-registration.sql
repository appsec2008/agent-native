-- Listing 3.2. Foreign Delta Sharing catalogue registration restricted to a
-- procurement agent identity (section 3.2).
--
-- Original Unity Catalog SQL text for the chapter. The runnable stdlib
-- implementation of the same contract (registry + grant check + filter and
-- projection pushdown into a foreign database that stays in the supplier's
-- custody, joined with local tables) is listing_3_2_foreign_catalogue.py.

-- Bind the supplier's share credential to a local catalogue namespace.
-- The supplier keeps custody of the files; no copy lands in our storage.
CREATE CATALOG IF NOT EXISTS supplier_catalogue
USING SHARE supplier_provider.supplier_share
COMMENT 'Supplier stock shared in place via Delta Sharing';

-- Only the procurement agent identity may use the catalogue. Every other
-- identity, human or agent, is denied before any file is read.
GRANT USE CATALOG ON CATALOG supplier_catalogue
  TO `procurement-agent@company.example`;
GRANT USE SCHEMA ON SCHEMA supplier_catalogue.stock
  TO `procurement-agent@company.example`;
GRANT SELECT ON TABLE supplier_catalogue.stock.supplier_stock
  TO `procurement-agent@company.example`;

-- One governed query: the region and stock filters and the column
-- projection are pushed to the supplier side, and the planner joins the
-- surviving rows with local demand.
SELECT s.sku, s.supplier_id, s.stock_units, s.unit_price_cents, s.region,
       d.warehouse, d.reorder_point, d.on_hand
FROM supplier_catalogue.stock.supplier_stock AS s
JOIN operations.local_demand AS d ON d.sku = s.sku
WHERE s.region = 'eu-west'
  AND s.stock_units >= 100
  AND d.on_hand <= d.reorder_point;

-- Revocation is central and immediate; copied tables would not allow it.
-- REVOKE USE CATALOG ON CATALOG supplier_catalogue
--   FROM `procurement-agent@company.example`;
