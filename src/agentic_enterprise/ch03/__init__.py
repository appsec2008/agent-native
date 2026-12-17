"""Chapter 3 listings: context fabric (zero-copy lakehouse, governance, retrieval).

Listings 3.1-3.8. Where the chapter describes Delta Lake, Unity Catalog,
Palantir AIP, or CrewAI, the runnable code implements the same interface and
logic against local SQLite equivalents; each module docstring documents the
substitution, and the original SQL/TypeScript text ships alongside the module.
"""

from .listing_3_1_change_data_feed import ChangeEvent, CreditLedger
from .listing_3_2_foreign_catalogue import ForeignCatalogueRegistry
from .listing_3_3_streaming_job import ChangeFeedIndexer
from .listing_3_4_row_filter_mask import GovernedContracts
from .listing_3_5_ontology_action import Ontology
from .listing_3_6_hybrid_search import HybridSearchIndex
from .listing_3_7_drift_monitor import DriftMonitor, DriftReport
from .listing_3_8_governed_search_tool import GovernedSearchTool

__all__ = [
    "ChangeEvent",
    "CreditLedger",
    "ForeignCatalogueRegistry",
    "ChangeFeedIndexer",
    "GovernedContracts",
    "Ontology",
    "HybridSearchIndex",
    "DriftMonitor",
    "DriftReport",
    "GovernedSearchTool",
]
