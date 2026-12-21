//! PostgreSQL-style disk manager, relation file layout, and slotted pages.

pub mod disk_manager;
pub mod page;
pub mod relfile;

pub use disk_manager::{DiskManager, DEFAULT_RELSEG_SIZE};
pub use page::{
    ItemFlags, ItemId, ItemPointer, OffsetNumber, Page, PageError, PageHeader, BLCKSZ,
    ITEM_ID_SIZE, MAX_TUPLE_SIZE, PAGE_HEADER_SIZE, PG_PAGE_LAYOUT_VERSION,
};
pub use relfile::{
    BlockNumber, ForkNumber, Oid, RelFileLocator, SegmentNumber, DEFAULT_TABLESPACE_OID,
    GLOBAL_TABLESPACE_OID, TEMPLATE1_DB_OID,
};
