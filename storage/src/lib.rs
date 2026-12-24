//! PostgreSQL-style disk manager, relation file layout, slotted pages, and heap tuples.

pub mod disk_manager;
pub mod numeric;
pub mod page;
pub mod relfile;
pub mod toast;
pub mod tuple;

pub use disk_manager::{DiskManager, DEFAULT_RELSEG_SIZE};
pub use numeric::{Numeric, NumericError, NumericSign, DEC_DIGITS, NBASE, NUMERIC_DSCALE_MAX};
pub use page::{
    ItemFlags, ItemId, ItemPointer, OffsetNumber, Page, PageError, PageHeader, BLCKSZ,
    ITEM_ID_SIZE, MAX_TUPLE_SIZE, PAGE_HEADER_SIZE, PG_PAGE_LAYOUT_VERSION,
};
pub use relfile::{
    BlockNumber, ForkNumber, Oid, RelFileLocator, SegmentNumber, DEFAULT_TABLESPACE_OID,
    GLOBAL_TABLESPACE_OID, TEMPLATE1_DB_OID,
};
pub use toast::{
    should_toast, ToastChunk, ToastCompression, ToastError, ToastPointer, ToastTable,
    TOAST_MAX_CHUNK_SIZE, TOAST_POINTER_SIZE, TOAST_TUPLE_THRESHOLD,
};
pub use tuple::{
    align_up, compute_t_hoff, null_bitmap_size, AttrType, ColumnDef, CommandId, Datum, HeapTuple,
    HeapTupleHeader, TransactionId, TupleError, HEAP_HASEXTERNAL, HEAP_HASNULL, HEAP_HASVARWIDTH,
    HEAP_HOT_UPDATED, HEAP_NATTS_MASK, HEAP_ONLY_TUPLE, HEAP_TUPLE_HEADER_FIXED_SIZE,
    HEAP_XMAX_COMMITTED, HEAP_XMAX_INVALID, HEAP_XMIN_COMMITTED, HEAP_XMIN_INVALID, MAXALIGN,
    MAX_TUPLE_ATTRIBUTES,
};
