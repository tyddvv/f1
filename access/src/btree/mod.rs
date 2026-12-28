//! PostgreSQL-style Lehman-Yao B-link tree access method (`src/backend/access/nbtree/`).
//!
//! Built directly on top of [`buffer::BufferPoolManager`] and 8 KiB slotted
//! [`disk_manager::Page`]s:
//! - [`BTreeIndex`] — concurrent Lehman-Yao B-link tree supporting point
//!   lookups, forward & backward range scans, duplicate keys via `(key, ctid)`
//!   tie-breaking, deletes, persistence, and `amcheck`-style invariant checks.
//! - [`BTPageOpaque`] & [`BTreeMetaData`] — on-disk page trailer and metapage
//!   structures matching PostgreSQL's `nbtree`.

pub mod index;
pub mod page;

pub use index::{BTreeError, BTreeIndex};
pub use page::{
    bt_truncate, BTPageOpaque, BTreeMetaData, CompositeKey, InternalEntry, BTP_DELETED,
    BTP_HALF_DEAD, BTP_LEAF, BTP_META, BTP_ROOT, BTREE_MAGIC, BTREE_METAPAGE, BTREE_VERSION,
    BT_OPAQUE_SIZE, INVALID_BLOCK, MAX_KEY_SIZE,
};
