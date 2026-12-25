//! Integration tests for `BufferDesc` atomic state and `StrategyControl` clock-sweep eviction.

use buffer::{BufferDesc, BufferTag, StrategyControl, BM_MAX_USAGE_COUNT};
use disk_manager::{ForkNumber, RelFileLocator, TEMPLATE1_DB_OID};

#[test]
fn buffer_desc_pin_unpin_usage_cap_and_flags() {
    let desc = BufferDesc::new(3);
    assert_eq!(desc.buf_id(), 3);
    assert_eq!(desc.refcount(), 0);
    assert_eq!(desc.usage_count(), 0);
    assert!(!desc.is_dirty());
    assert!(!desc.is_valid());
    assert!(!desc.has_valid_tag());

    // Pinning increments both refcount and usage_count (capped at BM_MAX_USAGE_COUNT = 5).
    for i in 1..=7u32 {
        desc.pin();
        assert_eq!(desc.refcount(), i);
        assert_eq!(desc.usage_count(), i.min(BM_MAX_USAGE_COUNT));
    }

    // Cannot evict while pinned.
    assert!(!desc.try_pin_for_eviction());
    assert!(!desc.decrement_usage_count());

    // Unpin all.
    for _ in 0..7 {
        desc.unpin();
    }
    assert_eq!(desc.refcount(), 0);
    assert_eq!(desc.usage_count(), BM_MAX_USAGE_COUNT);

    // Dirty/valid/tag flags.
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6783);
    let tag = BufferTag::new(rel, ForkNumber::Main, 9);
    desc.set_tag(tag);
    desc.mark_valid();
    desc.mark_dirty();
    assert_eq!(desc.tag(), Some(tag));
    assert!(desc.has_valid_tag());
    assert!(desc.is_valid());
    assert!(desc.is_dirty());

    desc.clear_dirty();
    assert!(!desc.is_dirty());
    desc.clear_tag();
    assert_eq!(desc.tag(), None);
    assert!(!desc.has_valid_tag());
    assert!(!desc.is_valid());
}

#[test]
fn clock_sweep_uses_freelist_then_evicts_lowest_usage_frame() {
    let descs: Vec<BufferDesc> = (0..3).map(BufferDesc::new).collect();
    let strategy = StrategyControl::new(3);
    assert_eq!(strategy.free_list_len(), 3);

    // Step 1: drains freelist in order 0, 1, 2 (each returned pinned with refcount=1).
    let b0 = strategy.get_victim(&descs).unwrap();
    let b1 = strategy.get_victim(&descs).unwrap();
    let b2 = strategy.get_victim(&descs).unwrap();
    assert_eq!((b0, b1, b2), (0, 1, 2));
    assert_eq!(strategy.free_list_len(), 0);
    for d in &descs {
        assert_eq!(d.refcount(), 1);
    }

    // Step 2: when all frames are pinned, get_victim returns None.
    assert_eq!(strategy.get_victim(&descs), None);

    // Step 3: give frame 0 high usage (pin twice more -> 3), leave frames 1 & 2 at 0.
    descs[0].pin();
    descs[0].pin();
    descs[0].unpin();
    descs[0].unpin();
    descs[0].unpin(); // refcount=0, usage=2
    descs[1].unpin(); // refcount=0, usage=0
    descs[2].unpin(); // refcount=0, usage=0

    // Clock hand starts at 0 -> decrements frame 0's usage, skips it, evicts frame 1!
    let victim = strategy.get_victim(&descs).unwrap();
    assert_eq!(victim, 1);
    assert_eq!(descs[1].refcount(), 1);
    assert_eq!(descs[0].usage_count(), 1);
}

#[test]
fn return_to_freelist_reuses_frame_immediately() {
    let descs: Vec<BufferDesc> = (0..2).map(BufferDesc::new).collect();
    let strategy = StrategyControl::new(2);

    let b0 = strategy.get_victim(&descs).unwrap();
    let b1 = strategy.get_victim(&descs).unwrap();
    assert_eq!((b0, b1), (0, 1));
    assert_eq!(strategy.free_list_len(), 0);

    descs[b0].unpin();
    strategy.return_to_freelist(b0);
    assert_eq!(strategy.free_list_len(), 1);

    // Next victim comes straight back from freelist.
    assert_eq!(strategy.get_victim(&descs), Some(b0));
}
