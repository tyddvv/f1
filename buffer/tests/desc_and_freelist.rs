//! Integration tests for `BufferDesc` atomic state, `StrategyControl` clock-sweep eviction,
//! and `BufferAccessStrategy` ring buffers.

use buffer::{
    BufferAccessStrategy, BufferAccessStrategyType, BufferDesc, BufferTag, StrategyControl,
    BM_MAX_USAGE_COUNT,
};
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

#[test]
fn access_strategy_sizing_and_normal_returns_none() {
    assert!(BufferAccessStrategy::new(BufferAccessStrategyType::Normal, 1024).is_none());
    assert!(BufferAccessStrategy::new(BufferAccessStrategyType::BulkRead, 0).is_none());
    assert!(BufferAccessStrategy::with_size(BufferAccessStrategyType::Normal, 4).is_none());
    assert!(BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 0).is_none());

    // Large pool: BulkRead and Vacuum default to 256 KiB (32 × 8 KiB frames);
    // BulkWrite defaults to 16 MiB (2048 frames), clamped to pool_size / 8.
    let bulk_read = BufferAccessStrategy::new(BufferAccessStrategyType::BulkRead, 1024).unwrap();
    assert_eq!(bulk_read.ring_size(), 32);
    assert_eq!(bulk_read.strategy_type(), BufferAccessStrategyType::BulkRead);

    let vacuum = BufferAccessStrategy::new(BufferAccessStrategyType::Vacuum, 1024).unwrap();
    assert_eq!(vacuum.ring_size(), 32);

    let bulk_write = BufferAccessStrategy::new(BufferAccessStrategyType::BulkWrite, 1024).unwrap();
    assert_eq!(bulk_write.ring_size(), 128); // 1024 / 8

    // Small pool: clamped to at least 1 frame.
    let tiny = BufferAccessStrategy::new(BufferAccessStrategyType::BulkRead, 4).unwrap();
    assert_eq!(tiny.ring_size(), 1);
}

#[test]
fn bulk_read_ring_prevents_sequential_flooding() {
    // 6 frames total: frames 0, 1, 2 hold hot working-set pages; frames 3, 4, 5 are free.
    let descs: Vec<BufferDesc> = (0..6).map(BufferDesc::new).collect();
    let strategy = StrategyControl::new(6);

    // Load hot pages into frames 0, 1, 2 and give them high usage_count.
    for _ in 0..3 {
        let id = strategy.get_victim(&descs).unwrap();
        descs[id].pin();
        descs[id].pin();
        descs[id].unpin();
        descs[id].unpin();
        descs[id].unpin(); // refcount=0, usage_count=2
    }
    assert_eq!(descs[0].usage_count(), 2);
    assert_eq!(descs[1].usage_count(), 2);
    assert_eq!(descs[2].usage_count(), 2);

    // A sequential scan uses a 2-slot BulkRead ring.
    let mut ring =
        BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 2).unwrap();

    // First 2 allocations pull from freelist (frames 3 and 4) and populate the ring.
    let f0 = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    assert!(!ring.current_was_in_ring());
    descs[f0].unpin();

    let f1 = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    assert!(!ring.current_was_in_ring());
    descs[f1].unpin();

    assert_eq!((f0, f1), (3, 4));
    assert_eq!(strategy.free_list_len(), 1); // Frame 5 is still untouched!

    // Next 20 sequential-scan pages recycle ONLY frames 3 and 4.
    for step in 0..20 {
        let victim = strategy
            .get_victim_with_strategy(&descs, Some(&mut ring))
            .unwrap();
        assert!(ring.current_was_in_ring());
        let expected = if step % 2 == 0 { f0 } else { f1 };
        assert_eq!(victim, expected);
        descs[victim].unpin();
    }

    // Hot pages (0, 1, 2) were never touched or decremented; frame 5 is still free.
    assert_eq!(descs[0].usage_count(), 2);
    assert_eq!(descs[1].usage_count(), 2);
    assert_eq!(descs[2].usage_count(), 2);
    assert_eq!(strategy.free_list_len(), 1);
}

#[test]
fn hot_or_pinned_ring_slot_is_preserved_and_replaced() {
    let descs: Vec<BufferDesc> = (0..4).map(BufferDesc::new).collect();
    let strategy = StrategyControl::new(4);
    let mut ring =
        BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 2).unwrap();

    // Fill ring with frames 0 and 1.
    let b0 = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    descs[b0].unpin();
    let b1 = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    descs[b1].unpin();
    assert_eq!((b0, b1), (0, 1));

    // Another backend accesses frame 0 enough to make it hot (usage_count == 2).
    descs[b0].pin();
    descs[b0].pin();
    descs[b0].unpin();
    descs[b0].unpin();
    assert_eq!(descs[b0].usage_count(), 2);

    // Next ring allocation wraps to slot holding frame 0, sees usage_count > 1,
    // preserves frame 0, grabs frame 2 from freelist, and replaces the ring slot.
    let b_next = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    assert!(!ring.current_was_in_ring());
    assert_eq!(b_next, 2);
    assert_eq!(descs[b0].usage_count(), 2);
    assert_eq!(descs[b0].refcount(), 0);
    descs[b_next].unpin();

    // Keep frame 1 pinned -> next ring allocation must also skip it and replace with frame 3.
    descs[b1].pin();
    let b_last = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    assert!(!ring.current_was_in_ring());
    assert_eq!(b_last, 3);
    assert_eq!(descs[b1].refcount(), 1);
    descs[b1].unpin();
    descs[b_last].unpin();
}

#[test]
fn reject_buffer_drops_dirty_slot_only_for_bulk_read() {
    let descs: Vec<BufferDesc> = (0..3).map(BufferDesc::new).collect();
    let strategy = StrategyControl::new(3);
    let mut ring =
        BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 2).unwrap();

    // Populate ring with frames 0 and 1.
    let b0 = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    descs[b0].unpin();
    let b1 = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    descs[b1].unpin();

    // Reuse frame 0 from ring and suppose the caller sees BM_DIRTY.
    let reused = strategy
        .get_victim_with_strategy(&descs, Some(&mut ring))
        .unwrap();
    assert_eq!(reused, b0);
    assert!(ring.current_was_in_ring());

    // Rejecting drops frame 0 from the ring slot so the next allocation grabs frame 2.
    assert!(ring.reject_buffer(reused));
    assert!(!ring.current_was_in_ring());
    assert!(!ring.reject_buffer(reused)); // already rejected
    descs[reused].unpin();

    // Confirm slot is now None.
    assert!(ring.slots().contains(&None));

    // BulkWrite does not reject dirty buffers from its ring.
    let mut write_ring =
        BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkWrite, 2).unwrap();
    let bw = strategy
        .get_victim_with_strategy(&descs, Some(&mut write_ring))
        .unwrap();
    descs[bw].unpin();
    assert!(!write_ring.reject_buffer(bw));
}
