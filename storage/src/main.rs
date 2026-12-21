//! Demo binary illustrating PostgreSQL relation files, slotted pages, and segment rollover.

use disk_manager::{DiskManager, ForkNumber, Page, RelFileLocator, BLCKSZ, TEMPLATE1_DB_OID};
use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    let pg_data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("pg_data");

    // 1. Initialize $PG_DATA layout (base/, global/, pg_tblspc/).
    let dm = DiskManager::new(&pg_data);
    dm.init_layout()?;

    // 2. Create relation 6783 inside database 1 (template1): $PG_DATA/base/1/6783
    let rel_6783 = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6783);
    dm.create_relation(rel_6783, ForkNumber::Main)?;
    dm.create_relation(rel_6783, ForkNumber::Fsm)?;

    // Reset relation 6783 cleanly if demo is re-run.
    if dm.nblocks(rel_6783, ForkNumber::Main)? > 0 {
        dm.unlink(rel_6783, ForkNumber::Main)?;
        dm.create_relation(rel_6783, ForkNumber::Main)?;
    }

    // Insert several small tuples into page 0 of base/1/6783.
    let sample_tuples = [
        b"tuple:id=1,name=alice,role=admin".as_slice(),
        b"tuple:id=2,name=bob,role=engineer".as_slice(),
        b"tuple:id=3,name=charlie,role=dba".as_slice(),
    ];

    let mut ctids = Vec::new();
    for tup in sample_tuples {
        let ctid = dm.insert_tuple(rel_6783, ForkNumber::Main, tup)?;
        ctids.push(ctid);
    }

    // Insert a large tuple (~5 KiB) to force allocation of page 1.
    let large_tuple = vec![b'X'; 5000];
    let large_ctid = dm.insert_tuple(rel_6783, ForkNumber::Main, &large_tuple)?;
    dm.sync(rel_6783, ForkNumber::Main)?;

    println!("=== Relation base/1/6783 ===");
    println!(
        "Path:   {}",
        rel_6783
            .segment_path(&pg_data, ForkNumber::Main, 0)
            .display()
    );
    println!(
        "Blocks: {} ({} bytes each)",
        dm.nblocks(rel_6783, ForkNumber::Main)?,
        BLCKSZ
    );
    for ctid in &ctids {
        let bytes = dm.read_tuple(rel_6783, ForkNumber::Main, *ctid)?.unwrap();
        println!("  ctid {} -> {}", ctid, String::from_utf8_lossy(&bytes));
    }
    println!(
        "  ctid {} -> <{} bytes of 'X'>",
        large_ctid,
        large_tuple.len()
    );

    let page0 = dm.read_page(rel_6783, ForkNumber::Main, 0)?;
    let hdr0 = page0.header();
    println!(
        "Page 0 header: pd_lower={}, pd_upper={}, pd_special={}, free_space={}, checksum_ok={}",
        hdr0.pd_lower,
        hdr0.pd_upper,
        hdr0.pd_special,
        page0.free_space(),
        page0.verify_checksum()
    );

    // 3. Demonstrate multi-segment rollover with relseg_size = 2 blocks/file:
    //    blocks 0..2 go to base/1/6784, block 2 goes to base/1/6784.1
    let seg_dm = DiskManager::with_relseg_size(&pg_data, 2);
    let rel_6784 = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6784);
    seg_dm.unlink(rel_6784, ForkNumber::Main)?;
    seg_dm.create_relation(rel_6784, ForkNumber::Main)?;

    for block in 0..3 {
        let mut p = Page::new();
        p.add_item(format!("segment-demo block={block}").as_bytes())
            .expect("tuple fits");
        p.set_checksum();
        seg_dm.extend_page(rel_6784, ForkNumber::Main, block, &p)?;
    }
    seg_dm.sync(rel_6784, ForkNumber::Main)?;

    println!("\n=== Multi-segment relation base/1/6784 (relseg_size=2) ===");
    for path in seg_dm.segment_paths(rel_6784, ForkNumber::Main)? {
        let size = std::fs::metadata(&path)?.len();
        println!("  {} ({} bytes)", path.display(), size);
    }

    Ok(())
}
