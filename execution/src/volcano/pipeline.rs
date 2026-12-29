//! Streaming Volcano pipeline operators:
//! - [`ValuesScan`] (`nodeValuesscan.c`)
//! - [`BitmapHeapScanOperator`] (`nodeBitmapHeapscan.c`)
//! - [`Filter`] (Selection `σ` / `ExecQual`)
//! - [`Project`] (Projection `π` / `ExecProject`)
//! - [`Limit`] (`nodeLimit.c`)
//! - [`Materialize`] (`nodeMaterial.c`)

use crate::agg::decode_row;
use crate::volcano::{BoxedOperator, Operator, Tuple};
use access::{BitmapHeapScan, HeapRelation, TIDBitmap, TableAccessMethod};
use std::io;

/// Predicate function evaluated on each tuple by [`Filter`].
pub type TuplePredicate = Box<dyn Fn(&[crate::agg::AggValue]) -> bool>;

/// Projection mapping function evaluated on each tuple by [`Project`].
pub type TupleMapper = Box<dyn Fn(Tuple) -> Tuple>;

/// Row decoder function converting raw heap bytes into a [`Tuple`].
pub type RowDecoder = Box<dyn Fn(&[u8]) -> io::Result<Tuple>>;

/// Scans an in-memory collection of tuples (`nodeValuesscan.c`).
///
/// Supports `O(1)` [`Operator::rescan`] without cloning the underlying table.
pub struct ValuesScan {
    rows: Vec<Tuple>,
    pos: usize,
    is_open: bool,
    tuples_emitted: u64,
}

impl ValuesScan {
    /// Creates a new [`ValuesScan`] over `rows`.
    pub fn new(rows: Vec<Tuple>) -> Self {
        Self {
            rows,
            pos: 0,
            is_open: false,
            tuples_emitted: 0,
        }
    }

    /// Returns the total number of tuples emitted across all scans/rescans.
    pub fn tuples_emitted(&self) -> u64 {
        self.tuples_emitted
    }
}

impl Operator for ValuesScan {
    fn open(&mut self) -> io::Result<()> {
        self.pos = 0;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("ValuesScan::next called before open"));
        }
        if self.pos >= self.rows.len() {
            return Ok(None);
        }
        let tuple = self.rows[self.pos].clone();
        self.pos += 1;
        self.tuples_emitted += 1;
        Ok(Some(tuple))
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.pos = 0;
        Ok(())
    }

    fn rescan(&mut self) -> io::Result<()> {
        if !self.is_open {
            return self.open();
        }
        self.pos = 0;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "ValuesScan"
    }
}

/// Volcano wrapper over [`access::BitmapHeapScan`] (`nodeBitmapHeapscan.c`),
/// pulling live heap tuples directly from [`TableAccessMethod`] one tuple at a
/// time.
pub struct BitmapHeapScanOperator<'a> {
    access: &'a TableAccessMethod<'a>,
    relation: HeapRelation,
    bitmap: &'a TIDBitmap,
    decoder: RowDecoder,
    recheck_filter: Option<TuplePredicate>,
    scan: Option<BitmapHeapScan<'a>>,
    tuples_emitted: u64,
}

impl<'a> BitmapHeapScanOperator<'a> {
    /// Creates a [`BitmapHeapScanOperator`] using [`decode_row`] as the default
    /// heap-bytes decoder.
    pub fn new(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        bitmap: &'a TIDBitmap,
    ) -> Self {
        Self {
            access,
            relation,
            bitmap,
            decoder: Box::new(decode_row),
            recheck_filter: None,
            scan: None,
            tuples_emitted: 0,
        }
    }

    /// Overrides the raw-bytes-to-[`Tuple`] decoder.
    #[must_use]
    pub fn with_decoder<F>(mut self, decoder: F) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + 'static,
    {
        self.decoder = Box::new(decoder);
        self
    }

    /// Attaches a recheck predicate evaluated on tuples coming from lossy
    /// bitmap pages (`tuple.recheck == true`).
    #[must_use]
    pub fn with_recheck_filter<F>(mut self, predicate: F) -> Self
    where
        F: Fn(&[crate::agg::AggValue]) -> bool + 'static,
    {
        self.recheck_filter = Some(Box::new(predicate));
        self
    }

    /// Returns the total number of tuples emitted so far.
    pub fn tuples_emitted(&self) -> u64 {
        self.tuples_emitted
    }
}

impl Operator for BitmapHeapScanOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.scan = Some(self.access.bitmap_heap_scan(self.relation, self.bitmap));
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        let Some(scan) = self.scan.as_mut() else {
            return Err(io::Error::other(
                "BitmapHeapScanOperator::next called before open",
            ));
        };

        loop {
            let next_raw = scan
                .next_tuple()
                .map_err(|err| io::Error::other(err.to_string()))?;
            let Some(heap_tuple) = next_raw else {
                return Ok(None);
            };
            let decoded = (self.decoder)(&heap_tuple.data)?;
            if heap_tuple.recheck {
                if let Some(recheck) = &self.recheck_filter {
                    if !recheck(&decoded) {
                        continue;
                    }
                }
            }
            self.tuples_emitted += 1;
            return Ok(Some(decoded));
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.scan = None;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "BitmapHeapScan"
    }
}

/// Selection operator (`σ`): pulls tuples from its child and yields only those
/// satisfying `predicate`.
pub struct Filter<'a> {
    child: BoxedOperator<'a>,
    predicate: TuplePredicate,
    is_open: bool,
}

impl<'a> Filter<'a> {
    /// Creates a new [`Filter`] operator wrapping `child`.
    pub fn new<F>(child: BoxedOperator<'a>, predicate: F) -> Self
    where
        F: Fn(&[crate::agg::AggValue]) -> bool + 'static,
    {
        Self {
            child,
            predicate: Box::new(predicate),
            is_open: false,
        }
    }
}

impl Operator for Filter<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.child.open()?;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("Filter::next called before open"));
        }
        while let Some(tuple) = self.child.next()? {
            if (self.predicate)(&tuple) {
                return Ok(Some(tuple));
            }
        }
        Ok(None)
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.child.close()
    }

    fn rescan(&mut self) -> io::Result<()> {
        if !self.is_open {
            return self.open();
        }
        self.child.rescan()
    }

    fn name(&self) -> &'static str {
        "Filter"
    }
}

/// Projection operator (`π`): pulls one tuple from its child and emits the
/// projected/transformed tuple.
pub struct Project<'a> {
    child: BoxedOperator<'a>,
    mapper: TupleMapper,
    is_open: bool,
}

impl<'a> Project<'a> {
    /// Creates a [`Project`] operator that selects the given column indices
    /// (out-of-bounds indices evaluate to [`crate::agg::AggValue::Null`]).
    pub fn columns(child: BoxedOperator<'a>, col_indices: Vec<usize>) -> Self {
        Self::new(child, move |row| {
            col_indices
                .iter()
                .map(|&idx| row.get(idx).cloned().unwrap_or(crate::agg::AggValue::Null))
                .collect()
        })
    }

    /// Creates a [`Project`] operator with a custom tuple transformation.
    pub fn new<F>(child: BoxedOperator<'a>, mapper: F) -> Self
    where
        F: Fn(Tuple) -> Tuple + 'static,
    {
        Self {
            child,
            mapper: Box::new(mapper),
            is_open: false,
        }
    }
}

impl Operator for Project<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.child.open()?;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("Project::next called before open"));
        }
        match self.child.next()? {
            Some(tuple) => Ok(Some((self.mapper)(tuple))),
            None => Ok(None),
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.child.close()
    }

    fn rescan(&mut self) -> io::Result<()> {
        if !self.is_open {
            return self.open();
        }
        self.child.rescan()
    }

    fn name(&self) -> &'static str {
        "Project"
    }
}

/// PostgreSQL-style `Limit` / `Offset` operator (`nodeLimit.c`).
///
/// Stops calling `child.next()` as soon as `limit` tuples have been emitted.
pub struct Limit<'a> {
    child: BoxedOperator<'a>,
    max_rows: Option<usize>,
    offset: usize,
    skipped: usize,
    emitted: usize,
    is_open: bool,
}

impl<'a> Limit<'a> {
    /// Creates a [`Limit`] operator emitting at most `limit` tuples after
    /// skipping `offset` tuples.
    pub fn new(child: BoxedOperator<'a>, limit: Option<usize>, offset: usize) -> Self {
        Self {
            child,
            max_rows: limit,
            offset,
            skipped: 0,
            emitted: 0,
            is_open: false,
        }
    }
}

impl Operator for Limit<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.child.open()?;
        self.skipped = 0;
        self.emitted = 0;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("Limit::next called before open"));
        }
        if let Some(max_rows) = self.max_rows {
            if self.emitted >= max_rows {
                return Ok(None);
            }
        }
        while self.skipped < self.offset {
            if self.child.next()?.is_none() {
                return Ok(None);
            }
            self.skipped += 1;
        }
        match self.child.next()? {
            Some(tuple) => {
                self.emitted += 1;
                Ok(Some(tuple))
            }
            None => Ok(None),
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.skipped = 0;
        self.emitted = 0;
        self.child.close()
    }

    fn rescan(&mut self) -> io::Result<()> {
        if !self.is_open {
            return self.open();
        }
        self.skipped = 0;
        self.emitted = 0;
        self.child.rescan()
    }

    fn name(&self) -> &'static str {
        "Limit"
    }
}

/// PostgreSQL-style `Materialize` operator (`nodeMaterial.c`).
///
/// Lazily buffers tuples pulled from `child` on the first scan so subsequent
/// [`Operator::rescan`] calls (e.g., as the inner side of a
/// [`crate::volcano::NestLoopOperator`]) replay directly from memory without
/// re-executing the child subtree.
pub struct Materialize<'a> {
    child: BoxedOperator<'a>,
    buffer: Vec<Tuple>,
    pos: usize,
    child_exhausted: bool,
    is_open: bool,
}

impl<'a> Materialize<'a> {
    /// Creates a new [`Materialize`] node wrapping `child`.
    pub fn new(child: BoxedOperator<'a>) -> Self {
        Self {
            child,
            buffer: Vec::new(),
            pos: 0,
            child_exhausted: false,
            is_open: false,
        }
    }

    /// Returns the number of tuples currently cached in the materialization buffer.
    pub fn buffered_len(&self) -> usize {
        self.buffer.len()
    }
}

impl Operator for Materialize<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.child.open()?;
        self.buffer.clear();
        self.pos = 0;
        self.child_exhausted = false;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("Materialize::next called before open"));
        }
        if self.pos < self.buffer.len() {
            let tuple = self.buffer[self.pos].clone();
            self.pos += 1;
            return Ok(Some(tuple));
        }
        if self.child_exhausted {
            return Ok(None);
        }
        if let Some(tuple) = self.child.next()? {
            self.buffer.push(tuple.clone());
            self.pos += 1;
            Ok(Some(tuple))
        } else {
            self.child_exhausted = true;
            Ok(None)
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.buffer.clear();
        self.pos = 0;
        self.child_exhausted = false;
        self.child.close()
    }

    fn rescan(&mut self) -> io::Result<()> {
        if !self.is_open {
            return self.open();
        }
        self.pos = 0;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "Materialize"
    }
}
