//! PostgreSQL Equivalence Classes (`src/backend/optimizer/path/equivclass.c`)
//! and Canonical `PathKeys` (`src/backend/optimizer/path/pathkeys.c`).
//!
//! An [`EquivalenceClass`] groups columns (and optionally a constant) known to
//! be equal across inner-join / `WHERE` equality predicates (e.g. `a.x = b.y`
//! and `a.x = 5` implies `b.y = 5`).
//!
//! A [`PathKey`] represents a canonical sort order over an equivalence class,
//! allowing `MergeJoin`, `GroupAggregate`, and `ORDER BY` to avoid redundant
//! sorts when a child path already produces rows in the required order.

use crate::analyzer::{BoundExpr, Const, Relids, Var};
use crate::parser::BinaryOp;
use catalog::DataType;

/// An equivalence class of equal [`Var`]s and an optional constant value.
#[derive(Debug, Clone, PartialEq)]
pub struct EquivalenceClass {
    /// Unique identifier within [`EquivalenceClassSet`].
    pub id: usize,
    /// Member column variables belonging to this equivalence class.
    pub members: Vec<Var>,
    /// If any member was equated to a constant (`v = c`), stored here so
    /// implied equalities can be pushed down to every other member relation.
    pub constant: Option<Const>,
}

impl EquivalenceClass {
    /// Returns the union of all [`Relids`] referenced by members of this class.
    pub fn relids(&self) -> Relids {
        self.members.iter().fold(Relids::empty(), |acc, v| {
            acc.union(Relids::singleton(v.varno))
        })
    }
}

/// Collection of [`EquivalenceClass`]es built during planner preprocessing.
#[derive(Debug, Clone, Default)]
pub struct EquivalenceClassSet {
    classes: Vec<EquivalenceClass>,
}

impl EquivalenceClassSet {
    /// Creates an empty [`EquivalenceClassSet`].
    pub fn new() -> Self {
        Self {
            classes: Vec::new(),
        }
    }

    /// Finds the equivalence class containing `var`, if any.
    pub fn find_var(&self, var: &Var) -> Option<usize> {
        self.classes.iter().position(|ec| {
            ec.members
                .iter()
                .any(|m| m.varno == var.varno && m.varattno == var.varattno)
        })
    }

    /// Returns the equivalence class ID for `var`, creating a singleton class if
    /// it does not exist yet (used when canonicalizing `PathKey`s).
    pub fn get_or_create_var(&mut self, var: &Var) -> usize {
        if let Some(id) = self.find_var(var) {
            return id;
        }
        let id = self.classes.len();
        self.classes.push(EquivalenceClass {
            id,
            members: vec![var.clone()],
            constant: None,
        });
        id
    }

    /// Records an equality `v1 = v2` (from `WHERE` or inner `JOIN ON`), merging
    /// their equivalence classes.
    pub fn add_var_equality(&mut self, v1: &Var, v2: &Var) {
        let id1 = self.get_or_create_var(v1);
        let id2 = self.get_or_create_var(v2);
        if id1 == id2 {
            return;
        }
        // Merge id2 into id1.
        let members2 = std::mem::take(&mut self.classes[id2].members);
        let const2 = self.classes[id2].constant.take();
        for m in members2 {
            if !self.classes[id1]
                .members
                .iter()
                .any(|x| x.varno == m.varno && x.varattno == m.varattno)
            {
                self.classes[id1].members.push(m);
            }
        }
        if self.classes[id1].constant.is_none() {
            self.classes[id1].constant = const2;
        }
    }

    /// Records an equality `v = c`, attaching `c` to `v`'s equivalence class.
    pub fn add_const_equality(&mut self, v: &Var, c: &Const) {
        if c.value.is_none() {
            return;
        }
        let id = self.get_or_create_var(v);
        if self.classes[id].constant.is_none() {
            self.classes[id].constant = Some(c.clone());
        }
    }

    /// Generates implied single-relation `Var = Const` predicates deduced via
    /// transitivity (`generate_base_implied_equalities` in `equivclass.c`).
    ///
    /// Example: given `e.dept_id = d.id` and `e.dept_id = 5`, deduces `d.id = 5`.
    pub fn generate_implied_const_clauses(&self) -> Vec<BoundExpr> {
        let mut out = Vec::new();
        for ec in &self.classes {
            if let Some(c) = &ec.constant {
                for var in &ec.members {
                    out.push(BoundExpr::BinaryOp {
                        left: Box::new(BoundExpr::Var(var.clone())),
                        op: BinaryOp::Eq,
                        right: Box::new(BoundExpr::Const(c.clone())),
                        result_type: DataType::Bool,
                    });
                }
            }
        }
        out
    }

    /// Generates implied join equality clauses between `left_relids` and
    /// `right_relids` (`generate_join_implied_equalities` in `equivclass.c`).
    pub fn generate_implied_join_clauses(
        &self,
        left_relids: Relids,
        right_relids: Relids,
    ) -> Vec<BoundExpr> {
        let mut out = Vec::new();
        for ec in &self.classes {
            if ec.members.len() < 2 {
                continue;
            }
            let left_var = ec.members.iter().find(|v| left_relids.contains(v.varno));
            let right_var = ec.members.iter().find(|v| right_relids.contains(v.varno));
            if let (Some(lv), Some(rv)) = (left_var, right_var) {
                out.push(BoundExpr::BinaryOp {
                    left: Box::new(BoundExpr::Var(lv.clone())),
                    op: BinaryOp::Eq,
                    right: Box::new(BoundExpr::Var(rv.clone())),
                    result_type: DataType::Bool,
                });
            }
        }
        out
    }

    /// Returns `true` if the equivalence class `ec_id` is pinned to a single
    /// constant value (and thus trivially sorted for any `PathKey`).
    pub fn is_const(&self, ec_id: usize) -> bool {
        self.classes
            .get(ec_id)
            .is_some_and(|ec| ec.constant.is_some())
    }

    /// Returns all non-empty equivalence classes.
    pub fn classes(&self) -> impl Iterator<Item = &EquivalenceClass> {
        self.classes.iter().filter(|ec| !ec.members.is_empty())
    }
}

/// Canonical sort order element (`PathKey` in `pathnodes.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PathKey {
    /// Equivalence class ID in [`EquivalenceClassSet`].
    pub ec_id: usize,
    /// `true` for ascending order, `false` for descending.
    pub asc: bool,
    /// `true` for `NULLS FIRST`, `false` for `NULLS LAST`.
    pub nulls_first: bool,
}

/// Returns `true` if a path providing `provided` pathkeys satisfies the
/// `required` sort order (`pathkeys_contained_in` in `pathkeys.c`).
///
/// Constant equivalence classes are skipped because a constant column is
/// trivially ordered in any direction.
pub fn pathkeys_contained_in(
    required: &[PathKey],
    provided: &[PathKey],
    ecs: &EquivalenceClassSet,
) -> bool {
    let req_filtered: Vec<PathKey> = required
        .iter()
        .copied()
        .filter(|pk| !ecs.is_const(pk.ec_id))
        .collect();
    let prov_filtered: Vec<PathKey> = provided
        .iter()
        .copied()
        .filter(|pk| !ecs.is_const(pk.ec_id))
        .collect();

    if req_filtered.len() > prov_filtered.len() {
        return false;
    }
    req_filtered
        .iter()
        .zip(prov_filtered.iter())
        .all(|(r, p)| r == p)
}
