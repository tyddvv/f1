//! Raft consensus module for replicating WAL and metadata across nodes.

use common::{NodeId, Term};

/// Role a node currently holds within a Raft consensus group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Replicates log entries from the leader.
    Follower,
    /// Requests votes during an election.
    Candidate,
    /// Coordinates log replication for the current term.
    Leader,
}

/// Minimal state summary for a Raft replica.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaftState {
    /// Identifier of this replica.
    pub node_id: NodeId,
    /// Current consensus term.
    pub current_term: Term,
    /// Current role in the group.
    pub role: Role,
}
