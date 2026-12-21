//! Inter-node RPC protocol and transport abstractions.

use common::NodeId;

/// Logical address of a peer node in the cluster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerEndpoint {
    /// Unique peer node identifier.
    pub node_id: NodeId,
    /// Host and port string (e.g., `"127.0.0.1:5432"`).
    pub addr: String,
}
