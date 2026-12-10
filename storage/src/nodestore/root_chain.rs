// Copyright (C) 2023, Ava Labs, Inc. All rights reserved.
// See the file LICENSE.md for licensing terms.

//! # Root Chain Module
//!
//! Outside archive mode, every persisted root node is followed by a
//! [`RootFooter`] that links it to the previous persisted root and records the
//! newest expired root. On open, following these links from the head rebuilds
//! the revisions that were live before shutdown.
//!
//! Only the head may lack a footer; [`NodeStoreHeader::head_has_footer`] says
//! whether it has one. A root links `prior` only to a head that has a footer,
//! so every root reached through `prior` has one too.

use std::collections::HashSet;
use std::io::Error;
use std::io::ErrorKind;
use std::io::Read;

use integer_encoding::VarIntReader as _;

use super::Committed;
use super::NodeStore;
use super::header::NodeStoreHeader;
use super::primitives::LinearAddress;
use crate::Child;
use crate::FileIoError;
use crate::HashMode;
use crate::HashType;
use crate::Path;
use crate::ReadableStorage;
use crate::SharedNode;
use crate::hashednode::hash_node;
use crate::logger::warn;
use crate::node::ExtendableBytes;
use crate::node::branch::ReadSerializable as _;

/// Tag byte of a footer holding `prior` and `expired`. Zero is never a valid
/// tag, so reading zero-filled space fails.
const TAG_CHAIN: u8 = 0x01;

/// Fields stored after a root node's bytes, inside the root's area.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootFooter {
    /// The previously persisted root, if it had a footer.
    pub prior: Option<LinearAddress>,
    /// The newest expired root. Recovery stops here without reading it.
    pub expired: Option<LinearAddress>,
}

impl RootFooter {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "persisting roots writes footers in a later change"
        )
    )]
    pub(crate) fn write_to<T: ExtendableBytes>(&self, out: &mut T) {
        out.push(TAG_CHAIN);
        out.extend_var_int(self.prior.map_or(0, LinearAddress::get));
        out.extend_var_int(self.expired.map_or(0, LinearAddress::get));
    }

    fn read_from(reader: &mut impl Read) -> Result<Self, Error> {
        match reader.read_byte()? {
            TAG_CHAIN => Ok(Self {
                prior: LinearAddress::new(reader.read_varint()?),
                expired: LinearAddress::new(reader.read_varint()?),
            }),
            tag => Err(Error::new(
                ErrorKind::InvalidData,
                format!("unknown root footer tag {tag:#04x}"),
            )),
        }
    }
}

/// Why a walk of the root chain stopped before reaching its end.
#[derive(Debug, thiserror::Error)]
pub enum RootChainError {
    /// A `prior` link is misaligned or past the end of the database.
    #[error("root chain links to invalid address {0:?}")]
    InvalidAddress(LinearAddress),
    /// A `prior` link points back to a root already visited.
    #[error("root chain loops back to {0:?}")]
    Loop(LinearAddress),
    /// A root or its footer could not be read.
    #[error("cannot read chained root at {address:?}: {error}")]
    Read {
        /// The root's address.
        address: LinearAddress,
        /// The read error.
        #[source]
        error: FileIoError,
    },
}

/// Roots linked from the head, newest first, excluding the head.
#[derive(Debug, Default)]
pub(crate) struct RootChain {
    pub older: Vec<(LinearAddress, HashType)>,
    pub expired: Option<LinearAddress>,
}

impl<T, S: ReadableStorage, H: HashMode> NodeStore<T, S, H> {
    /// Reads the root node at `addr` and the footer that follows it inside the
    /// root's area.
    fn read_root_with_footer(
        &self,
        addr: LinearAddress,
    ) -> Result<(SharedNode, RootFooter), FileIoError> {
        let (_, area_size) = self.area_index_and_size(addr)?;
        let (node, len) = self.read_node_with_num_bytes_from_disk(addr)?;
        let footer_addr = addr.get().saturating_add(len);
        let mut footer_bytes = self
            .storage
            .stream_from(footer_addr)?
            .take(area_size.saturating_sub(len));
        let footer = RootFooter::read_from(&mut footer_bytes).map_err(|e| {
            self.storage
                .file_io_error(e, footer_addr, Some("read_root_footer".to_owned()))
        })?;
        Ok((node, footer))
    }

    /// Follows root footers from the head, collecting at most `max_older`
    /// roots besides the head. Stops at the head's expired root or a missing
    /// link.
    ///
    /// # Errors
    ///
    /// Returns why the walk broke, with the roots collected before it.
    pub(crate) fn root_chain(
        &self,
        header: &NodeStoreHeader,
        max_older: usize,
    ) -> Result<RootChain, (RootChainError, RootChain)> {
        let mut chain = RootChain::default();
        let Some(head) = header.root_address().filter(|_| header.head_has_footer()) else {
            return Ok(chain);
        };
        let mut visited = HashSet::new();
        let mut next = Some(head);
        while let Some(addr) = next {
            if !addr.is_aligned() || addr.get() >= header.size() {
                return Err((RootChainError::InvalidAddress(addr), chain));
            }
            if !visited.insert(addr) {
                return Err((RootChainError::Loop(addr), chain));
            }
            let (node, footer) = match self.read_root_with_footer(addr) {
                Ok(read) => read,
                Err(error) => {
                    return Err((
                        RootChainError::Read {
                            address: addr,
                            error,
                        },
                        chain,
                    ));
                }
            };
            if addr == head {
                chain.expired = footer.expired;
            } else {
                chain
                    .older
                    .push((addr, hash_node::<H>(&node, &Path::new())));
            }
            if chain.older.len() >= max_older {
                break;
            }
            // The usual end: the head's expired root, whose nodes may already
            // be freed.
            if footer.prior == chain.expired {
                break;
            }
            next = footer.prior;
        }
        Ok(chain)
    }
}

impl<S: ReadableStorage, H: HashMode> NodeStore<Committed, S, H> {
    /// Rebuilds the revisions linked from this head through root footers.
    ///
    /// `self` must be the revision at `header.root_address()`. Returns at most
    /// `max_revisions - 1` older revisions, oldest first, and the expired root
    /// recorded by the head. They start with empty deleted lists.
    #[must_use]
    pub fn recover_prior_revisions(
        &self,
        header: &NodeStoreHeader,
        max_revisions: usize,
    ) -> (Vec<Self>, Option<LinearAddress>) {
        let chain = self
            .root_chain(header, max_revisions.saturating_sub(1))
            .unwrap_or_else(|(error, chain)| {
                warn!("{error}; recovering only the revisions before it");
                chain
            });
        let revisions = chain
            .older
            .into_iter()
            .rev()
            .map(|(addr, hash)| NodeStore {
                kind: Committed {
                    root: Some(Child::AddressWithHash(addr, hash)),
                    ..Committed::default()
                },
                storage: self.storage.clone(),
                must_recompute_storage_hash: self.must_recompute_storage_hash,
                deleted_node_tracking: self.deleted_node_tracking,
                _hash_mode: std::marker::PhantomData,
            })
            .collect();
        (revisions, chain.expired)
    }
}

#[cfg(test)]
mod tests {
    use firewood_macros::hash_mode;
    use test_case::test_case;

    use super::*;
    use crate::EthHash;
    use crate::MerkleDbHash;

    #[test_case(0, 0; "no links")]
    #[test_case(4096, u64::MAX - 15; "largest address")]
    fn footer_round_trips(prior: u64, expired: u64) {
        let footer = RootFooter {
            prior: LinearAddress::new(prior),
            expired: LinearAddress::new(expired),
        };
        let mut bytes = Vec::new();
        footer.write_to(&mut bytes);
        assert_eq!(
            RootFooter::read_from(&mut bytes.as_slice()).unwrap(),
            footer
        );
    }

    /// Persists a one-leaf root with a footer, then points its `prior` link
    /// at `prior(root)` and returns the walk's error.
    fn walk_with_prior(prior: fn(u64) -> u64) -> (RootChainError, LinearAddress) {
        use std::sync::Arc;

        use crate::DeletedNodeTracking;
        use crate::ImmutableProposalNodeStore;
        use crate::LeafNode;
        use crate::MemStore;
        use crate::MerkleDbHash;
        use crate::Node;
        use crate::WritableStorage;

        let memstore = Arc::new(MemStore::new(Vec::new()));
        let mut header = NodeStoreHeader::new(MerkleDbHash::ALGORITHM);
        let empty: Arc<NodeStore<Committed, _, MerkleDbHash>> = Arc::new(
            NodeStore::new_empty_committed(Arc::clone(&memstore), DeletedNodeTracking::Enabled),
        );
        let mut proposal = NodeStore::new(&empty).unwrap();
        proposal.root_mut().replace(Node::Leaf(LeafNode {
            partial_path: Path::from([1]),
            value: Box::new([1]),
        }));
        let committed = ImmutableProposalNodeStore::try_from(proposal)
            .unwrap()
            .as_committed();
        committed.persist(&mut header).unwrap();
        header.set_head_has_footer(true);

        let root = header.root_address().unwrap();
        let (_, node_len) = committed.read_node_with_num_bytes_from_disk(root).unwrap();
        let mut footer = Vec::new();
        RootFooter {
            prior: LinearAddress::new(prior(root.get())),
            expired: None,
        }
        .write_to(&mut footer);
        memstore
            .write(root.get().saturating_add(node_len), &footer)
            .unwrap();

        let (error, chain) = committed.root_chain(&header, usize::MAX).unwrap_err();
        assert_eq!(chain.older, []);
        (error, root)
    }

    #[test]
    fn walk_reports_a_loop() {
        let (error, root) = walk_with_prior(|root| root);
        assert!(
            matches!(error, RootChainError::Loop(addr) if addr == root),
            "{error}"
        );
    }

    #[test]
    fn walk_reports_an_invalid_address() {
        let (error, root) = walk_with_prior(|root| root.saturating_add(1));
        assert!(
            matches!(error, RootChainError::InvalidAddress(addr) if addr.get() == root.get().saturating_add(1)),
            "{error}"
        );
    }

    #[test]
    fn rejects_unknown_tag() {
        assert!(RootFooter::read_from(&mut [0u8, 0, 0].as_slice()).is_err());
    }

    /// Persisted roots holding the values `0..count` in order, each linked to
    /// the one before it, with the newest as the head.
    struct Chain<H> {
        memstore: std::sync::Arc<crate::MemStore>,
        header: NodeStoreHeader,
        head: NodeStore<Committed, crate::MemStore, H>,
        roots: Vec<(LinearAddress, crate::TrieHash)>,
    }

    impl<H: HashMode> Chain<H> {
        /// Persists the roots and writes their footers. The head's footer
        /// records `roots[expired]` as its expired root.
        fn new(count: u8, expired: Option<usize>) -> Self {
            use std::sync::Arc;

            use crate::DeletedNodeTracking;
            use crate::HashedNodeReader as _;
            use crate::ImmutableProposalNodeStore;
            use crate::LeafNode;
            use crate::MemStore;
            use crate::Node;

            let memstore = Arc::new(MemStore::new(Vec::new()));
            let mut header = NodeStoreHeader::new(H::ALGORITHM);
            let mut head =
                NodeStore::new_empty_committed(Arc::clone(&memstore), DeletedNodeTracking::Enabled);
            let mut roots = Vec::new();
            for value in 0..count {
                let mut proposal = NodeStore::new(&Arc::new(head)).unwrap();
                proposal.root_mut().replace(Node::Leaf(LeafNode {
                    partial_path: Path::from([1]),
                    value: Box::new([value]),
                }));
                head = ImmutableProposalNodeStore::try_from(proposal)
                    .unwrap()
                    .as_committed();
                head.persist(&mut header).unwrap();
                roots.push((head.root_address().unwrap(), head.root_hash().unwrap()));
            }

            let mut chain = Self {
                memstore,
                header,
                head,
                roots,
            };
            let mut prior = None;
            for &(root, _) in &chain.roots {
                let is_head = Some(root) == chain.header.root_address();
                let expired = expired
                    .filter(|_| is_head)
                    .map(|index| chain.roots.get(index).unwrap().0);
                chain.write_footer(root, RootFooter { prior, expired });
                prior = Some(root);
            }
            chain.header.set_head_has_footer(true);
            chain
        }

        fn write_footer(&self, root: LinearAddress, footer: RootFooter) {
            use crate::WritableStorage;

            let (_, area_size) = self.head.area_index_and_size(root).unwrap();
            let (_, node_len) = self.head.read_node_with_num_bytes_from_disk(root).unwrap();
            let mut bytes = Vec::new();
            footer.write_to(&mut bytes);
            let footer_addr = root.get().saturating_add(node_len);
            assert!(
                footer_addr.saturating_add(bytes.len() as u64)
                    <= root.get().saturating_add(area_size),
                "the footer does not fit in the root's area"
            );
            self.memstore.write(footer_addr, &bytes).unwrap();
        }

        /// The recovered revisions' roots, oldest first, and the expired root.
        fn recover(
            &self,
            max_revisions: usize,
        ) -> (Vec<(LinearAddress, crate::TrieHash)>, Option<LinearAddress>) {
            use crate::HashedNodeReader as _;

            let (revisions, expired) = self
                .head
                .recover_prior_revisions(&self.header, max_revisions);
            let roots = revisions
                .iter()
                .map(|revision| {
                    (
                        revision.root_address().unwrap(),
                        revision.root_hash().unwrap(),
                    )
                })
                .collect();
            (roots, expired)
        }
    }

    #[hash_mode]
    #[test]
    fn recovers_linked_roots_oldest_first<H: HashMode>() {
        let chain = Chain::<H>::new(4, None);

        let (recovered, expired) = chain.recover(usize::MAX);
        assert_eq!(recovered, chain.roots[..3]);
        assert_eq!(expired, None);
    }

    #[hash_mode]
    #[test]
    fn recovers_at_most_the_revision_limit<H: HashMode>() {
        let chain = Chain::<H>::new(4, None);

        // The head counts toward the limit, so two older roots are recovered.
        let (recovered, _) = chain.recover(3);
        assert_eq!(recovered, chain.roots[1..3]);
    }

    #[hash_mode]
    #[test]
    fn stops_before_the_expired_root<H: HashMode>() {
        use crate::WritableStorage;

        let chain = Chain::<H>::new(4, Some(0));
        let expired_root = chain.roots[0].0;
        // An invalid size index makes the expired root unreadable, so the walk
        // fails if it reads it.
        chain
            .memstore
            .write(expired_root.get(), &[u8::MAX])
            .unwrap();

        let walk = chain.head.root_chain(&chain.header, usize::MAX);
        assert!(walk.is_ok(), "{:?}", walk.err());
        let (recovered, expired) = chain.recover(usize::MAX);
        assert_eq!(recovered, chain.roots[1..3]);
        assert_eq!(expired, Some(expired_root));
    }

    /// The footer `[TAG_CHAIN, 0]` fills the root's area, so its `expired`
    /// field would come from the next area's size-index byte.
    #[test]
    fn rejects_a_footer_cut_off_by_its_area() {
        use std::sync::Arc;

        use crate::AreaIndex;
        use crate::DeletedNodeTracking;
        use crate::LeafNode;
        use crate::MemStore;
        use crate::Node;
        use crate::TrieHash;

        // Find a leaf that leaves exactly two bytes of its area free.
        let (node_bytes, area) = (1..64)
            .find_map(|len| {
                let mut bytes = Vec::new();
                Node::Leaf(LeafNode {
                    partial_path: Path::from([1]),
                    value: vec![1; len].into_boxed_slice(),
                })
                .as_bytes::<MerkleDbHash, _>(&mut bytes)
                .unwrap();
                let area_size = (bytes.len() as u64).saturating_add(2);
                let area = AreaIndex::from_size(area_size).unwrap();
                (area.size() == area_size).then(|| {
                    *bytes.first_mut().unwrap() = area.get();
                    (bytes, area)
                })
            })
            .unwrap();

        let mut bytes = vec![0; NodeStoreHeader::SIZE as usize];
        bytes.extend_from_slice(&node_bytes);
        bytes.extend_from_slice(&[TAG_CHAIN, 0]);
        // The next area's size index, which a reader past the area takes as
        // `expired = None`.
        bytes.push(0);
        let root = LinearAddress::new(NodeStoreHeader::SIZE).unwrap();
        let mut header = NodeStoreHeader::new(MerkleDbHash::ALGORITHM);
        header.set_root_location(Some((root, TrieHash::empty())));
        header.set_head_has_footer(true);
        header.set_size(NodeStoreHeader::SIZE.saturating_add(area.size()));
        let store: NodeStore<Committed, _, MerkleDbHash> = NodeStore::new_empty_committed(
            Arc::new(MemStore::new(bytes)),
            DeletedNodeTracking::Enabled,
        );

        let (error, _) = store.root_chain(&header, usize::MAX).unwrap_err();
        assert!(
            matches!(error, RootChainError::Read { address, .. } if address == root),
            "{error}"
        );
    }
}
