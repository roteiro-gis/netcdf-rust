use std::collections::BTreeMap;

use crate::error::{Error, Result};

/// Non-overlapping byte ranges visited during a metadata traversal.
#[derive(Default)]
pub(crate) struct NodeRanges(BTreeMap<u64, u64>);

impl NodeRanges {
    pub(crate) fn insert(&mut self, start: u64, len: u64, kind: &str) -> Result<()> {
        let end = start.checked_add(len).ok_or_else(|| {
            Error::InvalidData(format!("{kind} node range at offset {start:#x} overflows"))
        })?;
        if let Some((&previous_start, &previous_end)) = self.0.range(..=start).next_back() {
            if previous_start == start {
                return Err(Error::InvalidData(format!(
                    "{kind} traversal revisits node at offset {start:#x}"
                )));
            }
            if previous_end > start {
                return Err(overlap_error(kind, start, previous_start));
            }
        }
        if let Some((&next_start, _)) = self.0.range(start..end).next() {
            return Err(overlap_error(kind, start, next_start));
        }
        self.0.insert(start, end);
        Ok(())
    }
}

fn overlap_error(kind: &str, start: u64, other: u64) -> Error {
    Error::InvalidData(format!(
        "{kind} node at offset {start:#x} overlaps node at offset {other:#x}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overlaps_in_both_address_orders() {
        let mut ranges = NodeRanges::default();
        ranges.insert(20, 10, "test").unwrap();
        for (start, len) in [(15, 10), (25, 10), (18, 14), (22, 2)] {
            let err = ranges.insert(start, len, "test").unwrap_err();
            assert!(matches!(err, Error::InvalidData(s) if s.contains("overlaps node")));
        }
        let err = ranges.insert(20, 5, "test").unwrap_err();
        assert!(matches!(err, Error::InvalidData(s) if s.contains("revisits node")));
        ranges.insert(10, 10, "test").unwrap();
        ranges.insert(30, 10, "test").unwrap();
        assert!(ranges.insert(u64::MAX, 1, "test").is_err());
    }
}
