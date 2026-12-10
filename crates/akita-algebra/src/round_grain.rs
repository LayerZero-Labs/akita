//! The least work that one pool task of a per-round loop is given.
//!
//! A sum-check binds one variable per round, so its tables halve from round
//! to round and every chain of rounds ends in tables of a few thousand
//! entries. Rayon cuts an indexed loop into about as many pieces as the pool
//! has threads, and again after every steal, whatever the length of the
//! loop. Without a minimum, a table just above a loop's pooled threshold is
//! handed out in pieces of a few hundred entries, each a small amount of
//! work beside the cost of handing it to a worker.

/// Fewest table entries that one pool task of a per-round loop handles, and
/// twice the number of pairs below which an unguarded round stays on the
/// calling thread.
pub const ROUND_TASK_MIN_ITEMS: usize = 1 << 10;
