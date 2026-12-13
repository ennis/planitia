//! String interner
use const_fnv1a_hash::fnv1a_hash_str_64;
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Dynamically-sized string with a cached u64 hash for fast comparison.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Token<'a> {
    pub hash: u64,
    pub string: &'a str,
}

impl<'a> Token<'a> {
    /// Creates a new `Token` from a string slice.
    pub const fn new(string: &'a str) -> Self {
        Self { hash: fnv1a_hash_str_64(string), string }
    }
}

impl<'a> fmt::Debug for Token<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}`", self.string)
    }
}

impl<'a> PartialEq for Token<'a> {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.string == other.string
    }
}

impl<'a> Eq for Token<'a> {}

impl<'a> Hash for Token<'a> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

impl<'a> PartialOrd for Token<'a> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<'a> Ord for Token<'a> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.string.cmp(&other.string)
    }
}
