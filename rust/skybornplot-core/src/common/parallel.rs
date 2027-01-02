//! Centralized type-erased parallel dispatcher backed by a single binary `rayon::join`.
//!
//! All chunk- and worker-level parallelism in `skybornplot-core` routes through
//! [`for_each_range`] so Rayon's work-stealing machinery is instantiated once in
//! the compiled binary rather than monomorphized per loop.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

/// Raw mutable pointer wrapper shared across workers writing strictly disjoint ranges.
struct SyncMutPtr<T>(*mut T);

// SAFETY: Workers only dereference strictly disjoint index ranges assigned by
// non-overlapping `[lo, hi)` partitions from `split_range`, bounded by `rayon::join`.
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
// SAFETY: Same disjoint-range invariant as `Send` above.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> Copy for SyncMutPtr<T> {}
impl<T> Clone for SyncMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Panic-safe, lock-free output slot buffer for parallel chunk mapping.
struct SlotBuf<R> {
    slots: Box<[UnsafeCell<MaybeUninit<R>>]>,
    init: Box<[AtomicBool]>,
}

// SAFETY: Each slot `idx` is written at most once by the unique leaf owning `idx`,
// and `init[idx]` tracks completion so drop cleans up initialized slots even on unwind.
unsafe impl<R: Send> Sync for SlotBuf<R> {}

impl<R> SlotBuf<R> {
    fn new(len: usize) -> Self {
        let mut slots = Vec::with_capacity(len);
        let mut init = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
            init.push(AtomicBool::new(false));
        }
        Self {
            slots: slots.into_boxed_slice(),
            init: init.into_boxed_slice(),
        }
    }

    #[inline]
    fn write(&self, idx: usize, value: R) {
        // SAFETY: `idx < self.slots.len()` and `idx` belongs uniquely to one `[lo, hi)` leaf.
        unsafe {
            (*self.slots[idx].get()).write(value);
        }
        self.init[idx].store(true, Ordering::Release);
    }

    fn into_vec(self) -> Vec<R> {
        let len = self.slots.len();
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            if self.init[idx].swap(false, Ordering::Acquire) {
                // SAFETY: `init[idx]` was set to `true` after writing an initialized `R`,
                // and clearing it prevents double-drop in `Drop`.
                let value = unsafe { (*self.slots[idx].get()).assume_init_read() };
                out.push(value);
            }
        }
        out
    }
}

impl<R> Drop for SlotBuf<R> {
    fn drop(&mut self) {
        for idx in 0..self.slots.len() {
            if *self.init[idx].get_mut() {
                // SAFETY: `init[idx]` is true iff slot `idx` currently holds a live `R`.
                unsafe {
                    (*self.slots[idx].get()).assume_init_drop();
                }
            }
        }
    }
}

/// Recursively bisect `[start, end)` using a single non-generic `rayon::join` site.
#[inline(never)]
fn split_range(start: usize, end: usize, min_grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let len = end - start;
    if len <= min_grain {
        f(start, end);
        return;
    }
    let mid = start + len / 2;
    rayon::join(
        || split_range(start, mid, min_grain, f),
        || split_range(mid, end, min_grain, f),
    );
}

/// Partition `0..n_tasks` into balanced contiguous `[lo, hi)` leaves across Rayon's
/// work-stealing pool without eager thread wakeups or atomic cursor contention.
#[inline(never)]
pub(crate) fn for_each_range(n_tasks: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    if n_tasks == 0 {
        return;
    }
    if n_tasks == 1 {
        f(0, 1);
        return;
    }
    let n_threads = rayon::current_num_threads().max(1);
    if n_threads <= 1 {
        f(0, n_tasks);
        return;
    }
    let min_grain = n_tasks.div_ceil(n_threads * 2).max(1);
    split_range(0, n_tasks, min_grain, f);
}

/// Execute `f(chunk_idx, chunk)` over mutable chunks of `slice` in parallel.
pub(crate) fn for_each_chunks_mut<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    let len = slice.len();
    if len == 0 || chunk_len == 0 {
        return;
    }
    let n_chunks = len.div_ceil(chunk_len);
    let ptr = SyncMutPtr(slice.as_mut_ptr());
    for_each_range(n_chunks, &|lo, hi| {
        let _ = &ptr;
        for chunk_idx in lo..hi {
            let start = chunk_idx * chunk_len;
            let count = chunk_len.min(len - start);
            // SAFETY: Each `chunk_idx` owns the strictly disjoint `[start, start + count)`
            // sub-slice of `slice`, and the borrow ends before `for_each_range` returns.
            let chunk = unsafe { slice::from_raw_parts_mut(ptr.0.add(start), count) };
            f(chunk_idx, chunk);
        }
    });
}

/// Execute `f(chunk_idx, chunk_a, chunk_b)` over aligned mutable chunks of two slices.
pub(crate) fn for_each_chunks_mut_2<A: Send, B: Send>(
    a: &mut [A],
    a_chunk_len: usize,
    b: &mut [B],
    b_chunk_len: usize,
    f: &(dyn Fn(usize, &mut [A], &mut [B]) + Sync),
) {
    if a_chunk_len == 0 || b_chunk_len == 0 {
        return;
    }
    let a_len = a.len();
    let b_len = b.len();
    let n_chunks = a_len.div_ceil(a_chunk_len).min(b_len.div_ceil(b_chunk_len));
    if n_chunks == 0 {
        return;
    }
    let a_ptr = SyncMutPtr(a.as_mut_ptr());
    let b_ptr = SyncMutPtr(b.as_mut_ptr());
    for_each_range(n_chunks, &|lo, hi| {
        let _ = (&a_ptr, &b_ptr);
        for chunk_idx in lo..hi {
            let a_start = chunk_idx * a_chunk_len;
            let b_start = chunk_idx * b_chunk_len;
            let a_count = a_chunk_len.min(a_len - a_start);
            let b_count = b_chunk_len.min(b_len - b_start);
            // SAFETY: Disjoint ranges per unique `chunk_idx`, bounded by `for_each_range`.
            let (a_slice, b_slice) = unsafe {
                (
                    slice::from_raw_parts_mut(a_ptr.0.add(a_start), a_count),
                    slice::from_raw_parts_mut(b_ptr.0.add(b_start), b_count),
                )
            };
            f(chunk_idx, a_slice, b_slice);
        }
    });
}

/// Execute `f(chunk_idx, chunk_a, chunk_b, chunk_c)` over aligned mutable chunks of three slices.
pub(crate) fn for_each_chunks_mut_3<A: Send, B: Send, C: Send>(
    a: &mut [A],
    a_chunk_len: usize,
    b: &mut [B],
    b_chunk_len: usize,
    c: &mut [C],
    c_chunk_len: usize,
    f: &(dyn Fn(usize, &mut [A], &mut [B], &mut [C]) + Sync),
) {
    if a_chunk_len == 0 || b_chunk_len == 0 || c_chunk_len == 0 {
        return;
    }
    let a_len = a.len();
    let b_len = b.len();
    let c_len = c.len();
    let n_chunks = a_len
        .div_ceil(a_chunk_len)
        .min(b_len.div_ceil(b_chunk_len))
        .min(c_len.div_ceil(c_chunk_len));
    if n_chunks == 0 {
        return;
    }
    let a_ptr = SyncMutPtr(a.as_mut_ptr());
    let b_ptr = SyncMutPtr(b.as_mut_ptr());
    let c_ptr = SyncMutPtr(c.as_mut_ptr());
    for_each_range(n_chunks, &|lo, hi| {
        let _ = (&a_ptr, &b_ptr, &c_ptr);
        for chunk_idx in lo..hi {
            let a_start = chunk_idx * a_chunk_len;
            let b_start = chunk_idx * b_chunk_len;
            let c_start = chunk_idx * c_chunk_len;
            let a_count = a_chunk_len.min(a_len - a_start);
            let b_count = b_chunk_len.min(b_len - b_start);
            let c_count = c_chunk_len.min(c_len - c_start);
            // SAFETY: Strictly disjoint sub-slices per unique `chunk_idx`, bounded by `for_each_range`.
            let (a_slice, b_slice, c_slice) = unsafe {
                (
                    slice::from_raw_parts_mut(a_ptr.0.add(a_start), a_count),
                    slice::from_raw_parts_mut(b_ptr.0.add(b_start), b_count),
                    slice::from_raw_parts_mut(c_ptr.0.add(c_start), c_count),
                )
            };
            f(chunk_idx, a_slice, b_slice, c_slice);
        }
    });
}

/// Execute `f(base_item, end_item, a_chunk, b_chunk)` over variable-sized mutable slices
/// defined by monotonic `offsets` grouped into blocks of `items_per_chunk`.
pub(crate) fn for_each_offset_chunks_mut_2<A: Send, B: Send>(
    a: &mut [A],
    a_stride: usize,
    b: &mut [B],
    offsets: &[usize],
    items_per_chunk: usize,
    f: &(dyn Fn(usize, usize, &mut [A], &mut [B]) + Sync),
) {
    if offsets.len() < 2 || items_per_chunk == 0 {
        return;
    }
    let n_items = offsets.len() - 1;
    let n_chunks = n_items.div_ceil(items_per_chunk);
    let a_len = a.len();
    let b_len = b.len();
    let a_ptr = SyncMutPtr(a.as_mut_ptr());
    let b_ptr = SyncMutPtr(b.as_mut_ptr());
    for_each_range(n_chunks, &|lo, hi| {
        let _ = (&a_ptr, &b_ptr);
        for chunk_idx in lo..hi {
            let base_item = chunk_idx * items_per_chunk;
            let end_item = (base_item + items_per_chunk).min(n_items);
            let start = offsets[base_item];
            let end = offsets[end_item];
            let count = end - start;
            debug_assert!(start <= end && end <= b_len && end.saturating_mul(a_stride) <= a_len);
            // SAFETY: Caller supplies monotonic in-bounds `offsets`, so each chunk owns strictly
            // disjoint `[start, end)` ranges (scaled by `a_stride` for `a`).
            let (a_slice, b_slice) = unsafe {
                (
                    slice::from_raw_parts_mut(a_ptr.0.add(start * a_stride), count * a_stride),
                    slice::from_raw_parts_mut(b_ptr.0.add(start), count),
                )
            };
            f(base_item, end_item, a_slice, b_slice);
        }
    });
}

/// Execute `f(state, chunk_idx, chunk)` over mutable chunks with `O(num_threads)` per-leaf state.
pub(crate) fn for_each_chunks_mut_with_state<T: Send, S>(
    slice: &mut [T],
    chunk_len: usize,
    init: &(dyn Fn() -> S + Sync),
    f: &(dyn Fn(&mut S, usize, &mut [T]) + Sync),
) {
    let len = slice.len();
    if len == 0 || chunk_len == 0 {
        return;
    }
    let n_chunks = len.div_ceil(chunk_len);
    let ptr = SyncMutPtr(slice.as_mut_ptr());
    for_each_range(n_chunks, &|lo, hi| {
        let _ = &ptr;
        let mut state = init();
        for chunk_idx in lo..hi {
            let start = chunk_idx * chunk_len;
            let count = chunk_len.min(len - start);
            // SAFETY: Each `chunk_idx` owns a strictly disjoint `[start, start + count)` slice.
            let chunk = unsafe { slice::from_raw_parts_mut(ptr.0.add(start), count) };
            f(&mut state, chunk_idx, chunk);
        }
    });
}

/// Execute `f(state, chunk_idx, chunk_a, chunk_b)` over aligned mutable chunks with
/// `O(num_threads)` per-leaf state.
pub(crate) fn for_each_chunks_mut_2_with_state<A: Send, B: Send, S>(
    a: &mut [A],
    a_chunk_len: usize,
    b: &mut [B],
    b_chunk_len: usize,
    init: &(dyn Fn() -> S + Sync),
    f: &(dyn Fn(&mut S, usize, &mut [A], &mut [B]) + Sync),
) {
    if a_chunk_len == 0 || b_chunk_len == 0 {
        return;
    }
    let a_len = a.len();
    let b_len = b.len();
    let n_chunks = a_len.div_ceil(a_chunk_len).min(b_len.div_ceil(b_chunk_len));
    if n_chunks == 0 {
        return;
    }
    let a_ptr = SyncMutPtr(a.as_mut_ptr());
    let b_ptr = SyncMutPtr(b.as_mut_ptr());
    for_each_range(n_chunks, &|lo, hi| {
        let _ = (&a_ptr, &b_ptr);
        let mut state = init();
        for chunk_idx in lo..hi {
            let a_start = chunk_idx * a_chunk_len;
            let b_start = chunk_idx * b_chunk_len;
            let a_count = a_chunk_len.min(a_len - a_start);
            let b_count = b_chunk_len.min(b_len - b_start);
            // SAFETY: Disjoint ranges per unique `chunk_idx`, bounded by `for_each_range`.
            let (a_slice, b_slice) = unsafe {
                (
                    slice::from_raw_parts_mut(a_ptr.0.add(a_start), a_count),
                    slice::from_raw_parts_mut(b_ptr.0.add(b_start), b_count),
                )
            };
            f(&mut state, chunk_idx, a_slice, b_slice);
        }
    });
}

/// Map `0..n_tasks` into an order-preserving `Vec<R>` via lock-free slots.
pub(crate) fn map_tasks<R: Send>(n_tasks: usize, f: &(dyn Fn(usize) -> R + Sync)) -> Vec<R> {
    if n_tasks == 0 {
        return Vec::new();
    }
    let slots = SlotBuf::new(n_tasks);
    for_each_range(n_tasks, &|lo, hi| {
        for idx in lo..hi {
            slots.write(idx, f(idx));
        }
    });
    slots.into_vec()
}

/// Map `0..n_tasks` into an order-preserving `Vec<R>` with `O(num_threads)` per-leaf scratch.
pub(crate) fn map_tasks_with_state<S, R: Send>(
    n_tasks: usize,
    init: &(dyn Fn() -> S + Sync),
    f: &(dyn Fn(&mut S, usize) -> R + Sync),
) -> Vec<R> {
    if n_tasks == 0 {
        return Vec::new();
    }
    let slots = SlotBuf::new(n_tasks);
    for_each_range(n_tasks, &|lo, hi| {
        let mut state = init();
        for idx in lo..hi {
            slots.write(idx, f(&mut state, idx));
        }
    });
    slots.into_vec()
}

/// Pairwise parallel reduction over `items`, preserving left-to-right deterministic pairing
/// with zero mutexes.
pub(crate) fn reduce_tree<R: Send>(
    mut items: Vec<R>,
    merge: &(dyn Fn(R, R) -> R + Sync),
) -> Option<R> {
    while items.len() > 1 {
        let pair_count = items.len() / 2;
        let odd_tail = if items.len() % 2 == 1 {
            items.pop()
        } else {
            None
        };
        let mut opt_items: Vec<Option<R>> = items.into_iter().map(Some).collect();
        let ptr = SyncMutPtr(opt_items.as_mut_ptr());
        let slots = SlotBuf::new(pair_count);
        for_each_range(pair_count, &|lo, hi| {
            let _ = &ptr;
            for i in lo..hi {
                // SAFETY: Each `i` uniquely owns slots `2 * i` and `2 * i + 1` in `opt_items`.
                let (a_opt, b_opt) =
                    unsafe { ((*ptr.0.add(i * 2)).take(), (*ptr.0.add(i * 2 + 1)).take()) };
                if let (Some(a), Some(b)) = (a_opt, b_opt) {
                    slots.write(i, merge(a, b));
                }
            }
        });
        let mut next = slots.into_vec();
        if let Some(tail) = odd_tail {
            next.push(tail);
        }
        items = next;
    }
    items.pop()
}
