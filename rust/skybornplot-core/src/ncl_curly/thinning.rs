//! Spatial-hash candidate thinning in scan order.

use rayon::prelude::*;

use super::NclCurlyError;

const PARALLEL_THIN_THRESHOLD: usize = 16384;

#[derive(Clone, Copy)]
struct BucketEntry {
    bx: i64,
    by: i64,
    idx: usize,
}

#[derive(Clone, Copy)]
struct BucketSpan {
    bx: i64,
    by: i64,
    start: usize,
    end: usize,
}

#[inline]
fn clamp_f64_to_i64(value: f64) -> i64 {
    const MIN_VAL: f64 = -9223372036854774784.0;
    const MAX_VAL: f64 = 9223372036854774784.0;
    if !value.is_finite() {
        0
    } else if value < MIN_VAL {
        i64::MIN + 2
    } else if value > MAX_VAL {
        i64::MAX - 2
    } else {
        value as i64
    }
}

#[inline]
fn hash_bucket_coords(bx: i64, by: i64) -> usize {
    let mut h = (bx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (by as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h as usize
}

fn thin_scaled_points(
    points: &[f64],
    origin_x: f64,
    origin_y: f64,
    inv_width: f64,
    inv_height: f64,
    spacing_frac: f64,
) -> Vec<usize> {
    let point_count = points.len() / 2;
    if point_count == 0 {
        return Vec::new();
    }

    let spacing_frac = spacing_frac.max(1e-6);
    let spacing_sq = spacing_frac * spacing_frac;
    let bucket_scale = 1.0 / spacing_frac;
    let bucket_scale_x = inv_width * bucket_scale;
    let bucket_scale_y = inv_height * bucket_scale;

    let origin_scales_finite = origin_x.is_finite()
        && origin_y.is_finite()
        && bucket_scale_x.is_finite()
        && bucket_scale_y.is_finite();
    if !origin_scales_finite {
        return Vec::new();
    }

    let mut culled = vec![false; point_count];
    let mut entries = vec![
        BucketEntry {
            bx: 0,
            by: 0,
            idx: 0,
        };
        point_count
    ];

    const CHUNK_PTS: usize = 2048;
    if point_count >= PARALLEL_THIN_THRESHOLD {
        entries
            .par_chunks_mut(CHUNK_PTS)
            .zip(culled.par_chunks_mut(CHUNK_PTS))
            .zip(points.par_chunks(CHUNK_PTS * 2))
            .enumerate()
            .for_each(|(chunk_idx, ((e_chunk, c_chunk), p_chunk))| {
                let base_idx = chunk_idx * CHUNK_PTS;
                for i in 0..e_chunk.len() {
                    let px = p_chunk[i * 2];
                    let py = p_chunk[i * 2 + 1];
                    let idx = base_idx + i;
                    if !px.is_finite() || !py.is_finite() {
                        c_chunk[i] = true;
                        e_chunk[i] = BucketEntry {
                            bx: 0,
                            by: 0,
                            idx,
                        };
                    } else {
                        e_chunk[i] = BucketEntry {
                            bx: clamp_f64_to_i64(((px - origin_x) * bucket_scale_x).floor()),
                            by: clamp_f64_to_i64(((py - origin_y) * bucket_scale_y).floor()),
                            idx,
                        };
                    }
                }
            });
    } else {
        for idx in 0..point_count {
            let px = points[idx * 2];
            let py = points[idx * 2 + 1];
            if !px.is_finite() || !py.is_finite() {
                culled[idx] = true;
                entries[idx] = BucketEntry {
                    bx: 0,
                    by: 0,
                    idx,
                };
            } else {
                entries[idx] = BucketEntry {
                    bx: clamp_f64_to_i64(((px - origin_x) * bucket_scale_x).floor()),
                    by: clamp_f64_to_i64(((py - origin_y) * bucket_scale_y).floor()),
                    idx,
                };
            }
        }
    }

    let cmp_entry = |a: &BucketEntry, b: &BucketEntry| {
        a.bx.cmp(&b.bx)
            .then_with(|| a.by.cmp(&b.by))
            .then_with(|| a.idx.cmp(&b.idx))
    };
    if entries.len() >= PARALLEL_THIN_THRESHOLD {
        entries.par_sort_unstable_by(cmp_entry);
    } else {
        entries.sort_unstable_by(cmp_entry);
    }

    let mut buckets: Vec<BucketSpan> = Vec::new();
    let mut run_start = 0;
    while run_start < entries.len() {
        let bx = entries[run_start].bx;
        let by = entries[run_start].by;
        let mut run_end = run_start + 1;
        while run_end < entries.len() && entries[run_end].bx == bx && entries[run_end].by == by {
            run_end += 1;
        }
        buckets.push(BucketSpan {
            bx,
            by,
            start: run_start,
            end: run_end,
        });
        run_start = run_end;
    }

    let table_cap = (buckets.len() * 2).max(16).next_power_of_two();
    let table_mask = table_cap - 1;
    let mut table = vec![usize::MAX; table_cap];
    for (b_idx, span) in buckets.iter().enumerate() {
        let mut slot = hash_bucket_coords(span.bx, span.by) & table_mask;
        while table[slot] != usize::MAX {
            slot = (slot + 1) & table_mask;
        }
        table[slot] = b_idx;
    }

    let mut selected_indices = Vec::new();
    for idx in 0..point_count {
        if culled[idx] {
            continue;
        }

        let base_x = points[idx * 2];
        let base_y = points[idx * 2 + 1];
        let bx = clamp_f64_to_i64(((base_x - origin_x) * bucket_scale_x).floor());
        let by = clamp_f64_to_i64(((base_y - origin_y) * bucket_scale_y).floor());

        selected_indices.push(idx);

        for search_x in (bx - 1)..=(bx + 1) {
            for search_y in (by - 1)..=(by + 1) {
                let mut slot = hash_bucket_coords(search_x, search_y) & table_mask;
                let mut found_bucket = usize::MAX;
                loop {
                    let b_idx = table[slot];
                    if b_idx == usize::MAX {
                        break;
                    }
                    let span = &buckets[b_idx];
                    if span.bx == search_x && span.by == search_y {
                        found_bucket = b_idx;
                        break;
                    }
                    slot = (slot + 1) & table_mask;
                }
                if found_bucket == usize::MAX {
                    continue;
                }

                let span = &mut buckets[found_bucket];
                while span.start < span.end
                    && (entries[span.start].idx <= idx || culled[entries[span.start].idx])
                {
                    span.start += 1;
                }

                for entry in &entries[span.start..span.end] {
                    let other_idx = entry.idx;
                    if other_idx <= idx || culled[other_idx] {
                        continue;
                    }
                    let dx_value = (base_x - points[other_idx * 2]) * inv_width;
                    let dy_value = (base_y - points[other_idx * 2 + 1]) * inv_height;
                    if dx_value * dx_value + dy_value * dy_value < spacing_sq {
                        culled[other_idx] = true;
                    }
                }
            }
        }
    }

    selected_indices
}

/// Thin already-normalized `(N, 2)` viewport candidates in scan order using a spacing lattice.
pub fn thin_mapped_candidates(
    mapped_points: &[f64],
    spacing_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    if mapped_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("mapped_points must have shape (N, 2)"));
    }
    Ok(thin_scaled_points(
        mapped_points,
        0.0,
        0.0,
        1.0,
        1.0,
        spacing_frac,
    ))
}

/// Thin display/pixel `(N, 2)` candidates in scan order after normalizing by the active viewport.
pub fn thin_display_candidates(
    display_points: &[f64],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    if display_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_points must have shape (N, 2)"));
    }
    let width = if viewport_width > 1.0 {
        viewport_width
    } else {
        1.0
    };
    let height = if viewport_height > 1.0 {
        viewport_height
    } else {
        1.0
    };
    Ok(thin_scaled_points(
        display_points,
        viewport_x0,
        viewport_y0,
        1.0 / width,
        1.0 / height,
        spacing_frac,
    ))
}
