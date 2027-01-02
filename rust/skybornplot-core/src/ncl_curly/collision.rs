//! Display-space path-overlap and collision avoidance for packed curly-vector curves.

use super::spatial_hash::{
    clamp_f64_to_i64, normalize_viewport_dims, validate_viewport_bounds, SpatialBuckets, EMPTY,
};
use super::NclCurlyError;

#[derive(Clone, Copy)]
struct AcceptedSegment {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

#[derive(Clone, Copy)]
struct BucketEntry {
    seg_idx: u32,
    next: u32,
}

#[inline(always)]
fn point_segment_dist_sq(px: f64, py: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-30 {
        let ex = px - x0;
        let ey = py - y0;
        return ex * ex + ey * ey;
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
    let ex = px - (x0 + t * dx);
    let ey = py - (y0 + t * dy);
    ex * ex + ey * ey
}

#[inline(always)]
fn orient2d(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline(always)]
fn opposite_signs(a: f64, b: f64) -> bool {
    (a > 0.0 && b < 0.0) || (a < 0.0 && b > 0.0)
}

/// Exact squared Euclidean distance between 2D segments `[(ax0, ay0), (ax1, ay1)]`
/// and `[(bx0, by0), (bx1, by1)]`, returning `0.0` on intersection or overlap.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "2D segment distance kernel takes eight endpoint coordinates directly in a hot collision loop"
)]
pub(super) fn segment_segment_dist_sq(
    ax0: f64,
    ay0: f64,
    ax1: f64,
    ay1: f64,
    bx0: f64,
    by0: f64,
    bx1: f64,
    by1: f64,
) -> f64 {
    let o1 = orient2d(ax0, ay0, ax1, ay1, bx0, by0);
    let o2 = orient2d(ax0, ay0, ax1, ay1, bx1, by1);
    if opposite_signs(o1, o2) {
        let o3 = orient2d(bx0, by0, bx1, by1, ax0, ay0);
        let o4 = orient2d(bx0, by0, bx1, by1, ax1, ay1);
        if opposite_signs(o3, o4) {
            return 0.0;
        }
    }
    let d0 = point_segment_dist_sq(ax0, ay0, bx0, by0, bx1, by1);
    let d1 = point_segment_dist_sq(ax1, ay1, bx0, by0, bx1, by1);
    let d2 = point_segment_dist_sq(bx0, by0, ax0, ay0, ax1, ay1);
    let d3 = point_segment_dist_sq(bx1, by1, ax0, ay0, ax1, ay1);
    d0.min(d1).min(d2).min(d3)
}

/// Visit every spatial bucket overlapping a segment (optionally expanded by `pad_buckets`).
///
/// Uses a tight AABB loop for short segments and row-slab clipping for long diagonal segments
/// so a long 2-point line across the viewport never touches `O(N^2)` empty off-diagonal cells.
#[inline]
fn visit_segment_buckets<F>(
    fx0: f64,
    fy0: f64,
    fx1: f64,
    fy1: f64,
    pad_buckets: f64,
    mut visitor: F,
) -> bool
where
    F: FnMut(i64, i64) -> bool,
{
    let bx0 = clamp_f64_to_i64((fx0.min(fx1) - pad_buckets).floor());
    let bx1 = clamp_f64_to_i64((fx0.max(fx1) + pad_buckets).floor());
    let by0 = clamp_f64_to_i64((fy0.min(fy1) - pad_buckets).floor());
    let by1 = clamp_f64_to_i64((fy0.max(fy1) + pad_buckets).floor());

    let nx_cells = bx1.saturating_sub(bx0).saturating_add(1);
    let ny_cells = by1.saturating_sub(by0).saturating_add(1);
    let dx = fx1 - fx0;
    let dy = fy1 - fy0;

    if (nx_cells <= 8 && ny_cells <= 8) || dx.abs() <= 1e-12 || dy.abs() <= 1e-12 {
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                if !visitor(bx, by) {
                    return false;
                }
            }
        }
        return true;
    }

    const SLAB_EPS: f64 = 1e-9;
    for by in by0..=by1 {
        let y_lo = (by as f64) - pad_buckets - SLAB_EPS;
        let y_hi = (by as f64 + 1.0) + pad_buckets + SLAB_EPS;
        let t_a = ((y_lo - fy0) / dy).clamp(0.0, 1.0);
        let t_b = ((y_hi - fy0) / dy).clamp(0.0, 1.0);
        let t0 = t_a.min(t_b);
        let t1 = t_a.max(t_b);
        let xa = fx0 + t0 * dx;
        let xb = fx0 + t1 * dx;
        let row_bx0 = clamp_f64_to_i64((xa.min(xb) - pad_buckets - SLAB_EPS).floor()).max(bx0);
        let row_bx1 = clamp_f64_to_i64((xa.max(xb) + pad_buckets + SLAB_EPS).floor()).min(bx1);
        for bx in row_bx0..=row_bx1 {
            if !visitor(bx, by) {
                return false;
            }
        }
    }
    true
}

/// Filter packed display-space curves in deterministic scan order, culling any curve whose
/// segments come within `min_clearance_frac` (in normalized viewport units) of an already
/// accepted curve.
pub fn filter_non_overlapping_curves(
    display_points: &[f64],
    curve_offsets: &[usize],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    min_clearance_frac: f64,
) -> Result<Vec<usize>, NclCurlyError> {
    if display_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_points must have shape (M, 2)"));
    }
    if !min_clearance_frac.is_finite() || min_clearance_frac < 0.0 {
        return Err(NclCurlyError::new(
            "min_clearance_frac must be a finite non-negative number",
        ));
    }
    if curve_offsets.is_empty() {
        return Err(NclCurlyError::new(
            "curve_offsets must have at least one element",
        ));
    }

    let n_points = display_points.len() / 2;
    let n_curves = curve_offsets.len() - 1;
    for idx in 0..n_curves {
        if curve_offsets[idx] > curve_offsets[idx + 1] || curve_offsets[idx + 1] > n_points {
            return Err(NclCurlyError::new(
                "curve_offsets must be monotonic and stay within display_points",
            ));
        }
    }

    validate_viewport_bounds(viewport_x0, viewport_y0, viewport_width, viewport_height)?;

    if n_curves == 0 {
        return Ok(Vec::new());
    }
    if min_clearance_frac == 0.0 {
        return Ok((0..n_curves).collect());
    }

    let (width, height) = normalize_viewport_dims(viewport_width, viewport_height);
    let inv_width = 1.0 / width;
    let inv_height = 1.0 / height;

    // Clamp bucket size at 1e-4 while preserving exact `clearance_sq` and query padding so
    // tiny clearances never trigger unbounded per-segment bucket insertions.
    let bucket_size = min_clearance_frac.max(1e-4);
    let bucket_scale = 1.0 / bucket_size;
    let clearance_sq = min_clearance_frac * min_clearance_frac;
    let query_pad = min_clearance_frac * (1.0 + 1e-9);
    let pad_buckets = query_pad * bucket_scale;

    let mut buckets = SpatialBuckets::new(bucket_scale);
    let est_segments = n_points.saturating_sub(n_curves);
    let mut segments: Vec<AcceptedSegment> = Vec::with_capacity(est_segments);
    let mut entries: Vec<BucketEntry> = Vec::with_capacity(est_segments.saturating_mul(2));
    let mut visited_stamp: Vec<u32> = Vec::with_capacity(est_segments);
    let mut stamp_id: u32 = 0;
    let mut scratch_norm: Vec<[f64; 2]> = Vec::with_capacity(64);
    let mut selected_indices: Vec<usize> = Vec::with_capacity(n_curves);

    for curve_idx in 0..n_curves {
        let start = curve_offsets[curve_idx];
        let end = curve_offsets[curve_idx + 1];
        if end - start < 2 {
            continue;
        }

        scratch_norm.clear();
        let mut all_finite = true;
        for pt_idx in start..end {
            let px = display_points[pt_idx * 2];
            let py = display_points[pt_idx * 2 + 1];
            let nx = (px - viewport_x0) * inv_width;
            let ny = (py - viewport_y0) * inv_height;
            if !nx.is_finite() || !ny.is_finite() {
                all_finite = false;
                break;
            }
            scratch_norm.push([nx, ny]);
        }
        if !all_finite {
            continue;
        }

        let mut collided = false;
        if !segments.is_empty() {
            for win in scratch_norm.windows(2) {
                let [ax0, ay0] = win[0];
                let [ax1, ay1] = win[1];
                let q_xmin_pad = ax0.min(ax1) - query_pad;
                let q_xmax_pad = ax0.max(ax1) + query_pad;
                let q_ymin_pad = ay0.min(ay1) - query_pad;
                let q_ymax_pad = ay0.max(ay1) + query_pad;

                stamp_id = stamp_id.wrapping_add(1);
                if stamp_id == 0 {
                    visited_stamp.fill(0);
                    stamp_id = 1;
                }
                let active_stamp = stamp_id;

                let kept_clear = visit_segment_buckets(
                    ax0 * bucket_scale,
                    ay0 * bucket_scale,
                    ax1 * bucket_scale,
                    ay1 * bucket_scale,
                    pad_buckets,
                    |bx, by| {
                        let mut cur = buckets.get(bx, by);
                        while cur != EMPTY {
                            let entry = entries[cur as usize];
                            let seg_idx = entry.seg_idx as usize;
                            if visited_stamp[seg_idx] != active_stamp {
                                visited_stamp[seg_idx] = active_stamp;
                                let acc = segments[seg_idx];
                                if q_xmax_pad >= acc.x0.min(acc.x1)
                                    && q_xmin_pad <= acc.x0.max(acc.x1)
                                    && q_ymax_pad >= acc.y0.min(acc.y1)
                                    && q_ymin_pad <= acc.y0.max(acc.y1)
                                    && segment_segment_dist_sq(
                                        ax0, ay0, ax1, ay1, acc.x0, acc.y0, acc.x1, acc.y1,
                                    ) < clearance_sq
                                {
                                    return false;
                                }
                            }
                            cur = entry.next;
                        }
                        true
                    },
                );
                if !kept_clear {
                    collided = true;
                    break;
                }
            }
        }

        if !collided {
            selected_indices.push(curve_idx);
            for win in scratch_norm.windows(2) {
                let [x0, y0] = win[0];
                let [x1, y1] = win[1];
                let seg_idx = segments.len() as u32;
                segments.push(AcceptedSegment { x0, y0, x1, y1 });
                visited_stamp.push(0);

                visit_segment_buckets(
                    x0 * bucket_scale,
                    y0 * bucket_scale,
                    x1 * bucket_scale,
                    y1 * bucket_scale,
                    0.0,
                    |bx, by| {
                        let entry_idx = entries.len() as u32;
                        let prev_head = buckets.push(bx, by, entry_idx);
                        entries.push(BucketEntry {
                            seg_idx,
                            next: prev_head,
                        });
                        true
                    },
                );
            }
        }
    }

    Ok(selected_indices)
}
