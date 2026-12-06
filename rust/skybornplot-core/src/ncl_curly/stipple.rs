//! Interior cell-lattice stipple candidate generation.

use rayon::prelude::*;

use super::{CellCandidatesResult, NclCurlyError};

const PARALLEL_CELL_CANDIDATE_THRESHOLD: usize = 4096;

/// Packed `(sub_x, sub_y)` plan for a cell.
/// `(0, 0)` marks an invalid mapped cell that falls back to its single source point.
#[inline]
fn cell_subdivision_counts(mapped: &[f64], spacing: f64) -> (u8, u8) {
    let x0 = mapped[0];
    let y0 = mapped[1];
    let x1 = mapped[2];
    let y1 = mapped[3];
    let x2 = mapped[4];
    let y2 = mapped[5];
    let x3 = mapped[6];
    let y3 = mapped[7];

    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || !x2.is_finite()
        || !y2.is_finite()
        || !x3.is_finite()
        || !y3.is_finite()
    {
        return (0, 0);
    }

    let min_x = x0.min(x1).min(x2.min(x3));
    let max_x = x0.max(x1).max(x2.max(x3));
    let min_y = y0.min(y1).min(y2.min(y3));
    let max_y = y0.max(y1).max(y2.max(y3));

    let raw_sub_x = ((max_x - min_x) / spacing).ceil();
    let raw_sub_y = ((max_y - min_y) / spacing).ceil();
    let sub_x = if !raw_sub_x.is_finite() || raw_sub_x < 1.0 {
        1u8
    } else if raw_sub_x > 12.0 {
        12u8
    } else {
        raw_sub_x as u8
    };
    let sub_y = if !raw_sub_y.is_finite() || raw_sub_y < 1.0 {
        1u8
    } else if raw_sub_y > 12.0 {
        12u8
    } else {
        raw_sub_y as u8
    };
    (sub_x, sub_y)
}

#[inline]
fn plan_count(plan: (u8, u8)) -> usize {
    if plan.0 == 0 {
        1
    } else {
        (plan.0 as usize) * (plan.1 as usize)
    }
}

#[inline]
fn fill_cell(
    cell: usize,
    plan: (u8, u8),
    corners: &[f64],
    source_points: &[f64],
    pts_out: &mut [f64],
    pos_out: &mut [usize],
) {
    let (sub_x, sub_y) = plan;
    if sub_x == 0 {
        pts_out[0] = source_points[cell * 2];
        pts_out[1] = source_points[cell * 2 + 1];
        pos_out[0] = cell;
        return;
    }

    let c = &corners[cell * 8..cell * 8 + 8];
    let c0x = c[0];
    let c0y = c[1];
    let c1x = c[2];
    let c1y = c[3];
    let c2x = c[4];
    let c2y = c[5];
    let c3x = c[6];
    let c3y = c[7];

    if sub_x == 1 && sub_y == 1 {
        pts_out[0] = 0.25 * (c0x + c1x + c2x + c3x);
        pts_out[1] = 0.25 * (c0y + c1y + c2y + c3y);
        pos_out[0] = cell;
        return;
    }

    let sx = sub_x as usize;
    let sy = sub_y as usize;
    let inv_sub_x = 1.0 / (sx as f64);
    let inv_sub_y = 1.0 / (sy as f64);

    let mut k = 0usize;
    for row in 0..sy {
        let vv = (row as f64 + 0.5) * inv_sub_y;
        let one_minus_v = 1.0 - vv;

        // Endpoints of this horizontal scanline at u = 0 and u = 1.
        let left_x = one_minus_v * c0x + vv * c3x;
        let left_y = one_minus_v * c0y + vv * c3y;
        let right_x = one_minus_v * c1x + vv * c2x;
        let right_y = one_minus_v * c1y + vv * c2y;

        let step_x = (right_x - left_x) * inv_sub_x;
        let step_y = (right_y - left_y) * inv_sub_x;
        let start_x = left_x + 0.5 * step_x;
        let start_y = left_y + 0.5 * step_y;

        for col in 0..sx {
            let fc = col as f64;
            pts_out[k * 2] = start_x + fc * step_x;
            pts_out[k * 2 + 1] = start_y + fc * step_y;
            pos_out[k] = cell;
            k += 1;
        }
    }
}

/// Expand selected scatter cells into interior stipple candidate lattices.
///
/// `corners` and `mapped_corners` have flat shape `(N, 4, 2)` and `source_points` has shape `(N, 2)`.
pub fn generate_cell_candidates(
    corners: &[f64],
    mapped_corners: &[f64],
    source_points: &[f64],
    spacing_frac: f64,
) -> Result<CellCandidatesResult, NclCurlyError> {
    if source_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("source_points must have shape (N, 2)"));
    }
    let n_cells = source_points.len() / 2;
    let expected_corners = n_cells
        .checked_mul(8)
        .ok_or_else(|| NclCurlyError::new("corners dimensions overflow"))?;
    if corners.len() != expected_corners {
        return Err(NclCurlyError::new(
            "corners must have shape (N, 4, 2) matching source_points",
        ));
    }
    if mapped_corners.len() != expected_corners {
        return Err(NclCurlyError::new(
            "mapped_corners must have shape (N, 4, 2) matching source_points",
        ));
    }

    let spacing = if spacing_frac.is_finite() {
        spacing_frac.max(1e-6)
    } else {
        0.03
    };

    if n_cells == 0 {
        return Ok(CellCandidatesResult {
            candidate_points: Vec::new(),
            source_positions: Vec::new(),
        });
    }

    let mut cell_plans: Vec<(u8, u8)> = Vec::with_capacity(n_cells);

    if n_cells >= PARALLEL_CELL_CANDIDATE_THRESHOLD {
        // Single-pass plan + prefix sum construction.
        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut total_count = 0usize;
        offsets.push(0);
        for cell in 0..n_cells {
            let mapped = &mapped_corners[cell * 8..cell * 8 + 8];
            let plan = cell_subdivision_counts(mapped, spacing);
            cell_plans.push(plan);
            total_count += plan_count(plan);
            offsets.push(total_count);
        }

        let mut candidate_points = vec![0.0; total_count * 2];
        let mut source_positions = vec![0usize; total_count];
        let pts_ptr = candidate_points.as_mut_ptr() as usize;
        let pos_ptr = source_positions.as_mut_ptr() as usize;

        const CELL_CHUNK: usize = 256;
        cell_plans
            .par_chunks(CELL_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, plan_chunk)| {
                let base_cell = chunk_idx * CELL_CHUNK;
                let chunk_start = offsets[base_cell];
                let chunk_end = offsets[base_cell + plan_chunk.len()];
                let chunk_total = chunk_end - chunk_start;
                // Safety: each chunk owns a strictly disjoint [chunk_start, chunk_end) range.
                let pts_chunk = unsafe {
                    std::slice::from_raw_parts_mut(
                        (pts_ptr as *mut f64).add(chunk_start * 2),
                        chunk_total * 2,
                    )
                };
                let pos_chunk = unsafe {
                    std::slice::from_raw_parts_mut(
                        (pos_ptr as *mut usize).add(chunk_start),
                        chunk_total,
                    )
                };

                let mut local_pos = 0usize;
                for (offset, &plan) in plan_chunk.iter().enumerate() {
                    let count = plan_count(plan);
                    fill_cell(
                        base_cell + offset,
                        plan,
                        corners,
                        source_points,
                        &mut pts_chunk[local_pos * 2..(local_pos + count) * 2],
                        &mut pos_chunk[local_pos..local_pos + count],
                    );
                    local_pos += count;
                }
            });

        return Ok(CellCandidatesResult {
            candidate_points,
            source_positions,
        });
    }

    let mut total_count = 0usize;
    for cell in 0..n_cells {
        let mapped = &mapped_corners[cell * 8..cell * 8 + 8];
        let plan = cell_subdivision_counts(mapped, spacing);
        cell_plans.push(plan);
        total_count += plan_count(plan);
    }

    let mut candidate_points = vec![0.0; total_count * 2];
    let mut source_positions = vec![0usize; total_count];
    let mut out_pos = 0usize;
    for (cell, &plan) in cell_plans.iter().enumerate() {
        let count = plan_count(plan);
        fill_cell(
            cell,
            plan,
            corners,
            source_points,
            &mut candidate_points[out_pos * 2..(out_pos + count) * 2],
            &mut source_positions[out_pos..out_pos + count],
        );
        out_pos += count;
    }

    Ok(CellCandidatesResult {
        candidate_points,
        source_positions,
    })
}
