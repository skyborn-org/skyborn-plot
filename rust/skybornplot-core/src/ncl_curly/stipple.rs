//! Interior cell-lattice stipple candidate generation.

use rayon::prelude::*;

use super::{CellCandidatesResult, NclCurlyError};

const PARALLEL_CELL_CANDIDATE_THRESHOLD: usize = 4096;

#[inline]
fn cell_subdivision_counts(mapped: &[f64], spacing: f64) -> Option<(usize, usize)> {
    let mut min_x = mapped[0];
    let mut max_x = mapped[0];
    let mut min_y = mapped[1];
    let mut max_y = mapped[1];

    for corner in 0..4 {
        let x = mapped[corner * 2];
        let y = mapped[corner * 2 + 1];
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }

    let raw_sub_x = ((max_x - min_x) / spacing).ceil();
    let raw_sub_y = ((max_y - min_y) / spacing).ceil();
    let sub_x = if !raw_sub_x.is_finite() || raw_sub_x < 1.0 {
        1
    } else if raw_sub_x > 12.0 {
        12
    } else {
        raw_sub_x as usize
    };
    let sub_y = if !raw_sub_y.is_finite() || raw_sub_y < 1.0 {
        1
    } else if raw_sub_y > 12.0 {
        12
    } else {
        raw_sub_y as usize
    };
    Some((sub_x, sub_y))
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

    let mut spacing = if spacing_frac.is_finite() {
        spacing_frac
    } else {
        0.03
    };
    if spacing < 1e-6 {
        spacing = 1e-6;
    }

    let mut cell_plans: Vec<Option<(usize, usize)>> = Vec::with_capacity(n_cells);
    let mut total_count = 0usize;
    for cell in 0..n_cells {
        let mapped = &mapped_corners[cell * 8..cell * 8 + 8];
        let plan = cell_subdivision_counts(mapped, spacing);
        total_count += match plan {
            Some((sx, sy)) => sx * sy,
            None => 1,
        };
        cell_plans.push(plan);
    }

    let mut candidate_points = vec![0.0; total_count * 2];
    let mut source_positions = vec![0usize; total_count];

    let fill_cell = |cell: usize,
                     plan: Option<(usize, usize)>,
                     pts_out: &mut [f64],
                     pos_out: &mut [usize]| {
        match plan {
            None => {
                pts_out[0] = source_points[cell * 2];
                pts_out[1] = source_points[cell * 2 + 1];
                pos_out[0] = cell;
            }
            Some((sub_x, sub_y)) => {
                let corner_data = &corners[cell * 8..cell * 8 + 8];
                let mut k = 0;
                for row in 0..sub_y {
                    let vv = (row as f64 + 0.5) / sub_y as f64;
                    let one_minus_v = 1.0 - vv;
                    for col in 0..sub_x {
                        let uu = (col as f64 + 0.5) / sub_x as f64;
                        let one_minus_u = 1.0 - uu;
                        let w00 = one_minus_u * one_minus_v;
                        let w10 = uu * one_minus_v;
                        let w11 = uu * vv;
                        let w01 = one_minus_u * vv;
                        pts_out[k * 2] = w00 * corner_data[0]
                            + w10 * corner_data[2]
                            + w11 * corner_data[4]
                            + w01 * corner_data[6];
                        pts_out[k * 2 + 1] = w00 * corner_data[1]
                            + w10 * corner_data[3]
                            + w11 * corner_data[5]
                            + w01 * corner_data[7];
                        pos_out[k] = cell;
                        k += 1;
                    }
                }
            }
        }
    };

    if n_cells >= PARALLEL_CELL_CANDIDATE_THRESHOLD {
        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut acc = 0usize;
        offsets.push(0);
        for &plan in &cell_plans {
            acc += match plan {
                Some((sx, sy)) => sx * sy,
                None => 1,
            };
            offsets.push(acc);
        }
        let pts_ptr = candidate_points.as_mut_ptr() as usize;
        let pos_ptr = source_positions.as_mut_ptr() as usize;
        cell_plans.par_iter().enumerate().for_each(|(cell, &plan)| {
            let start = offsets[cell];
            let end = offsets[cell + 1];
            let count = end - start;
            // Safety: disjoint [start, end) slices per cell.
            let pts_slice = unsafe {
                std::slice::from_raw_parts_mut((pts_ptr as *mut f64).add(start * 2), count * 2)
            };
            let pos_slice = unsafe {
                std::slice::from_raw_parts_mut((pos_ptr as *mut usize).add(start), count)
            };
            fill_cell(cell, plan, pts_slice, pos_slice);
        });
    } else {
        let mut out_pos = 0usize;
        for (cell, &plan) in cell_plans.iter().enumerate() {
            let count = match plan {
                Some((sx, sy)) => sx * sy,
                None => 1,
            };
            fill_cell(
                cell,
                plan,
                &mut candidate_points[out_pos * 2..(out_pos + count) * 2],
                &mut source_positions[out_pos..out_pos + count],
            );
            out_pos += count;
        }
    }

    Ok(CellCandidatesResult {
        candidate_points,
        source_positions,
    })
}
