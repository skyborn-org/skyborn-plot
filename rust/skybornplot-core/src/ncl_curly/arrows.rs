//! Display-space arrowhead geometry builders for open and filled curly vectors.

use rayon::prelude::*;

use super::{fast_hypot, ArrowGeometryResult, NclCurlyError};

const PARALLEL_ARROW_THRESHOLD: usize = 512;

#[derive(Clone, Copy)]
enum ArrowStyle {
    Open,
    Filled,
}

#[inline]
fn resolve_curve_tip_direction(curve: &[f64], backoff_px: f64) -> Option<(f64, f64, f64, f64)> {
    let n_points = curve.len() / 2;
    if n_points < 2 || !backoff_px.is_finite() {
        return None;
    }
    if curve.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let tip_x = curve[(n_points - 1) * 2];
    let tip_y = curve[(n_points - 1) * 2 + 1];
    let mut tail_x = curve[0];
    let mut tail_y = curve[1];
    let mut remaining = backoff_px.max(0.0);

    for idx in (1..n_points).rev() {
        let right_x = curve[idx * 2];
        let right_y = curve[idx * 2 + 1];
        let left_x = curve[(idx - 1) * 2];
        let left_y = curve[(idx - 1) * 2 + 1];
        let seg_x = right_x - left_x;
        let seg_y = right_y - left_y;
        let seg_length = fast_hypot(seg_x, seg_y);

        if seg_length <= 1e-12 {
            continue;
        }
        if remaining <= seg_length {
            let fraction = remaining / seg_length;
            tail_x = right_x - seg_x * fraction;
            tail_y = right_y - seg_y * fraction;
            break;
        }
        remaining -= seg_length;
    }

    let dir_x = tip_x - tail_x;
    let dir_y = tip_y - tail_y;
    let dir_norm = fast_hypot(dir_x, dir_y);
    if !dir_norm.is_finite() || dir_norm <= 1e-12 {
        return None;
    }

    let inv_dir_norm = 1.0 / dir_norm;
    Some((tip_x, tip_y, dir_x * inv_dir_norm, dir_y * inv_dir_norm))
}

#[inline]
fn build_arrow_vertices_for_curve(
    curve: &[f64],
    head_length_px: f64,
    head_width_px: f64,
    style: ArrowStyle,
) -> Option<[f64; 6]> {
    if !head_length_px.is_finite()
        || head_length_px <= 0.0
        || !head_width_px.is_finite()
        || head_width_px <= 0.0
    {
        return None;
    }
    let backoff_factor = match style {
        ArrowStyle::Open => 1.35,
        ArrowStyle::Filled => 1.25,
    };
    let (tip_x, tip_y, unit_x, unit_y) =
        resolve_curve_tip_direction(curve, head_length_px * backoff_factor)?;

    let base_x = tip_x - unit_x * head_length_px;
    let base_y = tip_y - unit_y * head_length_px;
    let normal_x = -unit_y;
    let normal_y = unit_x;
    let left_x = base_x + normal_x * head_width_px * 0.5;
    let left_y = base_y + normal_y * head_width_px * 0.5;
    let right_x = base_x - normal_x * head_width_px * 0.5;
    let right_y = base_y - normal_y * head_width_px * 0.5;

    match style {
        ArrowStyle::Open => Some([left_x, left_y, tip_x, tip_y, right_x, right_y]),
        ArrowStyle::Filled => Some([tip_x, tip_y, left_x, left_y, right_x, right_y]),
    }
}

fn build_arrow_geometry(
    display_points: &[f64],
    curve_offsets: &[usize],
    head_lengths_px: &[f64],
    head_widths_px: &[f64],
    style: ArrowStyle,
) -> Result<ArrowGeometryResult, NclCurlyError> {
    if display_points.len() % 2 != 0 {
        return Err(NclCurlyError::new("display_points must have shape (M, 2)"));
    }
    let n_curves = head_lengths_px.len();
    if head_widths_px.len() != n_curves {
        return Err(NclCurlyError::new(
            "head_lengths_px and head_widths_px must have the same length",
        ));
    }
    if curve_offsets.len() != n_curves + 1 {
        return Err(NclCurlyError::new(
            "curve_offsets must have length len(head_lengths_px) + 1",
        ));
    }

    let n_points = display_points.len() / 2;
    for idx in 0..n_curves {
        if curve_offsets[idx] > curve_offsets[idx + 1] || curve_offsets[idx + 1] > n_points {
            return Err(NclCurlyError::new(
                "curve_offsets must be monotonic and stay within display_points",
            ));
        }
    }

    if n_curves == 0 {
        return Ok(ArrowGeometryResult {
            vertices: Vec::new(),
            source_positions: Vec::new(),
        });
    }

    let mut vertices = Vec::with_capacity(n_curves * 6);
    let mut source_positions = Vec::with_capacity(n_curves);

    if n_curves >= PARALLEL_ARROW_THRESHOLD {
        let computed: Vec<Option<[f64; 6]>> = (0..n_curves)
            .into_par_iter()
            .map(|curve_idx| {
                let start = curve_offsets[curve_idx];
                let end = curve_offsets[curve_idx + 1];
                build_arrow_vertices_for_curve(
                    &display_points[start * 2..end * 2],
                    head_lengths_px[curve_idx],
                    head_widths_px[curve_idx],
                    style,
                )
            })
            .collect();

        for (curve_idx, verts_opt) in computed.into_iter().enumerate() {
            if let Some(verts) = verts_opt {
                vertices.extend_from_slice(&verts);
                source_positions.push(curve_idx);
            }
        }
    } else {
        for curve_idx in 0..n_curves {
            let start = curve_offsets[curve_idx];
            let end = curve_offsets[curve_idx + 1];
            if let Some(verts) = build_arrow_vertices_for_curve(
                &display_points[start * 2..end * 2],
                head_lengths_px[curve_idx],
                head_widths_px[curve_idx],
                style,
            ) {
                vertices.extend_from_slice(&verts);
                source_positions.push(curve_idx);
            }
        }
    }

    Ok(ArrowGeometryResult {
        vertices,
        source_positions,
    })
}

/// Build batched open-arrow head V-polylines `(K, 3, 2)` in display space.
pub fn build_open_arrow_segments(
    display_points: &[f64],
    curve_offsets: &[usize],
    head_lengths_px: &[f64],
    head_widths_px: &[f64],
) -> Result<ArrowGeometryResult, NclCurlyError> {
    build_arrow_geometry(
        display_points,
        curve_offsets,
        head_lengths_px,
        head_widths_px,
        ArrowStyle::Open,
    )
}

/// Build batched filled-arrow triangle polygons `(K, 3, 2)` in display space.
pub fn build_filled_arrow_polygons(
    display_points: &[f64],
    curve_offsets: &[usize],
    head_lengths_px: &[f64],
    head_widths_px: &[f64],
) -> Result<ArrowGeometryResult, NclCurlyError> {
    build_arrow_geometry(
        display_points,
        curve_offsets,
        head_lengths_px,
        head_widths_px,
        ArrowStyle::Filled,
    )
}
