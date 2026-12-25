//! Display-space contour arrowhead segment builders.
//!
//! Provides exact 1:1 parity with `skybornplot.contour_core._contour_core.build_arrow_segments`
//! and a batched pure-Rust `build_swept_arrow_segments` delegating to `contour_arrows`.

use std::cmp::Ordering;

use crate::contour_arrows::{
    build_single_path_arrows, fast_hypot, ContourArrowStyle, PathProfile,
    INCOMING_TANGENT_PROBE_FRACTION,
};

/// Display-space arrowhead segments and span metadata for a single contour path.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContourArrowSegments {
    /// Flattened line segments (`count * 2` segments of 2 `(x, y)` points = `count * 8` `f64`s).
    pub heads: Vec<f64>,
    /// Flattened shaft/span metadata (`count` segments of `[start_x, start_y, end_x, end_y]` = `count * 4` `f64`s).
    pub meta: Vec<f64>,
    /// Number of arrowheads emitted.
    pub count: usize,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f64,
    distance: f64,
}

fn select_contour_arrow_distances(
    vertices: &[f64],
    nverts: usize,
    profile: &PathProfile,
    path_length: f64,
    arrow_count: usize,
    arrow_length: f64,
) -> Vec<f64> {
    if arrow_count == 0
        || !path_length.is_finite()
        || path_length <= 0.0
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
    {
        return Vec::new();
    }

    if arrow_count <= 1 {
        return vec![path_length * 0.5];
    }

    let lower = path_length.min(arrow_length);
    let upper = lower.max(path_length - arrow_length * 0.5);
    if upper <= lower {
        let spacing = path_length / (arrow_count as f64);
        return (0..arrow_count)
            .map(|i| spacing * ((i as f64) + 0.5))
            .collect();
    }

    let raw_samples = arrow_count.saturating_mul(28);
    let sample_count = raw_samples.clamp(64, 2_800_000);
    let mut candidates = Vec::with_capacity(sample_count);

    let mut start_cursor = 0usize;
    let mut mid_cursor = 0usize;
    let mut end_cursor = 0usize;
    let mut ahead_cursor = 0usize;
    for i in 0..sample_count {
        let fraction = if sample_count == 1 {
            0.0
        } else {
            (i as f64) / ((sample_count - 1) as f64)
        };
        let distance = lower + fraction * (upper - lower);
        let score = profile.local_straightness_score_cursors(
            vertices,
            nverts,
            distance,
            arrow_length,
            &mut start_cursor,
            &mut mid_cursor,
            &mut end_cursor,
            &mut ahead_cursor,
        );
        if score.is_finite() {
            candidates.push(Candidate { score, distance });
        }
    }

    let mut selected: Vec<f64> = Vec::with_capacity(arrow_count);
    if !candidates.is_empty() {
        candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        let min_spacing =
            (arrow_length * 2.5).max(path_length / ((arrow_count as f64) * 2.2).max(1.0));
        for cand in &candidates {
            if selected.len() >= arrow_count {
                break;
            }
            let ok = selected
                .iter()
                .all(|&s| (cand.distance - s).abs() >= min_spacing);
            if ok {
                selected.push(cand.distance);
            }
        }
    }

    if selected.len() < arrow_count {
        let spacing = path_length / (arrow_count as f64);
        for i in 0..arrow_count {
            if selected.len() >= arrow_count {
                break;
            }
            let distance = spacing * ((i as f64) + 0.5);
            let ok = selected
                .iter()
                .all(|&s| (distance - s).abs() >= arrow_length);
            if ok {
                selected.push(distance);
            }
        }
    }

    selected.sort_by(|a, b| a.total_cmp(b));
    selected
}

/// Build display-space flat-backed V arrowhead line segments for `arrow_contour`.
///
/// Mirrors `skybornplot.contour_core._contour_core.build_arrow_segments` 1:1.
pub fn build_arrow_segments(
    vertices: &[f64],
    nverts: usize,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
) -> ContourArrowSegments {
    if nverts < 2
        || vertices.len() < nverts * 2
        || arrow_count < 1
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
        || !arrow_size.is_finite()
        || arrow_size <= 0.0
    {
        return ContourArrowSegments::default();
    }

    let Some(profile) = PathProfile::from_vertices(vertices, nverts) else {
        return ContourArrowSegments::default();
    };
    let path_length = profile.total_length();
    let distances = select_contour_arrow_distances(
        vertices,
        nverts,
        &profile,
        path_length,
        arrow_count,
        arrow_length,
    );

    let mut heads = Vec::with_capacity(distances.len() * 8);
    let mut meta = Vec::with_capacity(distances.len() * 4);
    let mut written = 0usize;
    let mut start_cursor = 0usize;
    let mut end_cursor = 0usize;

    for &d in &distances {
        let Some([sx, sy]) = profile.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(d - arrow_length),
            &mut start_cursor,
        ) else {
            continue;
        };
        let Some([ex, ey]) = profile.point_at_distance_cursor(vertices, nverts, d, &mut end_cursor)
        else {
            continue;
        };

        let vx = ex - sx;
        let vy = ey - sy;
        let vector_length = fast_hypot(vx, vy);
        if !vector_length.is_finite() || vector_length <= 0.0 {
            continue;
        }

        let [tx, ty] = profile
            .incoming_tangent_at_distance(
                vertices,
                nverts,
                d,
                [ex, ey],
                arrow_length * INCOMING_TANGENT_PROBE_FRACTION,
            )
            .unwrap_or([vx / vector_length, vy / vector_length]);
        let nx = -ty;
        let ny = tx;
        let width = vector_length * arrow_size;
        let bx = sx;
        let by = sy;

        heads.extend_from_slice(&[
            ex,
            ey,
            bx + nx * width * 0.5,
            by + ny * width * 0.5,
            ex,
            ey,
            bx - nx * width * 0.5,
            by - ny * width * 0.5,
        ]);
        meta.extend_from_slice(&[sx, sy, ex, ey]);
        written += 1;
    }

    ContourArrowSegments {
        heads,
        meta,
        count: written,
    }
}

/// Build NCL-style swept-back arrowhead line segments in one batched call.
///
/// Delegates to `contour_arrows::build_single_path_arrows` with
/// [`ContourArrowStyle::Swept`] so single-path and batched builders stay identical.
pub fn build_swept_arrow_segments(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
    arrow_angle: f64,
    min_spacing_override: Option<f64>,
) -> ContourArrowSegments {
    let batch = build_single_path_arrows(
        vertices,
        nverts,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        ContourArrowStyle::Swept,
        arrow_angle,
        min_spacing_override,
    );
    ContourArrowSegments {
        heads: batch.heads,
        meta: batch.meta,
        count: batch.count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_arrow_segments_circle_parity() {
        let n = 80usize;
        let mut verts = Vec::with_capacity(n * 2);
        for i in 0..n {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
            verts.push(th.cos());
            verts.push(th.sin());
        }
        let segs = build_arrow_segments(&verts, n, 2, 0.2, 0.45);
        assert_eq!(segs.count, 2);
        assert_eq!(segs.heads.len(), 16);
        assert_eq!(segs.meta.len(), 8);
        assert!(segs.heads.iter().all(|v| v.is_finite()));
        assert!(segs.meta.iter().all(|v| v.is_finite()));

        // Single arrow uses exact midpoint in _contour_core.c
        let single = build_arrow_segments(&verts, n, 1, 0.2, 0.45);
        assert_eq!(single.count, 1);
        assert!((single.meta[2] - (-1.0)).abs() < 1e-3);
        assert!(single.meta[3].abs() < 1e-2);
    }

    #[test]
    fn build_arrow_segments_closed_degenerate_square() {
        let square = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let segs = build_arrow_segments(&square, 5, 2, 4.0, 0.4);
        assert_eq!(segs.heads.len(), segs.count * 8);
        assert_eq!(segs.meta.len(), segs.count * 4);
        assert!(segs.heads.iter().all(|v| v.is_finite()));
        assert!(segs.meta.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn build_arrow_segments_handles_invalid_inputs() {
        let line = [0.0, 0.0, 10.0, 0.0];
        assert_eq!(build_arrow_segments(&line, 1, 1, 1.0, 0.4).count, 0);
        assert_eq!(build_arrow_segments(&line, 2, 0, 1.0, 0.4).count, 0);
        assert_eq!(build_arrow_segments(&line, 2, 1, 0.0, 0.4).count, 0);
        assert_eq!(build_arrow_segments(&line, 2, 1, 1.0, 0.0).count, 0);
        assert_eq!(
            build_arrow_segments(&[0.0, 0.0, 0.0, 0.0], 2, 1, 1.0, 0.4).count,
            0
        );
        assert_eq!(
            build_arrow_segments(&[0.0, f64::NAN, 1.0, 0.0], 2, 1, 1.0, 0.4).count,
            0
        );
    }

    #[test]
    fn build_swept_arrow_segments_geometry_and_spacing() {
        let line = [0.0, 0.0, 100.0, 0.0];
        let segs = build_swept_arrow_segments(&line, 2, 100.0, 2, 10.0, 0.5, 30.0, None);
        assert_eq!(segs.count, 2);
        assert_eq!(segs.heads.len(), 16);
        assert_eq!(segs.meta.len(), 8);

        // Straight horizontal line: tangent = (1, 0), normal = (0, 1)
        // barb_length = 10 * 0.5 = 5.0
        // barb_left = (ex - 5*cos(30), -5*sin(30))
        // barb_right = (ex - 5*cos(30), +5*sin(30))
        let cos30 = 30.0_f64.to_radians().cos();
        let sin30 = 30.0_f64.to_radians().sin();
        let ex0 = segs.heads[0];
        let ey0 = segs.heads[1];
        assert!((ey0).abs() < 1e-12);
        assert!((segs.heads[2] - (ex0 - 5.0 * cos30)).abs() < 1e-12);
        assert!((segs.heads[3] - (-5.0 * sin30)).abs() < 1e-12);
        assert!((segs.heads[6] - (ex0 - 5.0 * cos30)).abs() < 1e-12);
        assert!((segs.heads[7] - (5.0 * sin30)).abs() < 1e-12);

        // Tight min_spacing_override limits to 1 arrow
        let tight = build_swept_arrow_segments(&line, 2, 100.0, 4, 5.0, 0.45, 22.5, Some(95.0));
        assert_eq!(tight.count, 1);
    }

    #[test]
    fn build_swept_arrow_segments_matches_degenerate_skips() {
        let short = [0.0, 0.0, 1e-10, 0.0];
        let segs = build_swept_arrow_segments(&short, 2, 1e-10, 1, 1.0, 0.45, 22.5, None);
        assert_eq!(segs.count, 0);
    }

    #[test]
    fn build_arrow_segments_multi_arrow_straightness_and_zero_segments() {
        let verts = [
            0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 6.0, 2.0, 7.0, 0.0, 12.0, 0.0, 12.0, 0.0,
        ];
        let segs = build_arrow_segments(&verts, 7, 3, 1.5, 0.45);
        assert_eq!(segs.count, 3);
        assert_eq!(segs.heads.len(), 24);
        assert_eq!(segs.meta.len(), 12);
        // Selected arrows must be in ascending order along the path
        assert!(segs.meta[2] <= segs.meta[6] + 1e-12);
        assert!(segs.meta[6] <= segs.meta[10] + 1e-12);

        let total = 5.0 + 2.0 * (1.0_f64 + 4.0).sqrt() + 5.0;
        let swept = build_swept_arrow_segments(&verts, 7, total, 3, 1.5, 0.45, 22.5, None);
        assert_eq!(swept.count, 3);
        assert_eq!(swept.heads.len(), 24);
        assert_eq!(swept.meta.len(), 12);

        // Non-finite or non-positive min_spacing_override returns empty batch.
        for bad_spacing in [f64::NAN, -1.0, 0.0, f64::INFINITY] {
            assert_eq!(
                build_swept_arrow_segments(&verts, 7, total, 3, 1.5, 0.45, 22.5, Some(bad_spacing))
                    .count,
                0
            );
        }
    }
}
