//! Display-space contour arrowhead segment builders.
//!
//! Provides exact 1:1 parity with `skybornplot.contour_core._contour_core.build_arrow_segments`
//! and a batched pure-Rust `build_swept_arrow_segments` matching
//! `skybornplot._core.contour_arrows._build_arrow_segments_swept_python`.

use std::cmp::Ordering;

use crate::contour_arrows::{fast_hypot, select_arrow_end_distances_with_profile, PathProfile};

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

#[inline]
fn clip_unit(value: f64) -> f64 {
    if value < -1.0 {
        -1.0
    } else if value > 1.0 {
        1.0
    } else {
        value
    }
}

/// Cumulative arc-length profile using overflow-guarded fast inline `sqrt`.
struct ContourPathProfile {
    cum: Vec<f64>,
    seg_len: Vec<f64>,
    total: f64,
}

impl ContourPathProfile {
    fn from_vertices(vertices: &[f64], nverts: usize) -> Option<Self> {
        if nverts < 2 || vertices.len() < nverts * 2 {
            return None;
        }
        let n_seg = nverts - 1;
        let mut cum = Vec::with_capacity(nverts);
        let mut seg_len = Vec::with_capacity(n_seg);
        cum.push(0.0);

        let mut total = 0.0_f64;
        for i in 0..n_seg {
            let x0 = vertices[i * 2];
            let y0 = vertices[i * 2 + 1];
            let x1 = vertices[(i + 1) * 2];
            let y1 = vertices[(i + 1) * 2 + 1];
            let dx = x1 - x0;
            let dy = y1 - y0;
            if !x0.is_finite()
                || !y0.is_finite()
                || !x1.is_finite()
                || !y1.is_finite()
                || !dx.is_finite()
                || !dy.is_finite()
            {
                return None;
            }
            let len = fast_hypot(dx, dy);
            seg_len.push(len);
            total += len;
            cum.push(total);
        }

        if !total.is_finite() || total <= 0.0 {
            return None;
        }

        Some(Self {
            cum,
            seg_len,
            total,
        })
    }

    #[inline]
    fn interpolate_from_index(
        &self,
        vertices: &[f64],
        nverts: usize,
        mut idx: usize,
        clipped: f64,
    ) -> [f64; 2] {
        while idx < nverts - 1 && self.seg_len[idx] <= 0.0 {
            idx += 1;
        }
        if idx >= nverts - 1 {
            let last = (nverts - 1) * 2;
            return [vertices[last], vertices[last + 1]];
        }

        let length = self.seg_len[idx];
        let fraction = (clipped - self.cum[idx]) / length;
        let x0 = vertices[idx * 2];
        let y0 = vertices[idx * 2 + 1];
        let dx = vertices[(idx + 1) * 2] - x0;
        let dy = vertices[(idx + 1) * 2 + 1] - y0;
        [x0 + fraction * dx, y0 + fraction * dy]
    }

    #[inline]
    fn point_at_distance(&self, vertices: &[f64], nverts: usize, distance: f64) -> Option<[f64; 2]> {
        if !distance.is_finite() || nverts < 2 || vertices.len() < nverts * 2 {
            return None;
        }
        let clipped = if distance < 0.0 {
            0.0
        } else if distance > self.total {
            self.total
        } else {
            distance
        };

        let idx = self.cum[1..nverts].partition_point(|&c| c < clipped);
        Some(self.interpolate_from_index(vertices, nverts, idx, clipped))
    }

    #[inline]
    fn point_at_distance_cursor(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        cursor: &mut usize,
    ) -> Option<[f64; 2]> {
        if !distance.is_finite() || nverts < 2 || vertices.len() < nverts * 2 {
            return None;
        }
        let clipped = if distance < 0.0 {
            0.0
        } else if distance > self.total {
            self.total
        } else {
            distance
        };

        let n_seg = nverts - 1;
        let mut idx = *cursor;
        while idx < n_seg && self.cum[idx + 1] < clipped {
            idx += 1;
        }
        *cursor = idx;
        Some(self.interpolate_from_index(vertices, nverts, idx, clipped))
    }

    #[inline]
    fn local_tangent_at_distance(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        path_length: f64,
        probe: f64,
    ) -> Option<[f64; 2]> {
        let effective_probe = probe.max(1.0);
        let before_distance = 0.0_f64.max(distance - effective_probe);
        let after_distance = path_length.min(distance + effective_probe);

        let before = self.point_at_distance(vertices, nverts, before_distance)?;
        let after = self.point_at_distance(vertices, nverts, after_distance)?;

        let tx = after[0] - before[0];
        let ty = after[1] - before[1];
        let length = fast_hypot(tx, ty);
        if length <= 0.0 || !length.is_finite() {
            return None;
        }
        let inv_length = 1.0 / length;
        Some([tx * inv_length, ty * inv_length])
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn local_straightness_score_cursors(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        arrow_length: f64,
        start_cursor: &mut usize,
        mid_cursor: &mut usize,
        end_cursor: &mut usize,
    ) -> f64 {
        let Some([sx, sy]) = self.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(distance - arrow_length),
            start_cursor,
        ) else {
            return f64::NEG_INFINITY;
        };
        let Some([mx, my]) = self.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(distance - arrow_length * 0.5),
            mid_cursor,
        ) else {
            return f64::NEG_INFINITY;
        };
        let Some([ex, ey]) = self.point_at_distance_cursor(vertices, nverts, distance, end_cursor)
        else {
            return f64::NEG_INFINITY;
        };

        let fx = mx - sx;
        let fy = my - sy;
        let sx2 = ex - mx;
        let sy2 = ey - my;
        let first_length = fast_hypot(fx, fy);
        let second_length = fast_hypot(sx2, sy2);
        let chord_length = fast_hypot(ex - sx, ey - sy);
        if first_length <= 0.0 || second_length <= 0.0 || chord_length <= 0.0 {
            return f64::NEG_INFINITY;
        }

        let cosine = clip_unit((fx * sx2 + fy * sy2) / (first_length * second_length));
        let turn_angle = cosine.acos();
        let straight_ratio = (chord_length / arrow_length.max(1e-12)).min(1.0);
        straight_ratio - 0.65 * (turn_angle / std::f64::consts::PI)
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f64,
    distance: f64,
}

fn select_contour_arrow_distances(
    vertices: &[f64],
    nverts: usize,
    profile: &ContourPathProfile,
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

    let lower = path_length.min(arrow_length * 1.1);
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

    let Some(profile) = ContourPathProfile::from_vertices(vertices, nverts) else {
        return ContourArrowSegments::default();
    };
    let path_length = profile.total;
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
            .local_tangent_at_distance(vertices, nverts, d, path_length, arrow_length * 0.25)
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

/// Exact NumPy `np.allclose(a, b, rtol=1e-5, atol=1e-8)` check for 2D points.
#[inline]
fn allclose_2d(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-8 + 1e-5 * b[0].abs()
        && (a[1] - b[1]).abs() <= 1e-8 + 1e-5 * b[1].abs()
}

/// Build NCL-style swept-back arrowhead line segments in one batched call.
///
/// Mirrors `skybornplot._core.contour_arrows._build_arrow_segments_swept_python`
/// (`contour_arrows.py:296-360`) 1:1, eliminating per-arrow Python round-trips.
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
    if nverts < 2
        || vertices.len() < nverts * 2
        || !total_length.is_finite()
        || total_length <= 0.0
        || arrow_count == 0
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
        || !arrow_size.is_finite()
        || arrow_size <= 0.0
        || !arrow_angle.is_finite()
        || matches!(min_spacing_override, Some(s) if !s.is_finite() || s <= 0.0)
    {
        return ContourArrowSegments::default();
    }

    let Some(profile) = PathProfile::from_vertices(vertices, nverts) else {
        return ContourArrowSegments::default();
    };

    let distances = select_arrow_end_distances_with_profile(
        vertices,
        nverts,
        &profile,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
    );

    let theta = arrow_angle.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let mut heads = Vec::with_capacity(distances.len() * 8);
    let mut meta = Vec::with_capacity(distances.len() * 4);
    let mut written = 0usize;
    let mut start_cursor = 0usize;
    let mut end_cursor = 0usize;

    for &end_distance in &distances {
        let Some(start) = profile.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(end_distance - arrow_length),
            &mut start_cursor,
        ) else {
            continue;
        };
        let Some(end) =
            profile.point_at_distance_cursor(vertices, nverts, end_distance, &mut end_cursor)
        else {
            continue;
        };
        if allclose_2d(start, end) {
            continue;
        }

        let vx = end[0] - start[0];
        let vy = end[1] - start[1];
        let vector_length = fast_hypot(vx, vy);
        if !vector_length.is_finite() || vector_length <= 0.0 {
            continue;
        }

        let tangent = profile
            .local_tangent_at_distance(
                vertices,
                nverts,
                end_distance,
                total_length,
                arrow_length * 0.25,
            )
            .unwrap_or([vx / vector_length, vy / vector_length]);
        let normal = [-tangent[1], tangent[0]];
        let barb_length = vector_length * arrow_size;

        let barb_left_x = end[0] - barb_length * (cos_t * tangent[0] + sin_t * normal[0]);
        let barb_left_y = end[1] - barb_length * (cos_t * tangent[1] + sin_t * normal[1]);
        let barb_right_x = end[0] - barb_length * (cos_t * tangent[0] - sin_t * normal[0]);
        let barb_right_y = end[1] - barb_length * (cos_t * tangent[1] - sin_t * normal[1]);

        heads.extend_from_slice(&[
            end[0],
            end[1],
            barb_left_x,
            barb_left_y,
            end[0],
            end[1],
            barb_right_x,
            barb_right_y,
        ]);
        meta.extend_from_slice(&[start[0], start[1], end[0], end[1]]);
        written += 1;
    }

    ContourArrowSegments {
        heads,
        meta,
        count: written,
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
        assert_eq!(build_arrow_segments(&[0.0, 0.0, 0.0, 0.0], 2, 1, 1.0, 0.4).count, 0);
        assert_eq!(build_arrow_segments(&[0.0, f64::NAN, 1.0, 0.0], 2, 1, 1.0, 0.4).count, 0);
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
