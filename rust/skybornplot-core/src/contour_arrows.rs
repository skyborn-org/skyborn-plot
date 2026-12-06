//! Arrowed-contour geometry, straightness scoring, and placement helpers.
//!
//! Pure-Rust implementation matching `skybornplot._core.contour_arrows_core`
//! to IEEE-754 double-precision parity.

use std::cmp::Ordering;

/// 2D Euclidean norm using `sqrt(x * x + y * y)` to match `contour_arrows_core.c`.
#[inline]
fn hypot2(x: f64, y: f64) -> f64 {
    (x * x + y * y).sqrt()
}

/// Clamp `value` to `[lower, upper]`, preserving `NaN` semantics of C `clip_double`.
#[inline]
fn clip_double(value: f64, lower: f64, upper: f64) -> f64 {
    if value < lower {
        lower
    } else if value > upper {
        upper
    } else {
        value
    }
}

/// Precomputed cumulative arc-length profile for O(log N) distance queries.
///
/// Built in a single sequential pass so `total` and every `cum[i]` match
/// sequential C accumulation bit-for-bit.
#[derive(Debug, Clone)]
pub(crate) struct PathProfile {
    cum: Vec<f64>,
    seg_len: Vec<f64>,
    total: f64,
}

impl PathProfile {
    /// Build a cumulative arc-length profile from packed `(nverts, 2)` vertices.
    ///
    /// Returns `None` if `nverts < 2`, `vertices` is too short, any coordinate is
    /// non-finite, or total path length is non-finite or `<= 0.0`.
    pub(crate) fn from_vertices(vertices: &[f64], nverts: usize) -> Option<Self> {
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
            if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                return None;
            }
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = hypot2(dx, dy);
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

    /// Interpolate the `[x, y]` point at `distance` along the polyline.
    #[inline]
    pub(crate) fn point_at_distance(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
    ) -> Option<[f64; 2]> {
        if !distance.is_finite() || nverts < 2 || vertices.len() < nverts * 2 {
            return None;
        }
        let clipped = clip_double(distance, 0.0, self.total);
        let idx = self.cum[1..nverts].partition_point(|&c| c < clipped);
        if idx >= nverts - 1 {
            let last = (nverts - 1) * 2;
            return Some([vertices[last], vertices[last + 1]]);
        }
        let cumulative = self.cum[idx];
        let segment_length = self.seg_len[idx];
        let overshoot = clipped - cumulative;
        let ratio = if segment_length > 0.0 {
            overshoot / segment_length
        } else {
            0.0
        };
        let x0 = vertices[idx * 2];
        let y0 = vertices[idx * 2 + 1];
        let dx = vertices[(idx + 1) * 2] - x0;
        let dy = vertices[(idx + 1) * 2 + 1] - y0;
        Some([x0 + ratio * dx, y0 + ratio * dy])
    }

    /// Estimate the unit forward tangent around `distance` using `probe`.
    #[inline]
    pub(crate) fn local_tangent_at_distance(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        total_length: f64,
        probe: f64,
    ) -> Option<[f64; 2]> {
        let effective_probe = probe.max(1.0);
        let before_distance = 0.0_f64.max(distance - effective_probe);
        let after_distance = total_length.min(distance + effective_probe);

        let before = self.point_at_distance(vertices, nverts, before_distance)?;
        let after = self.point_at_distance(vertices, nverts, after_distance)?;

        let tx = after[0] - before[0];
        let ty = after[1] - before[1];
        let length = hypot2(tx, ty);
        if length <= 0.0 || !length.is_finite() {
            return None;
        }
        Some([tx / length, ty / length])
    }

    /// Score local straightness at `distance` over an arrow span of `arrow_length`.
    #[inline]
    pub(crate) fn local_straightness_score(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        arrow_length: f64,
    ) -> f64 {
        let start = match self.point_at_distance(
            vertices,
            nverts,
            0.0_f64.max(distance - arrow_length),
        ) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };
        let middle = match self.point_at_distance(
            vertices,
            nverts,
            0.0_f64.max(distance - arrow_length * 0.5),
        ) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };
        let end = match self.point_at_distance(vertices, nverts, distance) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };

        score_three_points(start, middle, end, arrow_length)
    }
}

#[inline]
fn score_three_points(
    start: [f64; 2],
    middle: [f64; 2],
    end: [f64; 2],
    arrow_length: f64,
) -> f64 {
    let first_x = middle[0] - start[0];
    let first_y = middle[1] - start[1];
    let second_x = end[0] - middle[0];
    let second_y = end[1] - middle[1];

    let first_length = hypot2(first_x, first_y);
    let second_length = hypot2(second_x, second_y);

    let chord_x = end[0] - start[0];
    let chord_y = end[1] - start[1];
    let chord_length = hypot2(chord_x, chord_y);

    if first_length <= 0.0 || second_length <= 0.0 || chord_length <= 0.0 {
        return f64::NEG_INFINITY;
    }

    let dot_product = first_x * second_x + first_y * second_y;
    let cosine = clip_double(dot_product / (first_length * second_length), -1.0, 1.0);
    let turn_angle = cosine.acos();
    if !turn_angle.is_finite() {
        return f64::NEG_INFINITY;
    }

    let straight_ratio = (chord_length / arrow_length.max(1e-12)).min(1.0);
    straight_ratio - 0.65 * (turn_angle / std::f64::consts::PI)
}

/// Find the `[x, y]` point at arc-length `distance` along a 2D polyline.
///
/// `vertices` must contain at least `nverts * 2` interleaved `[x, y]` coordinates.
/// Returns `None` if `nverts < 2`, `vertices` is too short, `distance` is non-finite,
/// any vertex coordinate is non-finite, or total path length is `<= 0.0`.
pub fn point_at_distance(vertices: &[f64], nverts: usize, distance: f64) -> Option<[f64; 2]> {
    if nverts < 2 || !distance.is_finite() || vertices.len() < nverts * 2 {
        return None;
    }

    let mut total = 0.0_f64;
    for i in 0..(nverts - 1) {
        let x0 = vertices[i * 2];
        let y0 = vertices[i * 2 + 1];
        let x1 = vertices[(i + 1) * 2];
        let y1 = vertices[(i + 1) * 2 + 1];
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return None;
        }
        let dx = x1 - x0;
        let dy = y1 - y0;
        total += hypot2(dx, dy);
    }

    if !total.is_finite() || total <= 0.0 {
        return None;
    }

    let clipped = clip_double(distance, 0.0, total);
    let mut cumulative = 0.0_f64;
    for i in 0..(nverts - 1) {
        let x0 = vertices[i * 2];
        let y0 = vertices[i * 2 + 1];
        let x1 = vertices[(i + 1) * 2];
        let y1 = vertices[(i + 1) * 2 + 1];
        let dx = x1 - x0;
        let dy = y1 - y0;
        let segment_length = hypot2(dx, dy);

        if cumulative + segment_length >= clipped {
            let overshoot = clipped - cumulative;
            let ratio = if segment_length > 0.0 {
                overshoot / segment_length
            } else {
                0.0
            };
            return Some([x0 + ratio * dx, y0 + ratio * dy]);
        }

        cumulative += segment_length;
    }

    let last = (nverts - 1) * 2;
    Some([vertices[last], vertices[last + 1]])
}

/// Estimate the unit forward tangent around `distance` on a display-space path.
///
/// Mirrors `contour_arrows_core.c:local_tangent_at_distance(vertices, distance, total_length, probe)`
/// by sampling `point_at_distance` at `max(0.0, distance - max(probe, 1.0))` and
/// `min(total_length, distance + max(probe, 1.0))`.
pub fn local_tangent_at_distance(
    vertices: &[f64],
    nverts: usize,
    distance: f64,
    total_length: f64,
    probe: f64,
) -> Option<[f64; 2]> {
    let effective_probe = probe.max(1.0);
    let before_distance = 0.0_f64.max(distance - effective_probe);
    let after_distance = total_length.min(distance + effective_probe);

    let before = point_at_distance(vertices, nverts, before_distance)?;
    let after = point_at_distance(vertices, nverts, after_distance)?;

    let tx = after[0] - before[0];
    let ty = after[1] - before[1];
    let length = hypot2(tx, ty);
    if length <= 0.0 || !length.is_finite() {
        return None;
    }
    Some([tx / length, ty / length])
}

/// Score local path straightness at `distance` over an arrow span of `arrow_length`.
///
/// Mirrors `contour_arrows_core.c:local_straightness_score(vertices, distance, arrow_length)`,
/// returning `f64::NEG_INFINITY` for invalid/degenerate spans.
pub fn local_straightness_score(
    vertices: &[f64],
    nverts: usize,
    distance: f64,
    arrow_length: f64,
) -> f64 {
    let start = match point_at_distance(vertices, nverts, 0.0_f64.max(distance - arrow_length)) {
        Some(p) => p,
        None => return f64::NEG_INFINITY,
    };
    let middle =
        match point_at_distance(vertices, nverts, 0.0_f64.max(distance - arrow_length * 0.5)) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };
    let end = match point_at_distance(vertices, nverts, distance) {
        Some(p) => p,
        None => return f64::NEG_INFINITY,
    };

    score_three_points(start, middle, end, arrow_length)
}

#[derive(Debug, Clone, Copy)]
struct ScoredCandidate {
    score: f64,
    distance: f64,
}

/// Select optimal arrow end-distances along a polyline using straightness scoring.
///
/// Mirrors `contour_arrows_core.c:select_arrow_end_distances(vertices, total_length, arrow_count, arrow_length, min_spacing_override)`
/// and returns selected distances sorted in ascending order.
pub fn select_arrow_end_distances(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    min_spacing_override: Option<f64>,
) -> Vec<f64> {
    if arrow_count == 0 || !total_length.is_finite() || total_length <= 0.0 {
        return Vec::new();
    }

    let uniform_fallback = || -> Vec<f64> {
        let spacing = total_length / (arrow_count as f64 + 1.0);
        (0..arrow_count)
            .map(|i| spacing * (i as f64 + 1.0))
            .collect()
    };

    let lower = total_length.min(arrow_length * 1.1);
    let upper = lower.max(total_length - arrow_length * 0.5);
    if upper <= lower {
        return uniform_fallback();
    }

    let Some(profile) = PathProfile::from_vertices(vertices, nverts) else {
        return uniform_fallback();
    };

    select_arrow_end_distances_with_profile(
        vertices,
        nverts,
        &profile,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
    )
}

/// Select optimal arrow end-distances using a precomputed [`PathProfile`].
pub(crate) fn select_arrow_end_distances_with_profile(
    vertices: &[f64],
    nverts: usize,
    profile: &PathProfile,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    min_spacing_override: Option<f64>,
) -> Vec<f64> {
    if arrow_count == 0 || !total_length.is_finite() || total_length <= 0.0 {
        return Vec::new();
    }

    let uniform_fallback = || -> Vec<f64> {
        let spacing = total_length / (arrow_count as f64 + 1.0);
        (0..arrow_count)
            .map(|i| spacing * (i as f64 + 1.0))
            .collect()
    };

    let lower = total_length.min(arrow_length * 1.1);
    let upper = lower.max(total_length - arrow_length * 0.5);
    if upper <= lower {
        return uniform_fallback();
    }

    let raw_sample_count = arrow_count.saturating_mul(28);
    let sample_count = raw_sample_count.clamp(64, 2_800_000);

    let mut scored = Vec::with_capacity(sample_count);
    let denom = (sample_count - 1) as f64;
    let span = upper - lower;
    for i in 0..sample_count {
        let distance = lower + span * (i as f64) / denom;
        let score = profile.local_straightness_score(vertices, nverts, distance, arrow_length);
        if score.is_finite() {
            scored.push(ScoredCandidate { score, distance });
        }
    }

    if scored.is_empty() {
        return uniform_fallback();
    }

    scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));

    let has_explicit_spacing = min_spacing_override.is_some();
    let min_spacing = match min_spacing_override {
        Some(spacing) => spacing,
        None => {
            let adaptive = total_length / ((arrow_count as f64) * 2.2).max(1.0);
            (arrow_length * 2.5).max(adaptive)
        }
    };

    let mut selected: Vec<f64> = Vec::with_capacity(arrow_count);
    for cand in &scored {
        if selected.len() >= arrow_count {
            break;
        }
        let can_add = selected
            .iter()
            .all(|&s| !((cand.distance - s).abs() < min_spacing));
        if can_add {
            selected.push(cand.distance);
        }
    }

    if selected.len() < arrow_count {
        let spacing = total_length / (arrow_count as f64 + 1.0);
        let fallback_min_spacing = if has_explicit_spacing {
            min_spacing.max(arrow_length)
        } else {
            arrow_length
        };
        for i in 1..=arrow_count {
            if selected.len() >= arrow_count {
                break;
            }
            let candidate = spacing * (i as f64);
            let can_add = selected
                .iter()
                .all(|&s| !((candidate - s).abs() < fallback_min_spacing));
            if can_add {
                selected.push(candidate);
            }
        }
    }

    selected.sort_by(|a, b| a.total_cmp(b));
    selected
}

/// Batched arrowhead geometry and span metadata produced in display space.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArrowHeadBatch {
    /// Flattened coordinates:
    /// - `filled`: `count * 6` `f64`s representing `(count, 3, 2)` triangle vertices `[end, left, right]`.
    /// - `line`: `count * 8` `f64`s representing `(count * 2, 2, 2)` barb segments `[[end, left], [end, right]]`.
    pub heads: Vec<f64>,
    /// Flattened `[start_x, start_y, end_x, end_y]` spans (`count * 4` `f64`s, shape `(count, 2, 2)`).
    pub meta: Vec<f64>,
    /// Number of arrowheads emitted.
    pub count: usize,
}

#[inline]
fn allclose_2d(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-8 + 1e-5 * b[0].abs()
        && (a[1] - b[1]).abs() <= 1e-8 + 1e-5 * b[1].abs()
}

fn build_arrow_heads_impl(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
    min_spacing_override: Option<f64>,
    filled: bool,
) -> ArrowHeadBatch {
    if nverts < 2
        || vertices.len() < nverts * 2
        || !total_length.is_finite()
        || total_length <= 0.0
        || arrow_count == 0
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
        || !arrow_size.is_finite()
        || arrow_size <= 0.0
    {
        return ArrowHeadBatch::default();
    }

    let Some(profile) = PathProfile::from_vertices(vertices, nverts) else {
        return ArrowHeadBatch::default();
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

    let per_head = if filled { 6 } else { 8 };
    let mut heads = Vec::with_capacity(distances.len() * per_head);
    let mut meta = Vec::with_capacity(distances.len() * 4);
    let mut written = 0usize;

    for &end_distance in &distances {
        let Some(start) =
            profile.point_at_distance(vertices, nverts, 0.0_f64.max(end_distance - arrow_length))
        else {
            continue;
        };
        let Some(end) = profile.point_at_distance(vertices, nverts, end_distance) else {
            continue;
        };
        if allclose_2d(start, end) {
            continue;
        }

        let vx = end[0] - start[0];
        let vy = end[1] - start[1];
        let vector_length = hypot2(vx, vy);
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
        let half_width = vector_length * arrow_size * 0.5;
        let left_x = start[0] + normal[0] * half_width;
        let left_y = start[1] + normal[1] * half_width;
        let right_x = start[0] - normal[0] * half_width;
        let right_y = start[1] - normal[1] * half_width;

        if filled {
            heads.extend_from_slice(&[end[0], end[1], left_x, left_y, right_x, right_y]);
        } else {
            heads.extend_from_slice(&[
                end[0], end[1], left_x, left_y, end[0], end[1], right_x, right_y,
            ]);
        }
        meta.extend_from_slice(&[start[0], start[1], end[0], end[1]]);
        written += 1;
    }

    ArrowHeadBatch {
        heads,
        meta,
        count: written,
    }
}

/// Build filled triangle arrowheads (`"filled"` style) in a single batched pass.
pub fn build_filled_arrow_triangles(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
    min_spacing_override: Option<f64>,
) -> ArrowHeadBatch {
    build_arrow_heads_impl(
        vertices,
        nverts,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        min_spacing_override,
        true,
    )
}

/// Build flat-backed V-shaped arrowhead segments (`"line"` style) in a single batched pass.
pub fn build_line_arrow_segments(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
    min_spacing_override: Option<f64>,
) -> ArrowHeadBatch {
    build_arrow_heads_impl(
        vertices,
        nverts,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        min_spacing_override,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_at_distance_basic_and_clipping() {
        let verts = [0.0, 0.0, 3.0, 0.0, 3.0, 4.0];
        let p0 = point_at_distance(&verts, 3, -5.0).unwrap();
        assert!((p0[0] - 0.0).abs() < 1e-12 && (p0[1] - 0.0).abs() < 1e-12);

        let p_mid = point_at_distance(&verts, 3, 5.0).unwrap();
        assert!((p_mid[0] - 3.0).abs() < 1e-12 && (p_mid[1] - 2.0).abs() < 1e-12);

        let p_end = point_at_distance(&verts, 3, 99.0).unwrap();
        assert!((p_end[0] - 3.0).abs() < 1e-12 && (p_end[1] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn point_at_distance_rejects_degenerate_and_nonfinite() {
        assert!(point_at_distance(&[0.0, 0.0], 1, 0.5).is_none());
        assert!(point_at_distance(&[0.0, 0.0, 0.0, 0.0], 2, 0.5).is_none());
        assert!(point_at_distance(&[0.0, 0.0, 1.0, 0.0], 2, f64::NAN).is_none());
        assert!(point_at_distance(&[0.0, f64::NAN, 1.0, 0.0], 2, 0.5).is_none());
        assert!(point_at_distance(&[0.0, 0.0, 1.0], 2, 0.5).is_none());
    }

    #[test]
    fn point_at_distance_zero_length_segments() {
        let verts = [0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 4.0, 0.0];
        let p0 = point_at_distance(&verts, 4, 0.0).unwrap();
        assert_eq!(p0, [0.0, 0.0]);
        let p2 = point_at_distance(&verts, 4, 2.0).unwrap();
        assert!((p2[0] - 2.0).abs() < 1e-12 && p2[1].abs() < 1e-12);
        let p4 = point_at_distance(&verts, 4, 4.0).unwrap();
        assert!((p4[0] - 4.0).abs() < 1e-12 && p4[1].abs() < 1e-12);
    }

    #[test]
    fn local_tangent_matches_forward_direction() {
        let verts = [0.0, 0.0, 5.0, 0.0, 6.0, 2.0, 7.0, 0.0, 12.0, 0.0];
        let total = 5.0 + (1.0_f64 + 4.0).sqrt() * 2.0 + 5.0;
        let t = local_tangent_at_distance(&verts, 5, 2.5, total, 0.5).unwrap();
        assert!((t[0] - 1.0).abs() < 1e-12 && t[1].abs() < 1e-12);
    }

    #[test]
    fn straightness_score_prefers_straight_over_bend() {
        let verts = [0.0, 0.0, 5.0, 0.0, 6.0, 2.0, 7.0, 0.0, 12.0, 0.0];
        let straight = local_straightness_score(&verts, 5, 2.5, 1.5);
        let bent = local_straightness_score(&verts, 5, 5.0 + 5.0_f64.sqrt(), 1.5);
        assert!(straight.is_finite());
        assert!(straight > 0.99);
        assert!(straight > bent);
    }

    #[test]
    fn select_arrow_end_distances_respects_spacing_and_avoids_bend() {
        let verts = [0.0, 0.0, 5.0, 0.0, 6.0, 2.0, 7.0, 0.0, 12.0, 0.0];
        let total = 5.0 + (1.0_f64 + 4.0).sqrt() * 2.0 + 5.0;
        let dists = select_arrow_end_distances(&verts, 5, total, 1, 1.5, None);
        assert_eq!(dists.len(), 1);
        assert!((dists[0] - total * 0.5).abs() > 1.0);

        let line = [0.0, 0.0, 100.0, 0.0];
        let d_spaced = select_arrow_end_distances(&line, 2, 100.0, 4, 5.0, Some(90.0));
        assert!(d_spaced.windows(2).all(|w| w[1] - w[0] >= 90.0 - 1e-9));

        let d_tight = select_arrow_end_distances(&line, 2, 100.0, 4, 5.0, Some(95.0));
        assert_eq!(d_tight.len(), 1);

        assert!(select_arrow_end_distances(&line, 2, 100.0, 0, 5.0, None).is_empty());
        assert!(select_arrow_end_distances(&line, 2, 0.0, 2, 5.0, None).is_empty());
    }

    #[test]
    fn select_arrow_end_distances_uniform_fallback_when_short() {
        let line = [0.0, 0.0, 2.0, 0.0];
        let dists = select_arrow_end_distances(&line, 2, 2.0, 2, 3.0, None);
        assert_eq!(dists.len(), 2);
        assert!((dists[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((dists[1] - 4.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn path_profile_matches_standalone_point_and_score() {
        let verts = [0.0, 0.0, 2.5, 1.0, 6.0, 1.5, 9.0, -1.0, 14.0, 0.5];
        let profile = PathProfile::from_vertices(&verts, 5).unwrap();
        let total = profile.total;
        for step in 0..=20 {
            let d = -1.0 + (total + 2.0) * (step as f64) / 20.0;
            let p_fast = profile.point_at_distance(&verts, 5, d).unwrap();
            let p_ref = point_at_distance(&verts, 5, d).unwrap();
            assert_eq!(p_fast, p_ref);

            let s_fast = profile.local_straightness_score(&verts, 5, d, 2.0);
            let s_ref = local_straightness_score(&verts, 5, d, 2.0);
            if s_ref.is_finite() {
                assert_eq!(s_fast, s_ref);
            } else {
                assert_eq!(s_fast.is_finite(), s_ref.is_finite());
            }

            let t_fast = profile.local_tangent_at_distance(&verts, 5, d, total, 0.5);
            let t_ref = local_tangent_at_distance(&verts, 5, d, total, 0.5);
            assert_eq!(t_fast, t_ref);
        }
    }

    #[test]
    fn straightness_and_tangent_handle_nan_and_short_inputs() {
        let verts = [0.0, 0.0, 1.0, 0.0];
        assert_eq!(
            local_straightness_score(&verts, 2, f64::NAN, 0.5),
            f64::NEG_INFINITY
        );
        assert!(local_tangent_at_distance(&verts, 1, 0.5, 1.0, 0.5).is_none());
        assert!(select_arrow_end_distances(&verts, 2, f64::NAN, 2, 0.5, None).is_empty());
        // Invalid vertices still trigger uniform fallback when upper > lower
        let nan_verts = [0.0, f64::NAN, 10.0, 0.0];
        let fallback = select_arrow_end_distances(&nan_verts, 2, 10.0, 2, 1.0, None);
        assert_eq!(fallback.len(), 2);
    }

    #[test]
    fn batched_filled_and_line_arrow_builders_match_geometry() {
        let line = [0.0, 0.0, 100.0, 0.0];
        let tri = build_filled_arrow_triangles(&line, 2, 100.0, 2, 10.0, 0.5, None);
        assert_eq!(tri.count, 2);
        assert_eq!(tri.heads.len(), 12);
        assert_eq!(tri.meta.len(), 8);
        // Horizontal line: tangent=(1,0), normal=(0,1), width=10*0.5=5 -> half=2.5
        let ex0 = tri.heads[0];
        let ey0 = tri.heads[1];
        assert!(ey0.abs() < 1e-12);
        assert!((tri.heads[2] - (ex0 - 10.0)).abs() < 1e-12);
        assert!((tri.heads[3] - 2.5).abs() < 1e-12);
        assert!((tri.heads[4] - (ex0 - 10.0)).abs() < 1e-12);
        assert!((tri.heads[5] - (-2.5)).abs() < 1e-12);

        let seg = build_line_arrow_segments(&line, 2, 100.0, 2, 10.0, 0.5, None);
        assert_eq!(seg.count, 2);
        assert_eq!(seg.heads.len(), 16);
        assert_eq!(seg.meta, tri.meta);
        assert!((seg.heads[0] - ex0).abs() < 1e-12);
        assert!((seg.heads[2] - (ex0 - 10.0)).abs() < 1e-12);
        assert!((seg.heads[3] - 2.5).abs() < 1e-12);
        assert!((seg.heads[6] - (ex0 - 10.0)).abs() < 1e-12);
        assert!((seg.heads[7] - (-2.5)).abs() < 1e-12);

        // Degenerate skip
        let short = [0.0, 0.0, 1e-10, 0.0];
        assert_eq!(
            build_filled_arrow_triangles(&short, 2, 1e-10, 1, 1.0, 0.4, None).count,
            0
        );
        assert_eq!(
            build_line_arrow_segments(&short, 2, 1e-10, 1, 1.0, 0.4, None).count,
            0
        );
    }
}
