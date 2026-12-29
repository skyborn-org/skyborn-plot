//! Arrowed-contour geometry, straightness scoring, and placement helpers.
//!
//! Pure-Rust implementation matching `skybornplot._core.contour_arrows_core`
//! to IEEE-754 double-precision parity.

use std::cmp::Ordering;

use rayon::prelude::*;

const PARALLEL_CONTOUR_BATCH_SEGS: usize = 16;
const PARALLEL_CONTOUR_BATCH_VERTS: usize = 2048;
const CONTOUR_BATCH_CHUNK_SIZE: usize = 16;
const STRAIGHTNESS_TURN_WEIGHT: f64 = 0.65;
const TIP_LOOKAHEAD_FRACTION: f64 = 0.25;
pub(crate) const INCOMING_TANGENT_PROBE_FRACTION: f64 = 0.25;

/// Overflow- and underflow-guarded fast 2D Euclidean norm matching `sqrt(x * x + y * y)`.
#[inline(always)]
pub(crate) fn fast_hypot(x: f64, y: f64) -> f64 {
    let sq = x * x + y * y;
    if sq.is_finite() && (sq > 1e-300 || (x == 0.0 && y == 0.0)) {
        sq.sqrt()
    } else {
        x.hypot(y)
    }
}

/// 2D Euclidean norm using overflow-guarded `sqrt(x * x + y * y)` to match `contour_arrows_core.c`.
#[inline(always)]
fn hypot2(x: f64, y: f64) -> f64 {
    fast_hypot(x, y)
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

/// Precomputed cumulative arc-length profile for O(log N) random or O(1) amortized cursor queries.
///
/// Built in a single sequential pass so `total` and every `cum[i]` match
/// sequential C accumulation bit-for-bit.
#[derive(Debug, Clone, Default)]
pub(crate) struct PathProfile {
    cum: Vec<f64>,
    seg_len: Vec<f64>,
    total: f64,
}

impl PathProfile {
    /// Reuse internal buffers to build a cumulative arc-length profile from packed `(nverts, 2)` vertices.
    ///
    /// Returns `false` if `nverts < 2`, `vertices` is too short, any coordinate is
    /// non-finite, or total path length is non-finite or `<= 0.0`.
    pub(crate) fn reset_from_vertices(&mut self, vertices: &[f64], nverts: usize) -> bool {
        self.cum.clear();
        self.seg_len.clear();
        self.total = 0.0;

        if nverts < 2 || vertices.len() < nverts * 2 {
            return false;
        }
        let n_seg = nverts - 1;
        self.cum.reserve(nverts);
        self.seg_len.reserve(n_seg);
        self.cum.push(0.0);

        let mut total = 0.0_f64;
        for i in 0..n_seg {
            let x0 = vertices[i * 2];
            let y0 = vertices[i * 2 + 1];
            let x1 = vertices[(i + 1) * 2];
            let y1 = vertices[(i + 1) * 2 + 1];
            if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                return false;
            }
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = hypot2(dx, dy);
            self.seg_len.push(len);
            total += len;
            self.cum.push(total);
        }

        if !total.is_finite() || total <= 0.0 {
            return false;
        }

        self.total = total;
        true
    }

    /// Build a cumulative arc-length profile from packed `(nverts, 2)` vertices.
    ///
    /// Returns `None` if `nverts < 2`, `vertices` is too short, any coordinate is
    /// non-finite, or total path length is non-finite or `<= 0.0`.
    pub(crate) fn from_vertices(vertices: &[f64], nverts: usize) -> Option<Self> {
        let mut profile = Self::default();
        if profile.reset_from_vertices(vertices, nverts) {
            Some(profile)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn total_length(&self) -> f64 {
        self.total
    }

    #[inline]
    fn interpolate_at_index(
        &self,
        vertices: &[f64],
        nverts: usize,
        idx: usize,
        clipped: f64,
    ) -> [f64; 2] {
        if idx >= nverts - 1 {
            let last = (nverts - 1) * 2;
            return [vertices[last], vertices[last + 1]];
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
        [x0 + ratio * dx, y0 + ratio * dy]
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
        Some(self.interpolate_at_index(vertices, nverts, idx, clipped))
    }

    /// Interpolate the `[x, y]` point at monotonically non-decreasing `distance` using a linear cursor.
    ///
    /// Produces bit-for-bit identical output to [`Self::point_at_distance`] when queried with
    /// non-decreasing `distance` values starting from `*cursor = 0`.
    #[inline]
    pub(crate) fn point_at_distance_cursor(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        cursor: &mut usize,
    ) -> Option<[f64; 2]> {
        if !distance.is_finite() || nverts < 2 || vertices.len() < nverts * 2 {
            return None;
        }
        let clipped = clip_double(distance, 0.0, self.total);
        let n_seg = nverts - 1;
        let mut idx = *cursor;
        while idx < n_seg && self.cum[idx + 1] < clipped {
            idx += 1;
        }
        *cursor = idx;
        Some(self.interpolate_at_index(vertices, nverts, idx, clipped))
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
        if !distance.is_finite()
            || !total_length.is_finite()
            || total_length <= 0.0
            || !probe.is_finite()
        {
            return None;
        }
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
        let inv_length = 1.0 / length;
        Some([tx * inv_length, ty * inv_length])
    }

    /// Estimate the unit incoming forward tangent ending at `end_distance` using a backward `probe`.
    #[inline]
    pub(crate) fn incoming_tangent_at_distance(
        &self,
        vertices: &[f64],
        nverts: usize,
        end_distance: f64,
        end_point: [f64; 2],
        probe: f64,
    ) -> Option<[f64; 2]> {
        if !end_distance.is_finite() || !probe.is_finite() || probe <= 0.0 {
            return None;
        }
        let before = self.point_at_distance(vertices, nverts, 0.0_f64.max(end_distance - probe))?;
        let tx = end_point[0] - before[0];
        let ty = end_point[1] - before[1];
        let len = hypot2(tx, ty);
        if len > 0.0 && len.is_finite() {
            Some([tx / len, ty / len])
        } else {
            None
        }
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
        if !distance.is_finite() || !arrow_length.is_finite() || arrow_length <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let start =
            match self.point_at_distance(vertices, nverts, 0.0_f64.max(distance - arrow_length)) {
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

        let mut score = score_three_points(start, middle, end, arrow_length);
        if score.is_finite() && distance < self.total {
            let lookahead = arrow_length * TIP_LOOKAHEAD_FRACTION;
            if let Some(ahead) =
                self.point_at_distance(vertices, nverts, self.total.min(distance + lookahead))
            {
                score -= tip_lookahead_penalty(middle, end, ahead);
            }
        }
        score
    }

    /// Score local straightness at monotonically non-decreasing `distance` using 4 linear cursors.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn local_straightness_score_cursors(
        &self,
        vertices: &[f64],
        nverts: usize,
        distance: f64,
        arrow_length: f64,
        start_cursor: &mut usize,
        mid_cursor: &mut usize,
        end_cursor: &mut usize,
        ahead_cursor: &mut usize,
    ) -> f64 {
        if !distance.is_finite() || !arrow_length.is_finite() || arrow_length <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let start = match self.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(distance - arrow_length),
            start_cursor,
        ) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };
        let middle = match self.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(distance - arrow_length * 0.5),
            mid_cursor,
        ) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };
        let end = match self.point_at_distance_cursor(vertices, nverts, distance, end_cursor) {
            Some(p) => p,
            None => return f64::NEG_INFINITY,
        };

        let mut score = score_three_points(start, middle, end, arrow_length);
        if score.is_finite() && distance < self.total {
            let lookahead = arrow_length * TIP_LOOKAHEAD_FRACTION;
            if let Some(ahead) = self.point_at_distance_cursor(
                vertices,
                nverts,
                self.total.min(distance + lookahead),
                ahead_cursor,
            ) {
                score -= tip_lookahead_penalty(middle, end, ahead);
            }
        }
        score
    }
}

#[inline]
fn tip_lookahead_penalty(middle: [f64; 2], end: [f64; 2], ahead: [f64; 2]) -> f64 {
    let second_x = end[0] - middle[0];
    let second_y = end[1] - middle[1];
    let out_x = ahead[0] - end[0];
    let out_y = ahead[1] - end[1];
    let second_length = hypot2(second_x, second_y);
    let out_length = hypot2(out_x, out_y);
    if second_length > 1e-12 && out_length > 1e-12 {
        let tip_cos = clip_double(
            (second_x * out_x + second_y * out_y) / (second_length * out_length),
            -1.0,
            1.0,
        );
        let tip_turn = tip_cos.acos();
        if tip_turn.is_finite() {
            return STRAIGHTNESS_TURN_WEIGHT * (tip_turn / std::f64::consts::PI);
        }
    }
    0.0
}

#[inline]
fn score_three_points(start: [f64; 2], middle: [f64; 2], end: [f64; 2], arrow_length: f64) -> f64 {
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
    straight_ratio - STRAIGHTNESS_TURN_WEIGHT * (turn_angle / std::f64::consts::PI)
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
/// `min(total_length, distance + max(probe, 1.0))` using a single `PathProfile` pass.
pub fn local_tangent_at_distance(
    vertices: &[f64],
    nverts: usize,
    distance: f64,
    total_length: f64,
    probe: f64,
) -> Option<[f64; 2]> {
    if !distance.is_finite()
        || !total_length.is_finite()
        || total_length <= 0.0
        || !probe.is_finite()
    {
        return None;
    }
    let profile = PathProfile::from_vertices(vertices, nverts)?;
    profile.local_tangent_at_distance(vertices, nverts, distance, total_length, probe)
}

/// Score local path straightness at `distance` over an arrow span of `arrow_length`.
///
/// Mirrors `contour_arrows_core.c:local_straightness_score(vertices, distance, arrow_length)`,
/// returning `f64::NEG_INFINITY` for invalid/degenerate spans using a single `PathProfile` pass.
pub fn local_straightness_score(
    vertices: &[f64],
    nverts: usize,
    distance: f64,
    arrow_length: f64,
) -> f64 {
    if !distance.is_finite() || !arrow_length.is_finite() || arrow_length <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let Some(profile) = PathProfile::from_vertices(vertices, nverts) else {
        return f64::NEG_INFINITY;
    };
    profile.local_straightness_score(vertices, nverts, distance, arrow_length)
}

#[derive(Debug, Clone, Copy)]
struct ScoredCandidate {
    score: f64,
    distance: f64,
}

#[inline]
fn min_spacing_override_is_valid(min_spacing_override: Option<f64>) -> bool {
    match min_spacing_override {
        Some(spacing) => spacing.is_finite() && spacing > 0.0,
        None => true,
    }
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
    if arrow_count == 0
        || !total_length.is_finite()
        || total_length <= 0.0
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
        || !min_spacing_override_is_valid(min_spacing_override)
    {
        return Vec::new();
    }

    let uniform_fallback = || -> Vec<f64> {
        let spacing = total_length / (arrow_count as f64 + 1.0);
        (0..arrow_count)
            .map(|i| spacing * (i as f64 + 1.0))
            .collect()
    };

    let lower = total_length.min(arrow_length);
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

#[allow(clippy::too_many_arguments)]
fn select_arrow_end_distances_into(
    vertices: &[f64],
    nverts: usize,
    profile: &PathProfile,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    min_spacing_override: Option<f64>,
    scored: &mut Vec<ScoredCandidate>,
    selected: &mut Vec<f64>,
) {
    scored.clear();
    selected.clear();

    if arrow_count == 0
        || !total_length.is_finite()
        || total_length <= 0.0
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
        || !min_spacing_override_is_valid(min_spacing_override)
    {
        return;
    }

    let fill_uniform_fallback = |out: &mut Vec<f64>| {
        out.clear();
        out.reserve(arrow_count);
        let spacing = total_length / (arrow_count as f64 + 1.0);
        for i in 0..arrow_count {
            out.push(spacing * (i as f64 + 1.0));
        }
    };

    let lower = total_length.min(arrow_length);
    let upper = lower.max(total_length - arrow_length * 0.5);
    if upper <= lower {
        fill_uniform_fallback(selected);
        return;
    }

    let raw_sample_count = arrow_count.saturating_mul(28);
    let sample_count = raw_sample_count.clamp(64, 2_800_000);

    scored.reserve(sample_count);
    let denom = (sample_count - 1) as f64;
    let span = upper - lower;
    let mut start_cursor = 0usize;
    let mut mid_cursor = 0usize;
    let mut end_cursor = 0usize;
    let mut ahead_cursor = 0usize;
    for i in 0..sample_count {
        let distance = lower + span * (i as f64) / denom;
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
            scored.push(ScoredCandidate { score, distance });
        }
    }

    if scored.is_empty() {
        fill_uniform_fallback(selected);
        return;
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

    selected.reserve(arrow_count);
    for cand in scored.iter() {
        if selected.len() >= arrow_count {
            break;
        }
        let can_add = selected
            .iter()
            .all(|&s| (cand.distance - s).abs() >= min_spacing);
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
                .all(|&s| (candidate - s).abs() >= fallback_min_spacing);
            if can_add {
                selected.push(candidate);
            }
        }
    }

    selected.sort_by(|a, b| a.total_cmp(b));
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
    let mut scored = Vec::new();
    let mut selected = Vec::new();
    select_arrow_end_distances_into(
        vertices,
        nverts,
        profile,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
        &mut scored,
        &mut selected,
    );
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

/// Arrowhead geometry style for batched contour arrow construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourArrowStyle {
    /// NCL-style swept-back barb line segments (`2` line segments per arrow).
    Swept,
    /// Flat-backed V line segments (`2` line segments per arrow).
    Line,
    /// Filled triangle polygons (`1` 3-vertex polygon per arrow).
    Filled,
}

impl ContourArrowStyle {
    /// Parse a style name (`"swept"`, `"line"`, or `"filled"`).
    pub fn parse(style: &str) -> Result<Self, String> {
        match style {
            "swept" => Ok(Self::Swept),
            "line" => Ok(Self::Line),
            "filled" => Ok(Self::Filled),
            _ => Err(format!(
                "{style:?} is not a valid arrow style; supported styles are 'swept', 'line', 'filled'"
            )),
        }
    }

    #[inline]
    pub fn head_items_per_arrow(self) -> usize {
        match self {
            Self::Filled => 1,
            Self::Swept | Self::Line => 2,
        }
    }

    #[inline]
    pub fn head_floats_per_arrow(self) -> usize {
        match self {
            Self::Filled => 6,
            Self::Swept | Self::Line => 8,
        }
    }
}

/// Strategy for resolving per-segment arrow length inside [`build_contour_arrows_batch`].
#[derive(Debug, Clone, Copy)]
pub enum ContourArrowLengthSpec<'a> {
    /// Explicit per-segment arrow lengths in display pixels (`len == n_segs`).
    Explicit(&'a [f64]),
    /// Automatic length resolution matching `contour_arrows.py:_add_contour_arrows`.
    Auto {
        arrow_length_px: Option<f64>,
        arrow_length_fraction: f64,
        max_length_px: f64,
        min_length_px: f64,
    },
}

/// Flat packed display-space arrowheads across many contour segments.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContourArrowBatchResult {
    /// Flattened head coordinates:
    /// - `Filled`: `(total_arrows, 3, 2)` (`total_arrows * 6` `f64`s).
    /// - `Swept` / `Line`: `(total_arrows * 2, 2, 2)` (`total_arrows * 8` `f64`s).
    pub heads: Vec<f64>,
    /// Monotonic leading-axis offsets of length `n_segs + 1` into `heads`.
    pub head_offsets: Vec<usize>,
    /// Flattened `[start_x, start_y, end_x, end_y]` shaft spans (`(total_arrows, 2, 2)`).
    pub meta: Vec<f64>,
    /// Monotonic leading-axis offsets of length `n_segs + 1` into `meta`.
    pub meta_offsets: Vec<usize>,
    /// Total number of arrowheads emitted across all segments.
    pub total_arrows: usize,
}

#[inline]
fn allclose_2d(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-8 + 1e-5 * b[0].abs()
        && (a[1] - b[1]).abs() <= 1e-8 + 1e-5 * b[1].abs()
}

#[derive(Default)]
struct ContourArrowScratch {
    profile: PathProfile,
    scored: Vec<ScoredCandidate>,
    selected: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn emit_segment_arrows_into(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
    style: ContourArrowStyle,
    cos_t: f64,
    sin_t: f64,
    min_spacing_override: Option<f64>,
    scratch: &mut ContourArrowScratch,
    heads_out: &mut Vec<f64>,
    meta_out: &mut Vec<f64>,
) -> usize {
    if !total_length.is_finite()
        || total_length <= 0.0
        || arrow_count == 0
        || !arrow_length.is_finite()
        || arrow_length <= 0.0
        || !arrow_size.is_finite()
        || arrow_size <= 0.0
        || !min_spacing_override_is_valid(min_spacing_override)
    {
        return 0;
    }

    select_arrow_end_distances_into(
        vertices,
        nverts,
        &scratch.profile,
        total_length,
        arrow_count,
        arrow_length,
        min_spacing_override,
        &mut scratch.scored,
        &mut scratch.selected,
    );

    let mut written = 0usize;
    let mut start_cursor = 0usize;
    let mut end_cursor = 0usize;

    for &end_distance in &scratch.selected {
        let Some(start) = scratch.profile.point_at_distance_cursor(
            vertices,
            nverts,
            0.0_f64.max(end_distance - arrow_length),
            &mut start_cursor,
        ) else {
            continue;
        };
        let Some(end) = scratch.profile.point_at_distance_cursor(
            vertices,
            nverts,
            end_distance,
            &mut end_cursor,
        ) else {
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

        let tangent = scratch
            .profile
            .incoming_tangent_at_distance(
                vertices,
                nverts,
                end_distance,
                end,
                arrow_length * INCOMING_TANGENT_PROBE_FRACTION,
            )
            .unwrap_or([vx / vector_length, vy / vector_length]);
        let normal = [-tangent[1], tangent[0]];

        match style {
            ContourArrowStyle::Swept => {
                let barb_length = vector_length * arrow_size;
                let barb_left_x = end[0] - barb_length * (cos_t * tangent[0] + sin_t * normal[0]);
                let barb_left_y = end[1] - barb_length * (cos_t * tangent[1] + sin_t * normal[1]);
                let barb_right_x = end[0] - barb_length * (cos_t * tangent[0] - sin_t * normal[0]);
                let barb_right_y = end[1] - barb_length * (cos_t * tangent[1] - sin_t * normal[1]);
                heads_out.extend_from_slice(&[
                    end[0],
                    end[1],
                    barb_left_x,
                    barb_left_y,
                    end[0],
                    end[1],
                    barb_right_x,
                    barb_right_y,
                ]);
            }
            ContourArrowStyle::Filled | ContourArrowStyle::Line => {
                let half_width = vector_length * arrow_size * 0.5;
                let left_x = start[0] + normal[0] * half_width;
                let left_y = start[1] + normal[1] * half_width;
                let right_x = start[0] - normal[0] * half_width;
                let right_y = start[1] - normal[1] * half_width;
                if matches!(style, ContourArrowStyle::Filled) {
                    heads_out
                        .extend_from_slice(&[end[0], end[1], left_x, left_y, right_x, right_y]);
                } else {
                    heads_out.extend_from_slice(&[
                        end[0], end[1], left_x, left_y, end[0], end[1], right_x, right_y,
                    ]);
                }
            }
        }
        meta_out.extend_from_slice(&[start[0], start[1], end[0], end[1]]);
        written += 1;
    }

    written
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_single_path_arrows(
    vertices: &[f64],
    nverts: usize,
    total_length: f64,
    arrow_count: usize,
    arrow_length: f64,
    arrow_size: f64,
    style: ContourArrowStyle,
    arrow_angle: f64,
    min_spacing_override: Option<f64>,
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
        || (matches!(style, ContourArrowStyle::Swept) && !arrow_angle.is_finite())
        || !min_spacing_override_is_valid(min_spacing_override)
    {
        return ArrowHeadBatch::default();
    }

    let mut scratch = ContourArrowScratch::default();
    if !scratch.profile.reset_from_vertices(vertices, nverts) {
        return ArrowHeadBatch::default();
    }

    let (cos_t, sin_t) = if matches!(style, ContourArrowStyle::Swept) {
        let theta = arrow_angle.to_radians();
        (theta.cos(), theta.sin())
    } else {
        (1.0, 0.0)
    };
    let mut heads = Vec::with_capacity(arrow_count * style.head_floats_per_arrow());
    let mut meta = Vec::with_capacity(arrow_count * 4);
    let written = emit_segment_arrows_into(
        vertices,
        nverts,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        style,
        cos_t,
        sin_t,
        min_spacing_override,
        &mut scratch,
        &mut heads,
        &mut meta,
    );

    ArrowHeadBatch {
        heads,
        meta,
        count: written,
    }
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
    let style = if filled {
        ContourArrowStyle::Filled
    } else {
        ContourArrowStyle::Line
    };
    build_single_path_arrows(
        vertices,
        nverts,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        style,
        0.0,
        min_spacing_override,
    )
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

#[inline]
fn resolve_segment_arrow_length(
    seg_idx: usize,
    total_length: f64,
    length_spec: ContourArrowLengthSpec<'_>,
) -> f64 {
    match length_spec {
        ContourArrowLengthSpec::Explicit(lengths) => lengths[seg_idx],
        ContourArrowLengthSpec::Auto {
            arrow_length_px,
            arrow_length_fraction,
            max_length_px,
            min_length_px,
        } => {
            let base = match arrow_length_px {
                Some(abs_len) => abs_len,
                None => (total_length * arrow_length_fraction).min(max_length_px),
            };
            let floor_len = min_length_px.min(total_length * 0.25);
            base.max(floor_len)
        }
    }
}

/// Build display-space arrowheads for a packed batch of contour segments in parallel.
///
/// Uses chunk-reused scratch buffers (`PathProfile`, straightness candidate buffer, selected
/// distances) and Rayon parallelism to eliminate per-segment FFI overhead while returning flat
/// packed `(heads, head_offsets, meta, meta_offsets)` ready for a single inverse transform.
#[allow(clippy::too_many_arguments)]
pub fn build_contour_arrows_batch(
    vertices: &[f64],
    seg_offsets: &[usize],
    arrow_count: usize,
    arrow_size: f64,
    style: ContourArrowStyle,
    arrow_angle: f64,
    length_spec: ContourArrowLengthSpec<'_>,
    min_spacing_override: Option<f64>,
) -> Result<ContourArrowBatchResult, String> {
    if vertices.len() % 2 != 0 {
        return Err("vertices must have shape (N, 2)".to_string());
    }
    if seg_offsets.is_empty() {
        return Err("seg_offsets must contain at least one element".to_string());
    }
    let total_verts = vertices.len() / 2;
    let n_segs = seg_offsets.len() - 1;
    for i in 0..n_segs {
        if seg_offsets[i] > seg_offsets[i + 1] || seg_offsets[i + 1] > total_verts {
            return Err("seg_offsets must be monotonic and stay within vertices".to_string());
        }
    }
    if seg_offsets[0] > total_verts {
        return Err("seg_offsets must be monotonic and stay within vertices".to_string());
    }
    if let ContourArrowLengthSpec::Explicit(lengths) = length_spec {
        if lengths.len() != n_segs {
            return Err("arrow_lengths must have length len(seg_offsets) - 1".to_string());
        }
    }

    let empty_batch = || ContourArrowBatchResult {
        heads: Vec::new(),
        head_offsets: vec![0; n_segs + 1],
        meta: Vec::new(),
        meta_offsets: vec![0; n_segs + 1],
        total_arrows: 0,
    };

    if n_segs == 0
        || arrow_count == 0
        || !arrow_size.is_finite()
        || arrow_size <= 0.0
        || (matches!(style, ContourArrowStyle::Swept) && !arrow_angle.is_finite())
        || !min_spacing_override_is_valid(min_spacing_override)
    {
        return Ok(empty_batch());
    }

    let (cos_t, sin_t) = if matches!(style, ContourArrowStyle::Swept) {
        let theta = arrow_angle.to_radians();
        (theta.cos(), theta.sin())
    } else {
        (1.0, 0.0)
    };
    let head_items = style.head_items_per_arrow();
    let head_floats = style.head_floats_per_arrow();

    let use_parallel =
        n_segs >= PARALLEL_CONTOUR_BATCH_SEGS || total_verts >= PARALLEL_CONTOUR_BATCH_VERTS;

    if !use_parallel {
        let mut scratch = ContourArrowScratch::default();
        let est_arrows = n_segs.saturating_mul(arrow_count);
        let mut heads = Vec::with_capacity(est_arrows.saturating_mul(head_floats));
        let mut meta = Vec::with_capacity(est_arrows.saturating_mul(4));
        let mut head_offsets = Vec::with_capacity(n_segs + 1);
        let mut meta_offsets = Vec::with_capacity(n_segs + 1);
        head_offsets.push(0);
        meta_offsets.push(0);
        let mut total_arrows = 0usize;

        for seg_idx in 0..n_segs {
            let v_start = seg_offsets[seg_idx];
            let v_end = seg_offsets[seg_idx + 1];
            let nverts = v_end - v_start;
            let seg_verts = &vertices[v_start * 2..v_end * 2];
            let emitted = if scratch.profile.reset_from_vertices(seg_verts, nverts) {
                let total_length = scratch.profile.total_length();
                let arrow_length = resolve_segment_arrow_length(seg_idx, total_length, length_spec);
                emit_segment_arrows_into(
                    seg_verts,
                    nverts,
                    total_length,
                    arrow_count,
                    arrow_length,
                    arrow_size,
                    style,
                    cos_t,
                    sin_t,
                    min_spacing_override,
                    &mut scratch,
                    &mut heads,
                    &mut meta,
                )
            } else {
                0
            };
            total_arrows += emitted;
            meta_offsets.push(total_arrows);
            head_offsets.push(total_arrows * head_items);
        }

        return Ok(ContourArrowBatchResult {
            heads,
            head_offsets,
            meta,
            meta_offsets,
            total_arrows,
        });
    }

    struct ChunkArrowOutput {
        heads: Vec<f64>,
        meta: Vec<f64>,
        counts: Vec<usize>,
    }

    let n_chunks = n_segs.div_ceil(CONTOUR_BATCH_CHUNK_SIZE);
    let chunks: Vec<ChunkArrowOutput> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let seg_start = chunk_idx * CONTOUR_BATCH_CHUNK_SIZE;
            let seg_end = (seg_start + CONTOUR_BATCH_CHUNK_SIZE).min(n_segs);
            let seg_count = seg_end - seg_start;
            let est_arrows = seg_count.saturating_mul(arrow_count);
            let mut scratch = ContourArrowScratch::default();
            let mut heads = Vec::with_capacity(est_arrows.saturating_mul(head_floats));
            let mut meta = Vec::with_capacity(est_arrows.saturating_mul(4));
            let mut counts = Vec::with_capacity(seg_count);

            for seg_idx in seg_start..seg_end {
                let v_start = seg_offsets[seg_idx];
                let v_end = seg_offsets[seg_idx + 1];
                let nverts = v_end - v_start;
                let seg_verts = &vertices[v_start * 2..v_end * 2];
                let emitted = if scratch.profile.reset_from_vertices(seg_verts, nverts) {
                    let total_length = scratch.profile.total_length();
                    let arrow_length =
                        resolve_segment_arrow_length(seg_idx, total_length, length_spec);
                    emit_segment_arrows_into(
                        seg_verts,
                        nverts,
                        total_length,
                        arrow_count,
                        arrow_length,
                        arrow_size,
                        style,
                        cos_t,
                        sin_t,
                        min_spacing_override,
                        &mut scratch,
                        &mut heads,
                        &mut meta,
                    )
                } else {
                    0
                };
                counts.push(emitted);
            }

            ChunkArrowOutput {
                heads,
                meta,
                counts,
            }
        })
        .collect();

    let total_head_floats: usize = chunks.iter().map(|c| c.heads.len()).sum();
    let total_meta_floats: usize = chunks.iter().map(|c| c.meta.len()).sum();
    let mut heads = Vec::with_capacity(total_head_floats);
    let mut meta = Vec::with_capacity(total_meta_floats);
    let mut head_offsets = Vec::with_capacity(n_segs + 1);
    let mut meta_offsets = Vec::with_capacity(n_segs + 1);
    head_offsets.push(0);
    meta_offsets.push(0);

    let mut total_arrows = 0usize;
    for chunk in chunks {
        heads.extend_from_slice(&chunk.heads);
        meta.extend_from_slice(&chunk.meta);
        for count in chunk.counts {
            total_arrows += count;
            meta_offsets.push(total_arrows);
            head_offsets.push(total_arrows * head_items);
        }
    }

    Ok(ContourArrowBatchResult {
        heads,
        head_offsets,
        meta,
        meta_offsets,
        total_arrows,
    })
}

/// Output of [`stitch_display_contour_subpaths`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StitchedContourSubpaths {
    /// Flat packed `(M_out, 2)` surviving display-space vertices.
    pub vertices: Vec<f64>,
    /// Monotonic vertex offsets of length `S + 1` into `vertices`.
    pub offsets: Vec<usize>,
    /// Contour level / group identifier for each surviving sub-path (length `S`).
    pub group_ids: Vec<isize>,
    /// Whether the sub-path originated from a closed source contour (length `S`).
    pub raw_closed: Vec<bool>,
    /// Whether the stitched display sub-path is closed (length `S`).
    pub closed: Vec<bool>,
    /// Total display arc-length of each surviving sub-path (length `S`).
    pub lengths: Vec<f64>,
}

#[inline]
fn is_closed_display_path(pts: &[f64]) -> bool {
    let n = pts.len() / 2;
    if n < 3 {
        return false;
    }
    let x0 = pts[0];
    let y0 = pts[1];
    let x1 = pts[(n - 1) * 2];
    let y1 = pts[(n - 1) * 2 + 1];
    (x0 - x1).abs() <= 1e-8 + 1e-5 * x1.abs() && (y0 - y1).abs() <= 1e-8 + 1e-5 * y1.abs()
}

#[inline]
fn signed_area_display(pts: &[f64]) -> f64 {
    let n = pts.len() / 2;
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..(n - 1) {
        sum += pts[i * 2] * pts[(i + 1) * 2 + 1] - pts[(i + 1) * 2] * pts[i * 2 + 1];
    }
    sum += pts[(n - 1) * 2] * pts[1] - pts[0] * pts[(n - 1) * 2 + 1];
    let area = 0.5 * sum;
    if area.is_finite() {
        area
    } else {
        0.0
    }
}

#[inline]
fn polyline_total_length(pts: &[f64]) -> f64 {
    let n = pts.len() / 2;
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for i in 0..(n - 1) {
        let dx = pts[(i + 1) * 2] - pts[i * 2];
        let dy = pts[(i + 1) * 2 + 1] - pts[i * 2 + 1];
        total += hypot2(dx, dy);
    }
    total
}

#[inline]
fn reverse_xy_pairs(pts: &mut [f64]) {
    let n = pts.len() / 2;
    for i in 0..(n / 2) {
        let j = n - 1 - i;
        pts.swap(i * 2, j * 2);
        pts.swap(i * 2 + 1, j * 2 + 1);
    }
}

#[inline]
fn unit_endpoint_tangent(pts: &[f64], at_end: bool) -> Option<[f64; 2]> {
    let nverts = pts.len() / 2;
    if nverts < 2 {
        return None;
    }
    if at_end {
        let p1x = pts[(nverts - 1) * 2];
        let p1y = pts[(nverts - 1) * 2 + 1];
        for idx in (0..(nverts - 1)).rev() {
            let dx = p1x - pts[idx * 2];
            let dy = p1y - pts[idx * 2 + 1];
            let norm = hypot2(dx, dy);
            if norm.is_finite() && norm > 1e-9 {
                let inv = 1.0 / norm;
                return Some([dx * inv, dy * inv]);
            }
        }
    } else {
        let p0x = pts[0];
        let p0y = pts[1];
        for idx in 1..nverts {
            let dx = pts[idx * 2] - p0x;
            let dy = pts[idx * 2 + 1] - p0y;
            let norm = hypot2(dx, dy);
            if norm.is_finite() && norm > 1e-9 {
                let inv = 1.0 / norm;
                return Some([dx * inv, dy * inv]);
            }
        }
    }
    None
}

struct StitchedSubpathItem {
    pts: Vec<f64>,
    raw_closed: bool,
    orient_mode: i8,
}

#[inline]
fn spatial_cell_key(x: f64, y: f64, cell_size: f64) -> Option<(i64, i64)> {
    if !x.is_finite() || !y.is_finite() || !cell_size.is_finite() || cell_size <= 0.0 {
        return None;
    }
    let fx = (x / cell_size).floor();
    let fy = (y / cell_size).floor();
    const CELL_COORD_LIMIT: f64 = 4_503_599_627_370_496.0; // 2^52
    if fx.abs() > CELL_COORD_LIMIT || fy.abs() > CELL_COORD_LIMIT {
        return None;
    }
    Some((fx as i64, fy as i64))
}

#[inline]
fn remove_from_spatial_grid(
    grid: &mut std::collections::HashMap<(i64, i64), Vec<usize>>,
    cell: (i64, i64),
    slot: usize,
) {
    if let Some(bucket) = grid.get_mut(&cell) {
        if let Some(pos) = bucket.iter().position(|&id| id == slot) {
            bucket.swap_remove(pos);
        }
        if bucket.is_empty() {
            grid.remove(&cell);
        }
    }
}

#[inline]
fn enqueue_grid_neighbors(
    grid: &std::collections::HashMap<(i64, i64), Vec<usize>>,
    center: (i64, i64),
    active: &[bool],
    is_open: &[bool],
    in_queue: &mut [bool],
    queue: &mut std::collections::VecDeque<usize>,
) {
    for dx in -1..=1 {
        for dy in -1..=1 {
            if let Some(bucket) = grid.get(&(center.0 + dx, center.1 + dy)) {
                for &slot in bucket {
                    if active[slot] && is_open[slot] && !in_queue[slot] {
                        in_queue[slot] = true;
                        queue.push_back(slot);
                    }
                }
            }
        }
    }
}

fn stitch_group_cyclic_subpaths(items: &mut Vec<StitchedSubpathItem>, tol_px: f64) {
    let n = items.len();
    if n < 2 {
        return;
    }
    let cell_size = if tol_px > 0.0 && tol_px.is_finite() {
        tol_px * (1.0 + 1e-9)
    } else {
        1.0
    };

    let mut active = vec![true; n];
    let mut is_open = vec![false; n];
    let mut start_cells: Vec<Option<(i64, i64)>> = vec![None; n];
    let mut end_cells: Vec<Option<(i64, i64)>> = vec![None; n];
    let mut start_grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::with_capacity(n);
    let mut end_grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::with_capacity(n);
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(n);
    let mut in_queue = vec![false; n];

    let mut open_count = 0usize;
    for (idx, item) in items.iter().enumerate() {
        if item.pts.len() < 4 || is_closed_display_path(&item.pts) {
            continue;
        }
        let Some(sc) = spatial_cell_key(item.pts[0], item.pts[1], cell_size) else {
            continue;
        };
        let Some(ec) = spatial_cell_key(
            item.pts[item.pts.len() - 2],
            item.pts[item.pts.len() - 1],
            cell_size,
        ) else {
            continue;
        };
        is_open[idx] = true;
        start_cells[idx] = Some(sc);
        end_cells[idx] = Some(ec);
        start_grid.entry(sc).or_default().push(idx);
        end_grid.entry(ec).or_default().push(idx);
        queue.push_back(idx);
        in_queue[idx] = true;
        open_count += 1;
    }

    if open_count < 2 {
        return;
    }

    while let Some(idx_a) = queue.pop_front() {
        in_queue[idx_a] = false;
        while active[idx_a] && is_open[idx_a] {
            let Some((cx, cy)) = end_cells[idx_a] else {
                break;
            };
            let pts_a = &items[idx_a].pts;
            let end_ax = pts_a[pts_a.len() - 2];
            let end_ay = pts_a[pts_a.len() - 1];

            let mut match_b: Option<usize> = None;
            let mut start_matches = 0usize;
            'start_search: for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(bucket) = start_grid.get(&(cx + dx, cy + dy)) {
                        for &idx_b in bucket {
                            if idx_b == idx_a {
                                continue;
                            }
                            let pts_b = &items[idx_b].pts;
                            let dist = hypot2(pts_b[0] - end_ax, pts_b[1] - end_ay);
                            if dist <= tol_px {
                                start_matches += 1;
                                match_b = Some(idx_b);
                                if start_matches > 1 {
                                    break 'start_search;
                                }
                            }
                        }
                    }
                }
            }
            if start_matches != 1 {
                break;
            }
            let Some(idx_b) = match_b else {
                break;
            };

            let mut end_matches = 0usize;
            'end_search: for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(bucket) = end_grid.get(&(cx + dx, cy + dy)) {
                        for &idx_other in bucket {
                            let pts_o = &items[idx_other].pts;
                            let dist = hypot2(
                                pts_o[pts_o.len() - 2] - end_ax,
                                pts_o[pts_o.len() - 1] - end_ay,
                            );
                            if dist <= tol_px {
                                end_matches += 1;
                                if end_matches > 1 {
                                    break 'end_search;
                                }
                            }
                        }
                    }
                }
            }
            if end_matches != 1 {
                break;
            }

            let Some(t_end) = unit_endpoint_tangent(&items[idx_a].pts, true) else {
                break;
            };
            let Some(t_start) = unit_endpoint_tangent(&items[idx_b].pts, false) else {
                break;
            };
            if t_end[0] * t_start[0] + t_end[1] * t_start[1] <= 0.5 {
                break;
            }

            let old_end_a_cell = (cx, cy);
            let old_start_b_cell = start_cells[idx_b];
            let old_end_b_cell = end_cells[idx_b];

            if let Some(sc_b) = old_start_b_cell {
                remove_from_spatial_grid(&mut start_grid, sc_b, idx_b);
            }
            if let Some(ec_b) = old_end_b_cell {
                remove_from_spatial_grid(&mut end_grid, ec_b, idx_b);
            }
            remove_from_spatial_grid(&mut end_grid, old_end_a_cell, idx_a);

            let b_pts = std::mem::take(&mut items[idx_b].pts);
            let b_raw_closed = items[idx_b].raw_closed;
            let b_orient = items[idx_b].orient_mode;
            if b_pts.len() > 2 {
                items[idx_a].pts.extend_from_slice(&b_pts[2..]);
            }
            items[idx_a].raw_closed = items[idx_a].raw_closed || b_raw_closed;
            if items[idx_a].orient_mode == 0 {
                items[idx_a].orient_mode = b_orient;
            }
            active[idx_b] = false;
            is_open[idx_b] = false;
            start_cells[idx_b] = None;
            end_cells[idx_b] = None;

            if let Some(sc_b) = old_start_b_cell {
                enqueue_grid_neighbors(
                    &end_grid,
                    sc_b,
                    &active,
                    &is_open,
                    &mut in_queue,
                    &mut queue,
                );
            }
            enqueue_grid_neighbors(
                &end_grid,
                old_end_a_cell,
                &active,
                &is_open,
                &mut in_queue,
                &mut queue,
            );

            if is_closed_display_path(&items[idx_a].pts) {
                is_open[idx_a] = false;
                if let Some(sc_a) = start_cells[idx_a].take() {
                    remove_from_spatial_grid(&mut start_grid, sc_a, idx_a);
                    enqueue_grid_neighbors(
                        &end_grid,
                        sc_a,
                        &active,
                        &is_open,
                        &mut in_queue,
                        &mut queue,
                    );
                }
                end_cells[idx_a] = None;
                if let Some(ec_b) = old_end_b_cell {
                    enqueue_grid_neighbors(
                        &end_grid,
                        ec_b,
                        &active,
                        &is_open,
                        &mut in_queue,
                        &mut queue,
                    );
                }
                break;
            }

            let new_end_cell = spatial_cell_key(
                items[idx_a].pts[items[idx_a].pts.len() - 2],
                items[idx_a].pts[items[idx_a].pts.len() - 1],
                cell_size,
            );
            end_cells[idx_a] = new_end_cell;
            if let Some(ec) = new_end_cell {
                end_grid.entry(ec).or_default().push(idx_a);
            } else {
                is_open[idx_a] = false;
                if let Some(sc_a) = start_cells[idx_a].take() {
                    remove_from_spatial_grid(&mut start_grid, sc_a, idx_a);
                }
                break;
            }
        }
    }

    let mut write = 0usize;
    for read in 0..n {
        if active[read] {
            if write != read {
                items.swap(write, read);
            }
            write += 1;
        }
    }
    items.truncate(write);
}

/// Split non-finite display polygons, stitch per-segment contiguous sub-paths, reunite
/// unique cyclic-seam pairs per group, enforce closed display orientation, and filter
/// degenerate stubs below `min_length_px`.
#[allow(clippy::too_many_arguments)]
pub fn stitch_display_contour_subpaths(
    vertices: &[f64],
    poly_offsets: &[usize],
    segment_ids: &[isize],
    group_ids: &[isize],
    raw_closed_flags: &[bool],
    orient_modes: &[i8],
    tol_px: f64,
    min_length_px: f64,
) -> Result<StitchedContourSubpaths, String> {
    if vertices.len() % 2 != 0 {
        return Err("vertices must have shape (M, 2)".to_string());
    }
    if poly_offsets.is_empty() {
        return Err("poly_offsets must contain at least one element".to_string());
    }
    let total_verts = vertices.len() / 2;
    let n_polys = poly_offsets.len() - 1;
    if poly_offsets[0] > total_verts {
        return Err("poly_offsets must be monotonic and stay within vertices".to_string());
    }
    for i in 0..n_polys {
        if poly_offsets[i] > poly_offsets[i + 1] || poly_offsets[i + 1] > total_verts {
            return Err("poly_offsets must be monotonic and stay within vertices".to_string());
        }
    }
    if segment_ids.len() != n_polys {
        return Err("segment_ids must have length len(poly_offsets) - 1".to_string());
    }
    if group_ids.len() != n_polys {
        return Err("group_ids must have length len(poly_offsets) - 1".to_string());
    }
    if raw_closed_flags.len() != n_polys {
        return Err("raw_closed_flags must have length len(poly_offsets) - 1".to_string());
    }
    if orient_modes.len() != n_polys {
        return Err("orient_modes must have length len(poly_offsets) - 1".to_string());
    }

    if n_polys == 0 {
        return Ok(StitchedContourSubpaths {
            vertices: Vec::new(),
            offsets: vec![0],
            group_ids: Vec::new(),
            raw_closed: Vec::new(),
            closed: Vec::new(),
            lengths: Vec::new(),
        });
    }

    let tol = if tol_px.is_finite() {
        tol_px.max(0.0)
    } else {
        0.0
    };
    let min_len = if min_length_px.is_finite() {
        min_length_px.max(0.0)
    } else {
        0.0
    };

    // Group raw polygons by segment_id preserving first-appearance order.
    let mut seg_order: Vec<isize> = Vec::new();
    let mut seg_polys: std::collections::HashMap<isize, Vec<usize>> =
        std::collections::HashMap::new();
    for (p, &sid) in segment_ids.iter().enumerate() {
        seg_polys
            .entry(sid)
            .or_insert_with(|| {
                seg_order.push(sid);
                Vec::new()
            })
            .push(p);
    }

    // Stages A & B per segment_id, collecting surviving sub-paths by group_id in first-appearance order.
    let mut group_order: Vec<isize> = Vec::new();
    let mut group_map: std::collections::HashMap<isize, Vec<StitchedSubpathItem>> =
        std::collections::HashMap::new();

    for sid in seg_order {
        let poly_list = &seg_polys[&sid];
        let first_p = poly_list[0];
        let gid = group_ids[first_p];
        let orient_mode = orient_modes[first_p];

        let mut stitched: Vec<(Vec<f64>, bool)> = Vec::new();
        for &p in poly_list {
            let v0 = poly_offsets[p];
            let v1 = poly_offsets[p + 1];
            let raw_closed = raw_closed_flags[p];
            if v1 <= v0 + 1 {
                continue;
            }
            // Stage A: split into finite runs of length >= 2.
            let mut run_start: Option<usize> = None;
            for v in v0..=v1 {
                let is_fin =
                    v < v1 && vertices[v * 2].is_finite() && vertices[v * 2 + 1].is_finite();
                match (run_start, is_fin) {
                    (None, true) => run_start = Some(v),
                    (Some(rs), false) => {
                        if v - rs >= 2 {
                            let chunk = &vertices[rs * 2..v * 2];
                            if let Some((prev, prev_rc)) = stitched.last_mut() {
                                let gap = hypot2(
                                    chunk[0] - prev[prev.len() - 2],
                                    chunk[1] - prev[prev.len() - 1],
                                );
                                if gap <= tol {
                                    if chunk.len() > 2 {
                                        prev.extend_from_slice(&chunk[2..]);
                                    }
                                    *prev_rc = *prev_rc || raw_closed;
                                } else {
                                    stitched.push((chunk.to_vec(), raw_closed));
                                }
                            } else {
                                stitched.push((chunk.to_vec(), raw_closed));
                            }
                        }
                        run_start = None;
                    }
                    _ => {}
                }
            }
        }

        if stitched.len() >= 2 {
            let wrap_gap = match (stitched.last(), stitched.first()) {
                (Some((last_pts, _)), Some((first_pts, _))) => hypot2(
                    last_pts[last_pts.len() - 2] - first_pts[0],
                    last_pts[last_pts.len() - 1] - first_pts[1],
                ),
                _ => f64::INFINITY,
            };
            if wrap_gap <= tol {
                if let Some((mut merged_pts, last_rc)) = stitched.pop() {
                    if let Some((first_pts, first_rc)) = stitched.first() {
                        if first_pts.len() > 2 {
                            merged_pts.extend_from_slice(&first_pts[2..]);
                        }
                        stitched[0] = (merged_pts, last_rc || *first_rc);
                    }
                }
            }
        }

        for (pts, rc) in stitched {
            let length = polyline_total_length(&pts);
            if length.is_finite() && length > min_len {
                group_map
                    .entry(gid)
                    .or_insert_with(|| {
                        group_order.push(gid);
                        Vec::new()
                    })
                    .push(StitchedSubpathItem {
                        pts,
                        raw_closed: rc,
                        orient_mode,
                    });
            }
        }
    }

    // Stage C & D per group_id.
    let mut out_vertices = Vec::with_capacity(vertices.len());
    let mut out_offsets = Vec::with_capacity(n_polys + 1);
    let mut out_group_ids = Vec::with_capacity(n_polys);
    let mut out_raw_closed = Vec::with_capacity(n_polys);
    let mut out_closed = Vec::with_capacity(n_polys);
    let mut out_lengths = Vec::with_capacity(n_polys);
    out_offsets.push(0);

    let mut vert_cursor = 0usize;
    for gid in group_order {
        let Some(mut items) = group_map.remove(&gid) else {
            continue;
        };
        stitch_group_cyclic_subpaths(&mut items, tol);

        for mut item in items {
            let closed = is_closed_display_path(&item.pts);
            if closed && item.orient_mode != 0 {
                let area = signed_area_display(&item.pts);
                if area != 0.0 && (area < 0.0) != (item.orient_mode < 0) {
                    reverse_xy_pairs(&mut item.pts);
                }
            }
            let total_length = polyline_total_length(&item.pts);
            if !total_length.is_finite() || total_length <= min_len {
                continue;
            }
            let n_pts = item.pts.len() / 2;
            out_vertices.extend_from_slice(&item.pts);
            vert_cursor += n_pts;
            out_offsets.push(vert_cursor);
            out_group_ids.push(gid);
            out_raw_closed.push(item.raw_closed);
            out_closed.push(closed);
            out_lengths.push(total_length);
        }
    }

    Ok(StitchedContourSubpaths {
        vertices: out_vertices,
        offsets: out_offsets,
        group_ids: out_group_ids,
        raw_closed: out_raw_closed,
        closed: out_closed,
        lengths: out_lengths,
    })
}

/// Output of [`select_contour_label_anchors_batch`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LabelAnchorsBatchResult {
    /// Flat `(S, 2)` display-space anchor coordinates (`NaN` for invalid paths).
    pub anchors: Vec<f64>,
    /// Per-path validity mask of length `S`.
    pub valid: Vec<bool>,
}

fn select_single_label_anchor(
    seg_verts: &[f64],
    nverts: usize,
    mids: &[f64],
    closed: bool,
    n_candidates: usize,
    profile: &mut PathProfile,
    occupied: &mut Vec<f64>,
) -> Option<[f64; 2]> {
    if !profile.reset_from_vertices(seg_verts, nverts) {
        return None;
    }
    let total_length = profile.total_length();
    let (lower, upper) = if closed {
        (0.0, total_length)
    } else {
        let margin = total_length * 0.35;
        (margin, margin.max(total_length - margin))
    };

    let n_mids = mids.len() / 2;
    occupied.clear();
    if n_mids > 0 {
        occupied.reserve(n_mids);
        for m in 0..n_mids {
            let mx = mids[m * 2];
            let my = mids[m * 2 + 1];
            if !mx.is_finite() || !my.is_finite() {
                continue;
            }
            let mut best_idx = 0usize;
            let mut best_d2 = f64::INFINITY;
            for vi in 0..nverts {
                let dx = seg_verts[vi * 2] - mx;
                let dy = seg_verts[vi * 2 + 1] - my;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = vi;
                }
            }
            occupied.push(profile.cum[best_idx]);
        }
    }

    let target = if occupied.is_empty() {
        (lower + upper) * 0.5
    } else if n_candidates <= 1 {
        lower
    } else {
        let span = upper - lower;
        let inv_denom = 1.0 / ((n_candidates - 1) as f64);
        let mut best_gap = f64::NEG_INFINITY;
        let mut best_target = lower;
        for c in 0..n_candidates {
            let cand = lower + span * ((c as f64) * inv_denom);
            let mut min_gap = f64::INFINITY;
            for &occ in occupied.iter() {
                let mut gap = (cand - occ).abs();
                if closed {
                    let wrap = total_length - gap;
                    if wrap < gap {
                        gap = wrap;
                    }
                }
                if gap < min_gap {
                    min_gap = gap;
                }
            }
            if min_gap > best_gap {
                best_gap = min_gap;
                best_target = cand;
            }
        }
        best_target
    };

    let pt = profile.point_at_distance(seg_verts, nverts, target)?;
    if pt[0].is_finite() && pt[1].is_finite() {
        Some(pt)
    } else {
        None
    }
}

/// Select display-space label anchor points farthest from arrowheads for a batch of contour paths.
///
/// Mirrors `_label_anchor_away_from_arrows` 1:1 while executing in parallel via Rayon with
/// reusable per-chunk `PathProfile` and `occupied` scratch buffers.
pub fn select_contour_label_anchors_batch(
    vertices: &[f64],
    path_offsets: &[usize],
    arrow_midpoints: &[f64],
    midpoint_offsets: &[usize],
    closed_flags: &[bool],
    n_candidates: usize,
) -> Result<LabelAnchorsBatchResult, String> {
    if vertices.len() % 2 != 0 {
        return Err("vertices must have shape (M, 2)".to_string());
    }
    if arrow_midpoints.len() % 2 != 0 {
        return Err("arrow_midpoints must have shape (K, 2)".to_string());
    }
    if path_offsets.is_empty() {
        return Err("path_offsets must contain at least one element".to_string());
    }
    let total_verts = vertices.len() / 2;
    let total_mids = arrow_midpoints.len() / 2;
    let n_paths = path_offsets.len() - 1;
    if midpoint_offsets.len() != n_paths + 1 {
        return Err("midpoint_offsets must have length len(path_offsets)".to_string());
    }
    if closed_flags.len() != n_paths {
        return Err("closed_flags must have length len(path_offsets) - 1".to_string());
    }
    if n_candidates == 0 {
        return Err("n_candidates must be at least 1".to_string());
    }
    if path_offsets[0] > total_verts {
        return Err("path_offsets must be monotonic and stay within vertices".to_string());
    }
    if midpoint_offsets[0] > total_mids {
        return Err(
            "midpoint_offsets must be monotonic and stay within arrow_midpoints".to_string(),
        );
    }
    for i in 0..n_paths {
        if path_offsets[i] > path_offsets[i + 1] || path_offsets[i + 1] > total_verts {
            return Err("path_offsets must be monotonic and stay within vertices".to_string());
        }
        if midpoint_offsets[i] > midpoint_offsets[i + 1] || midpoint_offsets[i + 1] > total_mids {
            return Err(
                "midpoint_offsets must be monotonic and stay within arrow_midpoints".to_string(),
            );
        }
    }

    let mut anchors = vec![f64::NAN; n_paths * 2];
    let mut valid = vec![false; n_paths];
    if n_paths == 0 {
        return Ok(LabelAnchorsBatchResult { anchors, valid });
    }

    let use_parallel =
        n_paths >= PARALLEL_CONTOUR_BATCH_SEGS || total_verts >= PARALLEL_CONTOUR_BATCH_VERTS;

    if !use_parallel {
        let mut profile = PathProfile::default();
        let mut occupied = Vec::with_capacity(16);
        for i in 0..n_paths {
            let v0 = path_offsets[i];
            let v1 = path_offsets[i + 1];
            let m0 = midpoint_offsets[i];
            let m1 = midpoint_offsets[i + 1];
            if let Some(pt) = select_single_label_anchor(
                &vertices[v0 * 2..v1 * 2],
                v1 - v0,
                &arrow_midpoints[m0 * 2..m1 * 2],
                closed_flags[i],
                n_candidates,
                &mut profile,
                &mut occupied,
            ) {
                anchors[i * 2] = pt[0];
                anchors[i * 2 + 1] = pt[1];
                valid[i] = true;
            }
        }
    } else {
        anchors
            .par_chunks_mut(CONTOUR_BATCH_CHUNK_SIZE * 2)
            .zip(valid.par_chunks_mut(CONTOUR_BATCH_CHUNK_SIZE))
            .enumerate()
            .for_each(|(chunk_idx, (a_chunk, v_chunk))| {
                let base = chunk_idx * CONTOUR_BATCH_CHUNK_SIZE;
                let mut profile = PathProfile::default();
                let mut occupied = Vec::with_capacity(16);
                for offset in 0..v_chunk.len() {
                    let i = base + offset;
                    let v0 = path_offsets[i];
                    let v1 = path_offsets[i + 1];
                    let m0 = midpoint_offsets[i];
                    let m1 = midpoint_offsets[i + 1];
                    if let Some(pt) = select_single_label_anchor(
                        &vertices[v0 * 2..v1 * 2],
                        v1 - v0,
                        &arrow_midpoints[m0 * 2..m1 * 2],
                        closed_flags[i],
                        n_candidates,
                        &mut profile,
                        &mut occupied,
                    ) {
                        a_chunk[offset * 2] = pt[0];
                        a_chunk[offset * 2 + 1] = pt[1];
                        v_chunk[offset] = true;
                    }
                }
            });
    }

    Ok(LabelAnchorsBatchResult { anchors, valid })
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

    #[test]
    fn bug16_guards_arrow_length_and_min_spacing_override() {
        let line = [0.0, 0.0, 100.0, 0.0];
        // Negative / zero / NaN / inf arrow_length must return empty (never negative distances)
        for bad_len in [-5.0, 0.0, f64::NAN, f64::INFINITY] {
            assert!(select_arrow_end_distances(&line, 2, 100.0, 3, bad_len, None).is_empty());
            assert_eq!(
                local_straightness_score(&line, 2, 50.0, bad_len),
                f64::NEG_INFINITY
            );
        }
        // Invalid min_spacing_override (NaN / <=0 / inf) must not bypass spacing check
        for bad_spacing in [f64::NAN, -1.0, 0.0, f64::INFINITY] {
            assert!(
                select_arrow_end_distances(&line, 2, 100.0, 3, 5.0, Some(bad_spacing)).is_empty()
            );
            assert_eq!(
                build_filled_arrow_triangles(&line, 2, 100.0, 3, 5.0, 0.4, Some(bad_spacing)).count,
                0
            );
            assert_eq!(
                build_line_arrow_segments(&line, 2, 100.0, 3, 5.0, 0.4, Some(bad_spacing)).count,
                0
            );
        }
    }

    #[test]
    fn build_contour_arrows_batch_matches_single_path_serial_and_parallel() {
        // Build 24 diverse paths (triggers parallel path >= 16) across all 3 styles.
        let mut all_verts = Vec::new();
        let mut offsets = vec![0usize];
        let mut lengths = Vec::new();
        for p in 0..24 {
            let n = 40usize;
            let radius = 80.0 + (p as f64) * 5.0;
            for i in 0..n {
                let th = 1.6 * std::f64::consts::PI * (i as f64) / ((n - 1) as f64);
                all_verts.push(radius * th.cos());
                all_verts.push(radius * th.sin());
            }
            offsets.push(all_verts.len() / 2);
            lengths.push(10.0 + (p % 4) as f64);
        }

        for style in [
            ContourArrowStyle::Swept,
            ContourArrowStyle::Line,
            ContourArrowStyle::Filled,
        ] {
            let batch = build_contour_arrows_batch(
                &all_verts,
                &offsets,
                3,
                0.45,
                style,
                22.5,
                ContourArrowLengthSpec::Explicit(&lengths),
                None,
            )
            .unwrap();
            assert_eq!(batch.head_offsets.len(), 25);
            assert_eq!(batch.meta_offsets.len(), 25);

            for p in 0..24 {
                let v0 = offsets[p];
                let v1 = offsets[p + 1];
                let seg = &all_verts[v0 * 2..v1 * 2];
                let n = v1 - v0;
                let total = PathProfile::from_vertices(seg, n).unwrap().total_length();
                let (ref_heads, ref_meta, ref_count) = match style {
                    ContourArrowStyle::Filled => {
                        let b =
                            build_filled_arrow_triangles(seg, n, total, 3, lengths[p], 0.45, None);
                        (b.heads, b.meta, b.count)
                    }
                    ContourArrowStyle::Line => {
                        let b = build_line_arrow_segments(seg, n, total, 3, lengths[p], 0.45, None);
                        (b.heads, b.meta, b.count)
                    }
                    ContourArrowStyle::Swept => {
                        let b = crate::contour::build_swept_arrow_segments(
                            seg, n, total, 3, lengths[p], 0.45, 22.5, None,
                        );
                        (b.heads, b.meta, b.count)
                    }
                };

                let m0 = batch.meta_offsets[p];
                let m1 = batch.meta_offsets[p + 1];
                assert_eq!(m1 - m0, ref_count);
                assert_eq!(&batch.meta[m0 * 4..m1 * 4], ref_meta.as_slice());

                let h0 = batch.head_offsets[p];
                let h1 = batch.head_offsets[p + 1];
                let floats_per_item = if matches!(style, ContourArrowStyle::Filled) {
                    6
                } else {
                    4
                };
                assert_eq!(
                    &batch.heads[h0 * floats_per_item..h1 * floats_per_item],
                    ref_heads.as_slice()
                );
            }
        }
    }

    #[test]
    fn stitch_display_contour_subpaths_stages_a_to_d() {
        // Poly 0 & 1 (seg 0, group 0, orient=-1 CW): CCW square split into two adjacent chunks + NaN split + tiny stub
        // Poly 2 & 3 (seg 1 & 2, group 1, orient=0): open line split across cyclic seam with smooth tangent
        let verts = vec![
            // poly 0: finite run 1 + NaN + finite run 2 (contiguous with poly 1)
            0.0,
            0.0,
            10.0,
            0.0,
            f64::NAN,
            f64::NAN,
            10.0,
            0.0,
            10.0,
            10.0,
            // poly 1: continues to close the CCW square back at (0, 0)
            10.0,
            10.0,
            0.0,
            10.0,
            0.0,
            0.0,
            // poly 2 (seg 1, group 1): open horizontal left half
            0.0,
            50.0,
            20.0,
            50.0,
            // poly 3 (seg 2, group 1): open horizontal right half matching (20, 50) smoothly
            20.005,
            50.0,
            40.0,
            50.0,
            // poly 4 (seg 3, group 1): degenerate stub < min_length_px
            100.0,
            100.0,
            100.1,
            100.0,
        ];
        let poly_offsets = vec![0, 5, 8, 10, 12, 14];
        let seg_ids = vec![0, 0, 1, 2, 3];
        let grp_ids = vec![0, 0, 1, 1, 1];
        let raw_closed = vec![true, true, false, true, false];
        let orient_modes = vec![-1i8, -1, 0, 0, 0];

        let res = stitch_display_contour_subpaths(
            &verts,
            &poly_offsets,
            &seg_ids,
            &grp_ids,
            &raw_closed,
            &orient_modes,
            1e-2,
            0.5,
        )
        .unwrap();

        assert_eq!(res.group_ids, vec![0, 1]);
        assert_eq!(res.closed, vec![true, false]);
        assert_eq!(res.raw_closed, vec![true, true]);

        // Group 0 closed square was CCW (+100 area) -> reversed to CW (-100 area) by orient_mode=-1
        let s0 = &res.vertices[res.offsets[0] * 2..res.offsets[1] * 2];
        assert!(signed_area_display(s0) < 0.0);
        assert!((res.lengths[0] - 40.0).abs() < 1e-12);

        // Group 1 reunited cyclic open line: (0,50) -> (20,50) -> (40,50), length ~40
        let s1 = &res.vertices[res.offsets[1] * 2..res.offsets[2] * 2];
        assert_eq!(s1.len() / 2, 3);
        assert!((res.lengths[1] - 40.0).abs() < 1e-2);
    }

    #[test]
    fn select_contour_label_anchors_batch_open_closed_and_parallel() {
        // 20 paths (triggers parallel path >= 16): mix of open, closed, no-midpoint, and invalid
        let mut verts = Vec::new();
        let mut p_offs = vec![0usize];
        let mut mids = Vec::new();
        let mut m_offs = vec![0usize];
        let mut closed = Vec::new();

        // Path 0: open line [0, 100] with midpoint at x=50 -> picks 35 or 65 (first tie: 35)
        for i in 0..=100 {
            verts.push(i as f64);
            verts.push(0.0);
        }
        p_offs.push(verts.len() / 2);
        mids.extend_from_slice(&[50.0, 0.0]);
        m_offs.push(mids.len() / 2);
        closed.push(false);

        // Path 1: closed circle with midpoint at angle=0 -> anchor near opposite side (-R, 0)
        let n_c = 120usize;
        for i in 0..=n_c {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / (n_c as f64);
            verts.push(50.0 * th.cos());
            verts.push(50.0 * th.sin());
        }
        p_offs.push(verts.len() / 2);
        mids.extend_from_slice(&[50.0, 0.0]);
        m_offs.push(mids.len() / 2);
        closed.push(true);

        // Path 2: degenerate single point -> invalid
        verts.extend_from_slice(&[5.0, 5.0]);
        p_offs.push(verts.len() / 2);
        m_offs.push(mids.len() / 2);
        closed.push(false);

        // Paths 3..20: open lines with no midpoints -> exact center (50, y)
        for p in 3..20 {
            verts.extend_from_slice(&[0.0, p as f64, 100.0, p as f64]);
            p_offs.push(verts.len() / 2);
            m_offs.push(mids.len() / 2);
            closed.push(false);
        }

        let res = select_contour_label_anchors_batch(&verts, &p_offs, &mids, &m_offs, &closed, 200)
            .unwrap();
        assert_eq!(res.valid.len(), 20);
        assert!(res.valid[0]);
        assert!((res.anchors[0] - 35.0).abs() < 1e-9);
        assert!(res.valid[1]);
        assert!(res.anchors[2] < -49.0 && res.anchors[3].abs() < 3.0);
        assert!(!res.valid[2]);
        assert!(res.anchors[4].is_nan());
        for p in 3..20 {
            assert!(res.valid[p]);
            assert!((res.anchors[p * 2] - 50.0).abs() < 1e-12);
            assert!((res.anchors[p * 2 + 1] - p as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn diamond_mre_swept_barbs_lie_on_opposite_sides_with_symmetric_angles() {
        let disp_verts = [
            225.95, 332.40, 226.66, 331.89, 228.71, 327.28, 225.95, 323.05, 223.67, 327.28, 225.31,
            331.89, 225.95, 332.40,
        ];
        let nverts = disp_verts.len() / 2;
        let profile = PathProfile::from_vertices(&disp_verts, nverts).unwrap();
        let total = profile.total_length();
        let arrow_length = 5.371;
        let arrow_size = 0.50;
        let arrow_angle = 22.5;

        let dists = select_arrow_end_distances(&disp_verts, nverts, total, 1, arrow_length, None);
        assert_eq!(dists.len(), 1);
        let batch = build_single_path_arrows(
            &disp_verts,
            nverts,
            total,
            1,
            arrow_length,
            arrow_size,
            ContourArrowStyle::Swept,
            arrow_angle,
            None,
        );
        assert_eq!(batch.count, 1);
        assert_eq!(batch.heads.len(), 8);

        let end = [batch.heads[0], batch.heads[1]];
        let left_barb = [batch.heads[2] - end[0], batch.heads[3] - end[1]];
        let right_barb = [batch.heads[6] - end[0], batch.heads[7] - end[1]];
        let left_len = hypot2(left_barb[0], left_barb[1]);
        let right_len = hypot2(right_barb[0], right_barb[1]);
        assert!(left_len > 0.0 && right_len > 0.0);

        let edge_dir = profile
            .incoming_tangent_at_distance(
                &disp_verts,
                nverts,
                dists[0],
                end,
                arrow_length * INCOMING_TANGENT_PROBE_FRACTION,
            )
            .unwrap();
        let cross_left = edge_dir[0] * left_barb[1] - edge_dir[1] * left_barb[0];
        let cross_right = edge_dir[0] * right_barb[1] - edge_dir[1] * right_barb[0];
        assert!(
            cross_left * cross_right < 0.0,
            "barbs must lie on opposite sides of incoming contour edge: cross_left={cross_left}, cross_right={cross_right}"
        );

        let back = [-edge_dir[0], -edge_dir[1]];
        let angle_left = clip_double(
            (back[0] * left_barb[0] + back[1] * left_barb[1]) / left_len,
            -1.0,
            1.0,
        )
        .acos()
        .to_degrees();
        let angle_right = clip_double(
            (back[0] * right_barb[0] + back[1] * right_barb[1]) / right_len,
            -1.0,
            1.0,
        )
        .acos()
        .to_degrees();
        assert!((angle_left - arrow_angle).abs() < 1e-6);
        assert!((angle_right - arrow_angle).abs() < 1e-6);
    }

    #[test]
    fn polygonal_loop_avoids_corners_and_cursor_matches_random_access() {
        let square = [0.0, 0.0, 40.0, 0.0, 40.0, 40.0, 0.0, 40.0, 0.0, 0.0];
        let nverts = square.len() / 2;
        let profile = PathProfile::from_vertices(&square, nverts).unwrap();
        let total = profile.total_length();
        let arrow_length = 4.0;

        let dists = select_arrow_end_distances(&square, nverts, total, 4, arrow_length, None);
        assert_eq!(dists.len(), 4);
        for &d in &dists {
            let score = profile.local_straightness_score(&square, nverts, d, arrow_length);
            assert!(
                score > 0.99,
                "expected straight-edge placement (> 0.99), got d={d}, score={score}"
            );
            for corner in [0.0_f64, 40.0, 80.0, 120.0, 160.0] {
                assert!(
                    (d - corner).abs() >= arrow_length * 0.5,
                    "arrow tip d={d} placed too close to corner {corner}"
                );
            }
        }

        // Verify cursor-based scoring matches random-access scoring bit-for-bit.
        let mut sc = 0usize;
        let mut mc = 0usize;
        let mut ec = 0usize;
        let mut ac = 0usize;
        for step in 0..=160 {
            let d = step as f64;
            let s_rand = profile.local_straightness_score(&square, nverts, d, arrow_length);
            let s_curs = profile.local_straightness_score_cursors(
                &square,
                nverts,
                d,
                arrow_length,
                &mut sc,
                &mut mc,
                &mut ec,
                &mut ac,
            );
            assert_eq!(s_rand.to_bits(), s_curs.to_bits());
        }
    }

    #[test]
    fn batch_zero_arrow_length_skips_only_that_path() {
        let verts = [
            0.0, 0.0, 100.0, 0.0, // path 0
            0.0, 20.0, 100.0, 20.0, // path 1 (arrow_length == 0.0)
            0.0, 40.0, 100.0, 40.0, // path 2
        ];
        let seg_offsets = [0, 2, 4, 6];
        let lengths = [10.0, 0.0, 10.0];

        let batch = build_contour_arrows_batch(
            &verts,
            &seg_offsets,
            2,
            0.5,
            ContourArrowStyle::Swept,
            22.5,
            ContourArrowLengthSpec::Explicit(&lengths),
            None,
        )
        .unwrap();

        assert_eq!(batch.meta_offsets[1] - batch.meta_offsets[0], 2);
        assert_eq!(batch.meta_offsets[2] - batch.meta_offsets[1], 0);
        assert_eq!(batch.meta_offsets[3] - batch.meta_offsets[2], 2);
        assert_eq!(batch.total_arrows, 4);
    }

    fn stitch_group_cyclic_subpaths_bruteforce_oracle(
        items: &mut Vec<StitchedSubpathItem>,
        tol_px: f64,
    ) {
        if items.len() < 2 {
            return;
        }
        let mut open_indices: Vec<usize> = Vec::with_capacity(items.len());
        let mut merged = true;
        while merged && items.len() >= 2 {
            merged = false;
            open_indices.clear();
            for (idx, item) in items.iter().enumerate() {
                if !is_closed_display_path(&item.pts) {
                    open_indices.push(idx);
                }
            }
            if open_indices.len() < 2 {
                break;
            }
            for (pos_a, &idx_a) in open_indices.iter().enumerate() {
                let pts_a = &items[idx_a].pts;
                let end_ax = pts_a[pts_a.len() - 2];
                let end_ay = pts_a[pts_a.len() - 1];
                let mut match_pos_b: Option<usize> = None;
                let mut start_matches = 0usize;
                for (pos_b, &idx_b) in open_indices.iter().enumerate() {
                    if pos_b == pos_a {
                        continue;
                    }
                    let pts_b = &items[idx_b].pts;
                    if hypot2(pts_b[0] - end_ax, pts_b[1] - end_ay) <= tol_px {
                        start_matches += 1;
                        match_pos_b = Some(pos_b);
                        if start_matches > 1 {
                            break;
                        }
                    }
                }
                if start_matches != 1 {
                    continue;
                }
                let Some(matched_pos_b) = match_pos_b else {
                    continue;
                };
                let idx_b = open_indices[matched_pos_b];
                let mut end_matches = 0usize;
                for &idx_other in &open_indices {
                    let pts_o = &items[idx_other].pts;
                    if hypot2(
                        pts_o[pts_o.len() - 2] - end_ax,
                        pts_o[pts_o.len() - 1] - end_ay,
                    ) <= tol_px
                    {
                        end_matches += 1;
                        if end_matches > 1 {
                            break;
                        }
                    }
                }
                if end_matches != 1 {
                    continue;
                }
                let Some(t_end) = unit_endpoint_tangent(&items[idx_a].pts, true) else {
                    continue;
                };
                let Some(t_start) = unit_endpoint_tangent(&items[idx_b].pts, false) else {
                    continue;
                };
                if t_end[0] * t_start[0] + t_end[1] * t_start[1] <= 0.5 {
                    continue;
                }
                let item_b = items.remove(idx_b);
                let target_a = if idx_b < idx_a { idx_a - 1 } else { idx_a };
                if item_b.pts.len() > 2 {
                    items[target_a].pts.extend_from_slice(&item_b.pts[2..]);
                }
                items[target_a].raw_closed = items[target_a].raw_closed || item_b.raw_closed;
                if items[target_a].orient_mode == 0 {
                    items[target_a].orient_mode = item_b.orient_mode;
                }
                merged = true;
                break;
            }
        }
    }

    #[test]
    fn stitch_group_cyclic_subpaths_matches_bruteforce_on_chains_loops_pinches_and_saddles() {
        let mut items: Vec<StitchedSubpathItem> = Vec::new();

        // 1. 40 multi-piece open chains (5 pieces each = 200 segments) in interleaved order.
        for chain in 0..40usize {
            let y = (chain as f64) * 15.0;
            for piece in (0..5usize).rev() {
                let x0 = (piece as f64) * 10.0;
                let x1 = x0 + 5.0;
                let x2 = x0 + 10.0 + if piece < 4 { 0.002 } else { 0.0 };
                items.push(StitchedSubpathItem {
                    pts: vec![x0, y, x1, y, x2, y],
                    raw_closed: piece == 2,
                    orient_mode: if piece == 0 { -1 } else { 0 },
                });
            }
        }

        // 2. 20 closed polygonal loops split into 4 smooth arcs each (80 segments).
        for loop_idx in 0..20usize {
            let cx = 200.0 + (loop_idx as f64) * 40.0;
            let cy = 100.0;
            let r = 12.0;
            let n_total = 40usize;
            for arc in 0..4usize {
                let start = arc * 10;
                let end = start + 10;
                let mut pts = Vec::with_capacity((end - start + 1) * 2);
                for k in start..=end {
                    let th = 2.0 * std::f64::consts::PI * ((k % n_total) as f64) / (n_total as f64);
                    pts.push(cx + r * th.cos());
                    pts.push(cy + r * th.sin());
                }
                items.push(StitchedSubpathItem {
                    pts,
                    raw_closed: true,
                    orient_mode: 1,
                });
            }
        }

        // 3. Pinch point: 3 open segments sharing the same junction (degree > 2 -> must not merge).
        items.push(StitchedSubpathItem {
            pts: vec![-50.0, 0.0, -40.0, 0.0],
            raw_closed: false,
            orient_mode: 0,
        });
        items.push(StitchedSubpathItem {
            pts: vec![-40.001, 0.0, -30.0, 1.0],
            raw_closed: false,
            orient_mode: 0,
        });
        items.push(StitchedSubpathItem {
            pts: vec![-39.999, 0.0, -30.0, -1.0],
            raw_closed: false,
            orient_mode: 0,
        });

        // 4. Saddle crossing: sharp 90-degree turn (dot = 0.0 <= 0.5 -> must not merge).
        items.push(StitchedSubpathItem {
            pts: vec![-50.0, 50.0, -40.0, 50.0],
            raw_closed: false,
            orient_mode: 0,
        });
        items.push(StitchedSubpathItem {
            pts: vec![-40.0, 50.002, -40.0, 60.0],
            raw_closed: false,
            orient_mode: 0,
        });

        // 5. Already-closed loop that should remain untouched.
        items.push(StitchedSubpathItem {
            pts: vec![-100.0, -100.0, -90.0, -100.0, -90.0, -90.0, -100.0, -100.0],
            raw_closed: true,
            orient_mode: -1,
        });

        let mut oracle: Vec<StitchedSubpathItem> = items
            .iter()
            .map(|it| StitchedSubpathItem {
                pts: it.pts.clone(),
                raw_closed: it.raw_closed,
                orient_mode: it.orient_mode,
            })
            .collect();

        stitch_group_cyclic_subpaths(&mut items, 1e-2);
        stitch_group_cyclic_subpaths_bruteforce_oracle(&mut oracle, 1e-2);

        assert_eq!(items.len(), oracle.len());
        // 40 chains + 20 closed loops + 3 pinch + 2 saddle + 1 pre-closed = 66
        assert_eq!(items.len(), 66);
        for (got, exp) in items.iter().zip(oracle.iter()) {
            assert_eq!(got.raw_closed, exp.raw_closed);
            assert_eq!(got.orient_mode, exp.orient_mode);
            assert_eq!(got.pts, exp.pts);
        }
    }
}
