//! Display-space contour arrowhead segment builders.
//!
//! Provides exact 1:1 parity with `skybornplot.contour_core._contour_core.build_arrow_segments`
//! and a batched pure-Rust `build_swept_arrow_segments` delegating to `contour_arrows`.

use std::cmp::Ordering;

use rayon::prelude::*;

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

/// Cropped `float32` RGBA shadow buffer and Matplotlib Agg filter offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowBlurResult {
    /// Cropped `float32` RGBA pixels in row-major `(height, width, 4)` order.
    pub rgba: Vec<f32>,
    /// Cropped output height.
    pub height: usize,
    /// Cropped output width.
    pub width: usize,
    /// Horizontal Matplotlib Agg filter offset (`x0`).
    pub offset_x: isize,
    /// Vertical Matplotlib Agg filter offset (`full_height - y1`).
    pub offset_y: isize,
}

/// Outcome of [`blur_shadow_rgba_f64`] / [`blur_shadow_rgba_f32`].
#[derive(Debug, Clone, PartialEq)]
pub enum ShadowBlurOutcome {
    /// Empty image, non-positive/non-finite sigma, or no non-zero alpha pixels.
    Empty,
    /// Input alpha digest matched `cached_digest`; caller can reuse cached output.
    CacheHit { digest: u64 },
    /// Freshly blurred cropped RGBA shadow image and its alpha digest.
    Blurred {
        result: ShadowBlurResult,
        digest: u64,
    },
}

const SHADOW_PAR_MIN_PIXELS: usize = 32_768;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix_u64(mut hash: u64, value: u64) -> u64 {
    hash ^= value;
    hash.wrapping_mul(FNV_PRIME)
}

trait RgbaChannel: Copy + Sync {
    fn to_f32(self) -> f32;
    fn is_positive(self) -> bool;
}

impl RgbaChannel for f64 {
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }

    #[inline]
    fn is_positive(self) -> bool {
        self > 0.0
    }
}

impl RgbaChannel for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline]
    fn is_positive(self) -> bool {
        self > 0.0
    }
}

struct AlphaBoundsScan {
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    first_rgb: [f32; 3],
    digest: u64,
}

fn scan_alpha_bounds_and_digest<T: RgbaChannel>(
    rgba: &[T],
    height: usize,
    width: usize,
    include_first_rgb_in_digest: bool,
) -> Option<AlphaBoundsScan> {
    let mut found = false;
    let mut r_min = usize::MAX;
    let mut r_max = 0usize;
    let mut c_min = usize::MAX;
    let mut c_max = 0usize;
    let mut first_rgb = [0.0_f32; 3];
    let mut hash = fnv_mix_u64(FNV_OFFSET_BASIS, height as u64);
    hash = fnv_mix_u64(hash, width as u64);

    let row_stride = width.checked_mul(4)?;
    for (r, row) in rgba.chunks_exact(row_stride).take(height).enumerate() {
        for (c, px) in row.chunks_exact(4).enumerate() {
            let alpha = px[3];
            if alpha.is_positive() {
                if !found {
                    found = true;
                    r_min = r;
                    first_rgb = [px[0].to_f32(), px[1].to_f32(), px[2].to_f32()];
                }
                r_max = r;
                if c < c_min {
                    c_min = c;
                }
                if c > c_max {
                    c_max = c;
                }
                let a32 = alpha.to_f32();
                let a_bits = if a32 == 0.0 { 0u32 } else { a32.to_bits() };
                hash = fnv_mix_u64(hash, ((r as u64) << 32) | (c as u64));
                hash = fnv_mix_u64(hash, u64::from(a_bits));
            }
        }
    }

    if !found {
        return None;
    }

    let r0 = r_min;
    let r1 = r_max + 1;
    let c0 = c_min;
    let c1 = c_max + 1;
    hash = fnv_mix_u64(hash, r0 as u64);
    hash = fnv_mix_u64(hash, r1 as u64);
    hash = fnv_mix_u64(hash, c0 as u64);
    hash = fnv_mix_u64(hash, c1 as u64);
    if include_first_rgb_in_digest {
        for &ch in &first_rgb {
            let bits = if ch == 0.0 { 0u32 } else { ch.to_bits() };
            hash = fnv_mix_u64(hash, u64::from(bits));
        }
    }

    Some(AlphaBoundsScan {
        r0,
        r1,
        c0,
        c1,
        first_rgb,
        digest: hash,
    })
}

fn build_gaussian_kernel_1d(sigma_pixels: f64, radius: usize) -> Vec<f32> {
    let klen = radius * 2 + 1;
    let mut kernel_f64 = Vec::with_capacity(klen);
    let inv_sigma = 1.0 / sigma_pixels;
    let mut sum = 0.0_f64;
    let r_isize = radius as isize;
    for k in -r_isize..=r_isize {
        let x = (k as f64) * inv_sigma;
        let w = (-0.5 * x * x).exp();
        kernel_f64.push(w);
        sum += w;
    }
    let inv_sum = 1.0 / sum;
    kernel_f64
        .into_iter()
        .map(|w| (w * inv_sum) as f32)
        .collect()
}

fn blur_horizontal_row<T: RgbaChannel>(
    src_row: &[T],
    x0: usize,
    crop_w: usize,
    radius: usize,
    kernel: &[f32],
    padded_row: &mut [f32],
    out_row: &mut [f32],
) {
    let klen = kernel.len();
    for v in &mut padded_row[..radius] {
        *v = 0.0;
    }
    for (dst, px) in padded_row[radius..radius + crop_w]
        .iter_mut()
        .zip(src_row[x0 * 4..].chunks_exact(4).take(crop_w))
    {
        *dst = px[3].to_f32();
    }
    for v in &mut padded_row[radius + crop_w..crop_w + 2 * radius] {
        *v = 0.0;
    }
    for (c, out_val) in out_row.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for (&v, &w) in padded_row[c..c + klen].iter().zip(kernel.iter()) {
            acc += v * w;
        }
        *out_val = acc;
    }
}

fn blur_vertical_and_pack_row(
    r: usize,
    tmp: &[f32],
    crop_w: usize,
    active_r0: usize,
    active_r1: usize,
    radius: usize,
    kernel: &[f32],
    rgb: [f32; 3],
    row_acc: &mut [f32],
    out_row: &mut [f32],
) {
    row_acc.fill(0.0);
    let r_isize = r as isize;
    let radius_isize = radius as isize;
    let active_r0_isize = active_r0 as isize;
    let active_r1_isize = active_r1 as isize;

    for (k, &w) in kernel.iter().enumerate() {
        let src_r = r_isize + (k as isize) - radius_isize;
        if src_r >= active_r0_isize && src_r < active_r1_isize {
            let src_idx = (src_r as usize) * crop_w;
            let src_slice = &tmp[src_idx..src_idx + crop_w];
            for (acc, &v) in row_acc.iter_mut().zip(src_slice.iter()) {
                *acc += w * v;
            }
        }
    }

    for (pixel, &a) in out_row.chunks_exact_mut(4).zip(row_acc.iter()) {
        pixel[0] = rgb[0];
        pixel[1] = rgb[1];
        pixel[2] = rgb[2];
        pixel[3] = a.clamp(0.0, 1.0);
    }
}

fn blur_shadow_rgba_impl<T: RgbaChannel>(
    rgba: &[T],
    height: usize,
    width: usize,
    sigma_pixels: f64,
    color_rgb: Option<[f32; 3]>,
    truncate: f64,
    cached_digest: Option<u64>,
) -> ShadowBlurOutcome {
    if height == 0
        || width == 0
        || !sigma_pixels.is_finite()
        || sigma_pixels <= 0.0
        || !truncate.is_finite()
        || truncate <= 0.0
    {
        return ShadowBlurOutcome::Empty;
    }

    let Some(expected_len) = height.checked_mul(width).and_then(|n| n.checked_mul(4)) else {
        return ShadowBlurOutcome::Empty;
    };
    if rgba.len() < expected_len {
        return ShadowBlurOutcome::Empty;
    }

    let Some(scan) = scan_alpha_bounds_and_digest(rgba, height, width, color_rgb.is_none()) else {
        return ShadowBlurOutcome::Empty;
    };

    if cached_digest == Some(scan.digest) {
        return ShadowBlurOutcome::CacheHit {
            digest: scan.digest,
        };
    }

    let pad = (truncate * sigma_pixels).ceil().max(0.0) as usize;
    let y0 = scan.r0.saturating_sub(pad);
    let y1 = scan.r1.saturating_add(pad).min(height);
    let x0 = scan.c0.saturating_sub(pad);
    let x1 = scan.c1.saturating_add(pad).min(width);
    let crop_h = y1.saturating_sub(y0);
    let crop_w = x1.saturating_sub(x0);
    let rgb = color_rgb.unwrap_or(scan.first_rgb);
    let offset_x = x0 as isize;
    let offset_y = (height - y1) as isize;

    let radius = (truncate * sigma_pixels + 0.5).floor().max(0.0) as usize;
    let row_stride = width * 4;

    let mut out = vec![0.0_f32; crop_h * crop_w * 4];
    if radius == 0 {
        for (r, out_row) in out.chunks_exact_mut(crop_w * 4).enumerate() {
            let src_row = &rgba[(y0 + r) * row_stride..(y0 + r + 1) * row_stride];
            for (dst_px, src_px) in out_row
                .chunks_exact_mut(4)
                .zip(src_row[x0 * 4..].chunks_exact(4).take(crop_w))
            {
                dst_px[0] = rgb[0];
                dst_px[1] = rgb[1];
                dst_px[2] = rgb[2];
                dst_px[3] = src_px[3].to_f32().clamp(0.0, 1.0);
            }
        }
        return ShadowBlurOutcome::Blurred {
            result: ShadowBlurResult {
                rgba: out,
                height: crop_h,
                width: crop_w,
                offset_x,
                offset_y,
            },
            digest: scan.digest,
        };
    }

    let kernel = build_gaussian_kernel_1d(sigma_pixels, radius);
    let mut tmp = vec![0.0_f32; crop_h * crop_w];
    let active_r0 = scan.r0 - y0;
    let active_r1 = scan.r1 - y0;
    let use_parallel = crop_h.saturating_mul(crop_w) >= SHADOW_PAR_MIN_PIXELS;

    let padded_len = crop_w + 2 * radius;
    if use_parallel {
        tmp[active_r0 * crop_w..active_r1 * crop_w]
            .par_chunks_exact_mut(crop_w)
            .enumerate()
            .for_each_init(
                || vec![0.0_f32; padded_len],
                |padded_row, (rel_r, out_row)| {
                    let src_r = scan.r0 + rel_r;
                    let src_row = &rgba[src_r * row_stride..(src_r + 1) * row_stride];
                    blur_horizontal_row(src_row, x0, crop_w, radius, &kernel, padded_row, out_row);
                },
            );

        out.par_chunks_exact_mut(crop_w * 4)
            .enumerate()
            .for_each_init(
                || vec![0.0_f32; crop_w],
                |row_acc, (r, out_row)| {
                    blur_vertical_and_pack_row(
                        r, &tmp, crop_w, active_r0, active_r1, radius, &kernel, rgb, row_acc,
                        out_row,
                    );
                },
            );
    } else {
        let mut padded_row = vec![0.0_f32; padded_len];
        for (rel_r, out_row) in tmp[active_r0 * crop_w..active_r1 * crop_w]
            .chunks_exact_mut(crop_w)
            .enumerate()
        {
            let src_r = scan.r0 + rel_r;
            let src_row = &rgba[src_r * row_stride..(src_r + 1) * row_stride];
            blur_horizontal_row(
                src_row,
                x0,
                crop_w,
                radius,
                &kernel,
                &mut padded_row,
                out_row,
            );
        }

        let mut row_acc = vec![0.0_f32; crop_w];
        for (r, out_row) in out.chunks_exact_mut(crop_w * 4).enumerate() {
            blur_vertical_and_pack_row(
                r,
                &tmp,
                crop_w,
                active_r0,
                active_r1,
                radius,
                &kernel,
                rgb,
                &mut row_acc,
                out_row,
            );
        }
    }

    ShadowBlurOutcome::Blurred {
        result: ShadowBlurResult {
            rgba: out,
            height: crop_h,
            width: crop_w,
            offset_x,
            offset_y,
        },
        digest: scan.digest,
    }
}

/// Scan non-zero alpha bounds, run separable 2D Gaussian blur (`cval=0.0`), and pack
/// cropped `float32` RGBA shadow output from a row-major `f64` `(height, width, 4)` buffer.
pub fn blur_shadow_rgba_f64(
    rgba: &[f64],
    height: usize,
    width: usize,
    sigma_pixels: f64,
    color_rgb: Option<[f32; 3]>,
    truncate: f64,
    cached_digest: Option<u64>,
) -> ShadowBlurOutcome {
    blur_shadow_rgba_impl(
        rgba,
        height,
        width,
        sigma_pixels,
        color_rgb,
        truncate,
        cached_digest,
    )
}

/// Scan non-zero alpha bounds, run separable 2D Gaussian blur (`cval=0.0`), and pack
/// cropped `float32` RGBA shadow output from a row-major `f32` `(height, width, 4)` buffer.
pub fn blur_shadow_rgba_f32(
    rgba: &[f32],
    height: usize,
    width: usize,
    sigma_pixels: f64,
    color_rgb: Option<[f32; 3]>,
    truncate: f64,
    cached_digest: Option<u64>,
) -> ShadowBlurOutcome {
    blur_shadow_rgba_impl(
        rgba,
        height,
        width,
        sigma_pixels,
        color_rgb,
        truncate,
        cached_digest,
    )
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

    #[test]
    fn blur_shadow_rgba_empty_and_invalid_inputs() {
        let zeros = vec![0.0_f64; 16 * 16 * 4];
        assert_eq!(
            blur_shadow_rgba_f64(&zeros, 16, 16, 1.5, Some([0.0, 0.0, 0.0]), 4.0, None),
            ShadowBlurOutcome::Empty
        );
        assert_eq!(
            blur_shadow_rgba_f64(&[], 0, 0, 1.5, None, 4.0, None),
            ShadowBlurOutcome::Empty
        );
        assert_eq!(
            blur_shadow_rgba_f64(&zeros, 16, 16, 0.0, None, 4.0, None),
            ShadowBlurOutcome::Empty
        );
        assert_eq!(
            blur_shadow_rgba_f64(&zeros, 16, 16, f64::NAN, None, 4.0, None),
            ShadowBlurOutcome::Empty
        );
    }

    #[test]
    fn blur_shadow_rgba_bounds_cache_and_f32_parity() {
        let (h, w) = (40usize, 50usize);
        let mut img64 = vec![0.0_f64; h * w * 4];
        for r in 15..25 {
            for c in 18..30 {
                let base = (r * w + c) * 4;
                img64[base] = 0.25;
                img64[base + 1] = 0.5;
                img64[base + 2] = 0.75;
                img64[base + 3] = 0.6;
            }
        }
        let img32: Vec<f32> = img64.iter().map(|&v| v as f32).collect();

        let out64 = blur_shadow_rgba_f64(&img64, h, w, 1.5, Some([0.1, 0.2, 0.3]), 4.0, None);
        let (res64, digest64) = match out64 {
            ShadowBlurOutcome::Blurred { result, digest } => (result, digest),
            other => panic!("expected Blurred outcome, got {other:?}"),
        };

        // pad = ceil(4 * 1.5) = 6 -> y0=9, y1=31, x0=12, x1=36
        assert_eq!(res64.height, 22);
        assert_eq!(res64.width, 24);
        assert_eq!(res64.offset_x, 12);
        assert_eq!(res64.offset_y, (h - 31) as isize);
        assert!(res64
            .rgba
            .chunks_exact(4)
            .all(|px| (px[0] - 0.1).abs() < 1e-6
                && (px[1] - 0.2).abs() < 1e-6
                && (px[2] - 0.3).abs() < 1e-6
                && px[3] >= 0.0
                && px[3] <= 1.0));

        // Cache hit when digest matches.
        assert_eq!(
            blur_shadow_rgba_f64(
                &img64,
                h,
                w,
                1.5,
                Some([0.1, 0.2, 0.3]),
                4.0,
                Some(digest64),
            ),
            ShadowBlurOutcome::CacheHit { digest: digest64 }
        );

        // Exact parity between f64 and f32 entry points.
        let out32 = blur_shadow_rgba_f32(&img32, h, w, 1.5, Some([0.1, 0.2, 0.3]), 4.0, None);
        let (res32, digest32) = match out32 {
            ShadowBlurOutcome::Blurred { result, digest } => (result, digest),
            other => panic!("expected Blurred outcome, got {other:?}"),
        };
        assert_eq!(digest32, digest64);
        assert_eq!(res32, res64);

        // Mutating one alpha pixel invalidates digest.
        img64[(20 * w + 22) * 4 + 3] = 0.8;
        match blur_shadow_rgba_f64(
            &img64,
            h,
            w,
            1.5,
            Some([0.1, 0.2, 0.3]),
            4.0,
            Some(digest64),
        ) {
            ShadowBlurOutcome::Blurred { digest, .. } => assert_ne!(digest, digest64),
            other => panic!("expected cache miss after alpha mutation, got {other:?}"),
        }
    }

    #[test]
    fn blur_shadow_rgba_tiny_sigma_and_sampled_rgb() {
        let (h, w) = (10usize, 12usize);
        let mut img = vec![0.0_f64; h * w * 4];
        let base = (4 * w + 5) * 4;
        img[base] = 0.8;
        img[base + 1] = 0.4;
        img[base + 2] = 0.2;
        img[base + 3] = 0.5;

        // sigma = 0.05 -> radius = floor(4*0.05 + 0.5) = 0, pad = ceil(0.2) = 1
        let outcome = blur_shadow_rgba_f64(&img, h, w, 0.05, None, 4.0, None);
        let (res, _) = match outcome {
            ShadowBlurOutcome::Blurred { result, digest } => (result, digest),
            other => panic!("expected Blurred outcome, got {other:?}"),
        };
        assert_eq!(res.height, 3);
        assert_eq!(res.width, 3);
        // Center pixel retains exact alpha and sampled RGB
        let center = (res.width + 1) * 4;
        assert!((res.rgba[center] - 0.8).abs() < 1e-6);
        assert!((res.rgba[center + 1] - 0.4).abs() < 1e-6);
        assert!((res.rgba[center + 2] - 0.2).abs() < 1e-6);
        assert!((res.rgba[center + 3] - 0.5).abs() < 1e-6);
    }
}
