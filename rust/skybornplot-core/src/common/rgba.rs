//! Shared RGBA colormap lookup and alpha-compositing primitives.

use crate::common::parallel::for_each_chunks_mut;

/// Map one finite scalar value to RGBA bytes using a dense RGBA LUT `(M, 4)`.
///
/// Non-finite scalars map to fully transparent `[0, 0, 0, 0]`.
#[inline]
pub(crate) fn map_scalar_to_rgba_lut(
    val: f64,
    vmin: f64,
    inv_span: f64,
    lut: &[u8],
    alpha_scale: f64,
) -> [u8; 4] {
    if !val.is_finite() {
        return [0, 0, 0, 0];
    }
    let n_colors = lut.len() / 4;
    if n_colors == 0 {
        return [0, 0, 0, 0];
    }
    let t = if n_colors == 1 || inv_span == 0.0 {
        0.5
    } else {
        ((val - vmin) * inv_span).clamp(0.0, 1.0)
    };
    let idx = ((t * ((n_colors - 1) as f64)).round() as usize).min(n_colors - 1);
    let base = idx * 4;
    let alpha = ((lut[base + 3] as f64) * alpha_scale)
        .round()
        .clamp(0.0, 255.0) as u8;
    [lut[base], lut[base + 1], lut[base + 2], alpha]
}

/// Map a slice of scalar values into a tightly packed `[H * W * 4]` RGBA byte buffer.
pub(crate) fn values_to_rgba_slice(
    values: &[f64],
    vmin: f64,
    vmax: f64,
    lut: &[u8],
    alpha_scale: f64,
    parallel_min_pixels: usize,
) -> Result<Vec<u8>, String> {
    if !vmin.is_finite() || !vmax.is_finite() {
        return Err("vmin and vmax must be finite".to_string());
    }
    if vmax < vmin {
        return Err("vmax must be >= vmin".to_string());
    }
    if lut.len() < 4 || lut.len() % 4 != 0 {
        return Err("lut must be a contiguous RGBA array with length multiple of 4".to_string());
    }
    if !alpha_scale.is_finite() || !(0.0..=1.0).contains(&alpha_scale) {
        return Err("alpha_scale must be finite and in [0, 1]".to_string());
    }

    let span = vmax - vmin;
    let inv_span = if span > 0.0 { 1.0 / span } else { 0.0 };
    let mut out = vec![0u8; values.len() * 4];
    if values.len() >= parallel_min_pixels {
        const PIXEL_CHUNK: usize = 256;
        for_each_chunks_mut(&mut out, PIXEL_CHUNK * 4, &|chunk_idx, dst_chunk| {
            let start = chunk_idx * PIXEL_CHUNK;
            for (dst, &val) in dst_chunk.chunks_exact_mut(4).zip(&values[start..]) {
                dst.copy_from_slice(&map_scalar_to_rgba_lut(
                    val,
                    vmin,
                    inv_span,
                    lut,
                    alpha_scale,
                ));
            }
        });
    } else {
        for (dst, &val) in out.chunks_exact_mut(4).zip(values.iter()) {
            dst.copy_from_slice(&map_scalar_to_rgba_lut(
                val,
                vmin,
                inv_span,
                lut,
                alpha_scale,
            ));
        }
    }
    Ok(out)
}
