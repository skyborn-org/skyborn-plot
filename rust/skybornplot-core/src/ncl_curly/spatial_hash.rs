//! Viewport helpers and shared spatial-hash re-exports for `ncl_curly`.

use super::NclCurlyError;

pub(crate) use crate::common::prng::{hash_point_seed, splitmix64, splitmix64_f64};
pub(crate) use crate::common::spatial_hash::{
    clamp_f64_to_i64, SpatialBuckets, EMPTY, MAX_FLAT_GRID_SIDE,
};

pub(super) const SQRT_3_OVER_2: f64 = 0.866_025_403_784_438_6;

#[inline]
pub(super) fn validate_viewport_bounds(
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
) -> Result<(), NclCurlyError> {
    if !viewport_x0.is_finite() || !viewport_y0.is_finite() {
        return Err(NclCurlyError::new(
            "viewport_x0 and viewport_y0 must be finite",
        ));
    }
    if !viewport_width.is_finite() || viewport_width <= 0.0 {
        return Err(NclCurlyError::new(
            "viewport_width must be finite and positive",
        ));
    }
    if !viewport_height.is_finite() || viewport_height <= 0.0 {
        return Err(NclCurlyError::new(
            "viewport_height must be finite and positive",
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn normalize_viewport_dims(viewport_width: f64, viewport_height: f64) -> (f64, f64) {
    let width = if viewport_width > 1.0 {
        viewport_width
    } else {
        1.0
    };
    let height = if viewport_height > 1.0 {
        viewport_height
    } else {
        1.0
    };
    (width, height)
}

/// Return inverse viewport scale factors `(inv_x, inv_y)`.
///
/// When `isotropic` is `true`, both axes share `1.0 / max(width, height)` so
/// Euclidean distances remain circular in physical display pixels while keeping
/// all in-viewport points within `[0, 1] x [0, 1]`. When `false`, each axis is
/// scaled independently by `1.0 / width` and `1.0 / height` (legacy behavior).
#[inline]
pub(super) fn viewport_inv_scales(
    viewport_width: f64,
    viewport_height: f64,
    isotropic: bool,
) -> (f64, f64) {
    let (width, height) = normalize_viewport_dims(viewport_width, viewport_height);
    if isotropic {
        let inv_span = 1.0 / width.max(height);
        (inv_span, inv_span)
    } else {
        (1.0 / width, 1.0 / height)
    }
}
