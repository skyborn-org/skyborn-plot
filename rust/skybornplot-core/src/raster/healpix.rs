//! Bit-exact Pure-Rust Gorski (2005) HEALPix (`ring` and `nested`) indexing and sampler.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use super::{GeoGridSampler, RasterConfig, RasterError};

const TWO_THIRDS: f64 = 2.0 / 3.0;
const SQRT_6: f64 = 2.449489742783178; // sqrt(6.0)

// Equatorial base pixel face indices and row offsets matching Gorski et al. (2005).
const JRLL: [i64; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
const JPLL: [i64; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

/// Pixel ordering scheme for HEALPix arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealpixOrdering {
    /// Iso-latitude ring ordering starting from the North Pole.
    Ring,
    /// Hierarchical quadtree nested ordering (requires `nside` to be a power of 2).
    Nested,
}

impl HealpixOrdering {
    /// Parse `"ring"` or `"nested"` / `"nest"` (case-insensitive).
    pub fn from_name(name: &str) -> Result<Self, RasterError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ring" => Ok(Self::Ring),
            "nested" | "nest" => Ok(Self::Nested),
            other => Err(RasterError::new(format!(
                "Unsupported HEALPix ordering {other:?}; expected 'ring' or 'nested'"
            ))),
        }
    }
}

fn validate_nside(nside: u64, ordering: HealpixOrdering) -> Result<u64, RasterError> {
    if nside == 0 {
        return Err(RasterError::new("nside must be >= 1"));
    }
    if ordering == HealpixOrdering::Nested && !nside.is_power_of_two() {
        return Err(RasterError::new(
            "nside must be a positive power of 2 for nested HEALPix ordering",
        ));
    }
    let npix = 12u64
        .checked_mul(nside)
        .and_then(|v| v.checked_mul(nside))
        .ok_or_else(|| RasterError::new("12 * nside^2 overflows u64"))?;
    if npix > i64::MAX as u64 {
        return Err(RasterError::new("12 * nside^2 exceeds i64 capacity"));
    }
    Ok(npix)
}

#[inline]
fn spread_bits_2d(v: u64) -> u64 {
    let mut x = v & 0xFFFF_FFFF;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

#[inline]
fn compact_bits_2d(v: u64) -> u64 {
    let mut x = v & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0xFFFF_FFFF
}

#[inline]
fn xyf2nest(nside: u64, ix: i64, iy: i64, face: i64) -> u64 {
    let face_u = face as u64;
    let ix_u = ix as u64;
    let iy_u = iy as u64;
    (face_u * nside * nside) + spread_bits_2d(ix_u) + (spread_bits_2d(iy_u) << 1)
}

#[inline]
fn nest2xyf(nside: u64, pix: u64) -> (i64, i64, i64) {
    let npface = nside * nside;
    let face = (pix / npface) as i64;
    let p_in = pix & (npface - 1);
    let ix = compact_bits_2d(p_in) as i64;
    let iy = compact_bits_2d(p_in >> 1) as i64;
    (ix, iy, face)
}

/// Convert geographic `(lon_deg, lat_deg)` into a HEALPix RING pixel index.
pub fn ang2pix_ring(nside: u64, lon_deg: f64, lat_deg: f64) -> Result<u64, RasterError> {
    let npix = validate_nside(nside, HealpixOrdering::Ring)?;
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return Err(RasterError::new("lon_deg and lat_deg must be finite"));
    }
    Ok(ang2pix_ring_unchecked(nside, npix, lon_deg, lat_deg))
}

#[inline]
pub(crate) fn ang2pix_ring_unchecked(nside: u64, npix: u64, lon_deg: f64, lat_deg: f64) -> u64 {
    let lat_rad = lat_deg.clamp(-90.0, 90.0).to_radians();
    let z = lat_rad.sin();
    let za = z.abs();
    let phi = lon_deg.to_radians().rem_euclid(TAU);
    let tt = (phi / FRAC_PI_2).rem_euclid(4.0);
    let nside_i = nside as i64;
    let nside_f = nside as f64;

    if za <= TWO_THIRDS {
        let temp1 = nside_f * (0.5 + tt);
        let temp2 = nside_f * (z * 0.75);
        let jp = (temp1 - temp2) as i64;
        let jm = (temp1 + temp2) as i64;
        let ir = nside_i + 1 + jp - jm;
        let kshift = 1 - (ir & 1);
        let nl4 = 4 * nside_i;
        let ip = ((jp + jm - nside_i + kshift + 1) >> 1).rem_euclid(nl4);
        let ncap = (2 * nside_i * (nside_i - 1)) as u64;
        ncap + ((ir - 1) as u64) * (nl4 as u64) + (ip as u64)
    } else {
        let tp = tt - tt.floor();
        let polar_colat = (FRAC_PI_2 - lat_rad.abs()).max(0.0);
        let tmp = nside_f * SQRT_6 * (0.5 * polar_colat).sin();
        let jp = (tp * tmp).floor() as i64;
        let jm = ((1.0 - tp) * tmp).floor() as i64;
        let ir = (jp + jm + 1).clamp(1, nside_i);
        let ip = ((tt * (ir as f64)).floor() as i64).rem_euclid(4 * ir);
        if z > 0.0 {
            ((2 * ir * (ir - 1) + ip) as u64).min(npix - 1)
        } else {
            (npix as i64 - 2 * ir * (ir + 1) + ip).clamp(0, (npix - 1) as i64) as u64
        }
    }
}

/// Convert geographic `(lon_deg, lat_deg)` into a HEALPix NESTED pixel index.
pub fn ang2pix_nest(nside: u64, lon_deg: f64, lat_deg: f64) -> Result<u64, RasterError> {
    let _ = validate_nside(nside, HealpixOrdering::Nested)?;
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return Err(RasterError::new("lon_deg and lat_deg must be finite"));
    }
    Ok(ang2pix_nest_unchecked(nside, lon_deg, lat_deg))
}

#[inline]
pub(crate) fn ang2pix_nest_unchecked(nside: u64, lon_deg: f64, lat_deg: f64) -> u64 {
    let lat_rad = lat_deg.clamp(-90.0, 90.0).to_radians();
    let z = lat_rad.sin();
    let za = z.abs();
    let phi = lon_deg.to_radians().rem_euclid(TAU);
    let mut tt = (phi / FRAC_PI_2).rem_euclid(4.0);
    if tt >= 4.0 {
        tt = 0.0;
    }
    let nside_i = nside as i64;
    let nside_f = nside as f64;

    let (face, ix, iy) = if za <= TWO_THIRDS {
        let temp1 = nside_f * (0.5 + tt);
        let temp2 = nside_f * (z * 0.75);
        let jp = (temp1 - temp2) as i64;
        let jm = (temp1 + temp2) as i64;
        let ifp = (jp / nside_i).min(4);
        let ifm = (jm / nside_i).min(4);
        let face = if ifp == ifm {
            ifp | 4
        } else if ifp < ifm {
            ifp
        } else {
            ifm + 8
        };
        let ix = jm & (nside_i - 1);
        let iy = nside_i - (jp & (nside_i - 1)) - 1;
        (face, ix, iy)
    } else {
        let ntt = (tt as i64).min(3);
        let tp = tt - (ntt as f64);
        let polar_colat = (FRAC_PI_2 - lat_rad.abs()).max(0.0);
        let tmp = nside_f * SQRT_6 * (0.5 * polar_colat).sin();
        let jp = (tp * tmp) as i64;
        let jm = ((1.0 - tp) * tmp) as i64;
        let jp_c = jp.min(nside_i - 1);
        let jm_c = jm.min(nside_i - 1);
        if z >= 0.0 {
            (ntt, nside_i - jm_c - 1, nside_i - jp_c - 1)
        } else {
            (ntt + 8, jp_c, jm_c)
        }
    };

    xyf2nest(nside, ix, iy, face)
}

#[inline]
fn polar_ring_index(p_from_pole: u64) -> i64 {
    let target = 2u64.saturating_mul(p_from_pole).saturating_add(1);
    let mut s = (target as f64).sqrt().floor() as u64;
    while (s + 1).saturating_mul(s + 1) <= target {
        s += 1;
    }
    while s.saturating_mul(s) > target {
        s -= 1;
    }
    ((s + 1) / 2) as i64
}

/// Convert a HEALPix RING pixel index into center `(lon_deg, lat_deg)` in `[0, 360) x [-90, 90]`.
pub fn pix2ang_ring(nside: u64, pix: u64) -> Result<(f64, f64), RasterError> {
    let npix = validate_nside(nside, HealpixOrdering::Ring)?;
    if pix >= npix {
        return Err(RasterError::new(format!(
            "pixel index {pix} out of range for npix={npix}"
        )));
    }
    let nside_i = nside as i64;
    let nside_f = nside as f64;
    let ncap = 2 * nside * (nside - 1);
    let fact2 = 4.0 / (npix as f64);
    let (z, phi) = if pix < ncap {
        let iring = polar_ring_index(pix);
        let iphi = (pix as i64 + 1) - 2 * iring * (iring - 1);
        let z = 1.0 - ((iring * iring) as f64) * fact2;
        let phi = ((iphi as f64) - 0.5) * FRAC_PI_2 / (iring as f64);
        (z, phi)
    } else if pix < npix - ncap {
        let ip = (pix - ncap) as i64;
        let nl4 = 4 * nside_i;
        let iring = ip / nl4 + nside_i;
        let iphi = (ip % nl4) + 1;
        let fodd = if ((iring + nside_i) & 1) != 0 {
            1.0
        } else {
            0.5
        };
        let z = ((2 * nside_i - iring) as f64) * (2.0 / (3.0 * nside_f));
        let phi = ((iphi as f64) - fodd) * PI / (2.0 * nside_f);
        (z, phi)
    } else {
        let iring = polar_ring_index(npix - 1 - pix);
        let iphi = 4 * iring + 1 - ((npix - pix) as i64 - 2 * iring * (iring - 1));
        let z = -1.0 + ((iring * iring) as f64) * fact2;
        let phi = ((iphi as f64) - 0.5) * FRAC_PI_2 / (iring as f64);
        (z, phi)
    };
    let lat_deg = z.clamp(-1.0, 1.0).asin().to_degrees();
    let lon_deg = phi.rem_euclid(TAU).to_degrees();
    Ok((lon_deg, lat_deg))
}

/// Convert a HEALPix NESTED pixel index into center `(lon_deg, lat_deg)` in `[0, 360) x [-90, 90]`.
pub fn pix2ang_nest(nside: u64, pix: u64) -> Result<(f64, f64), RasterError> {
    let npix = validate_nside(nside, HealpixOrdering::Nested)?;
    if pix >= npix {
        return Err(RasterError::new(format!(
            "pixel index {pix} out of range for npix={npix}"
        )));
    }
    let (ix, iy, face) = nest2xyf(nside, pix);
    let nside_i = nside as i64;
    let fact2 = 4.0 / (npix as f64);
    let fact1 = ((nside << 1) as f64) * fact2;

    let jr = JRLL[face as usize] * nside_i - ix - iy - 1;
    let (nr, z, kshift) = if jr < nside_i {
        let nr = jr;
        let z = 1.0 - ((nr * nr) as f64) * fact2;
        (nr, z, 0i64)
    } else if jr > 3 * nside_i {
        let nr = 4 * nside_i - jr;
        let z = ((nr * nr) as f64) * fact2 - 1.0;
        (nr, z, 0i64)
    } else {
        let nr = nside_i;
        let z = ((2 * nside_i - jr) as f64) * fact1;
        let kshift = (jr - nside_i) & 1;
        (nr, z, kshift)
    };

    let mut jp = (JPLL[face as usize] * nr + ix - iy + 1 + kshift) / 2;
    let nl4 = 4 * nr;
    if jp > nl4 {
        jp -= nl4;
    }
    if jp < 1 {
        jp += nl4;
    }
    let phi = ((jp as f64) - 0.5 * ((kshift + 1) as f64)) * (FRAC_PI_2 / (nr as f64));
    let lat_deg = z.clamp(-1.0, 1.0).asin().to_degrees();
    let lon_deg = phi.rem_euclid(TAU).to_degrees();
    Ok((lon_deg, lat_deg))
}

/// Spherical HEALPix cell sampler supporting both `ring` and `nested` layouts.
pub struct HealpixSampler<'a> {
    values: &'a [f64],
    nside: u64,
    npix: u64,
    ordering: HealpixOrdering,
}

impl<'a> HealpixSampler<'a> {
    /// Construct a validated HEALPix sampler for `values` (`len == 12 * nside * nside`).
    pub fn new(
        values: &'a [f64],
        nside: u64,
        ordering: HealpixOrdering,
    ) -> Result<Self, RasterError> {
        let npix = validate_nside(nside, ordering)?;
        if (values.len() as u64) != npix {
            return Err(RasterError::new(format!(
                "HEALPix values length {} does not match 12 * nside^2 = {npix}",
                values.len()
            )));
        }
        Ok(Self {
            values,
            nside,
            npix,
            ordering,
        })
    }
}

impl GeoGridSampler for HealpixSampler<'_> {
    #[inline]
    fn sample(&self, lon_deg: f64, lat_deg: f64, _cfg: &RasterConfig) -> (f64, i64) {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return (f64::NAN, -1);
        }
        let pix = match self.ordering {
            HealpixOrdering::Ring => {
                ang2pix_ring_unchecked(self.nside, self.npix, lon_deg, lat_deg)
            }
            HealpixOrdering::Nested => ang2pix_nest_unchecked(self.nside, lon_deg, lat_deg),
        };
        let idx = pix as usize;
        let val = self.values[idx];
        if val.is_finite() {
            (val, pix as i64)
        } else {
            (f64::NAN, -1)
        }
    }
}
