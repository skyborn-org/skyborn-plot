//! Rectilinear (regular/non-uniform) and ECMWF reduced/octahedral Gaussian grid samplers.

use super::{GeoGridSampler, RasterConfig, RasterError, SamplingMode};

#[inline]
fn validate_strictly_monotonic(coords: &[f64], name: &str) -> Result<bool, RasterError> {
    if coords.is_empty() {
        return Err(RasterError::new(format!("{name} must not be empty")));
    }
    for (idx, &v) in coords.iter().enumerate() {
        if !v.is_finite() {
            return Err(RasterError::new(format!(
                "{name} contains non-finite coordinate at index {idx}"
            )));
        }
    }
    if coords.len() == 1 {
        return Ok(true);
    }
    let ascending = coords[1] > coords[0];
    for i in 1..coords.len() {
        if ascending {
            if coords[i] <= coords[i - 1] {
                return Err(RasterError::new(format!(
                    "{name} must be strictly monotonic"
                )));
            }
        } else if coords[i] >= coords[i - 1] {
            return Err(RasterError::new(format!(
                "{name} must be strictly monotonic"
            )));
        }
    }
    Ok(ascending)
}

#[inline]
fn detect_uniform_step(coords: &[f64], ascending: bool, tol: f64) -> Option<(f64, f64)> {
    let n = coords.len();
    if n < 2 {
        return None;
    }
    let first = if ascending { coords[0] } else { coords[n - 1] };
    let last = if ascending { coords[n - 1] } else { coords[0] };
    let span = last - first;
    if !span.is_finite() || span <= 0.0 {
        return None;
    }
    let step = span / ((n - 1) as f64);
    let max_err = tol * step.max(1.0);
    for i in 0..n {
        let idx = if ascending { i } else { n - 1 - i };
        let expected = first + (i as f64) * step;
        if (coords[idx] - expected).abs() > max_err {
            return None;
        }
    }
    Some((first, step))
}

#[inline]
fn wrap_longitude_to_domain(lon_deg: f64, lon_min: f64, period: f64) -> f64 {
    lon_min + (lon_deg - lon_min).rem_euclid(period)
}

#[inline]
fn locate_nearest_axis(
    coord: f64,
    coords: &[f64],
    ascending: bool,
    uniform: Option<(f64, f64)>,
) -> usize {
    let n = coords.len();
    if n == 1 {
        return 0;
    }
    if let Some((start, step)) = uniform {
        let pos = ((coord - start) / step).round().clamp(0.0, (n - 1) as f64) as usize;
        return if ascending { pos } else { n - 1 - pos };
    }
    if ascending {
        let upper = coords.partition_point(|&c| c < coord);
        if upper == 0 {
            0
        } else if upper >= n {
            n - 1
        } else if (coord - coords[upper - 1]) <= (coords[upper] - coord) {
            upper - 1
        } else {
            upper
        }
    } else {
        let upper = coords.partition_point(|&c| c > coord);
        if upper == 0 {
            0
        } else if upper >= n {
            n - 1
        } else if (coords[upper - 1] - coord) <= (coord - coords[upper]) {
            upper - 1
        } else {
            upper
        }
    }
}

#[inline]
fn locate_bracket_axis(
    coord: f64,
    coords: &[f64],
    ascending: bool,
    uniform: Option<(f64, f64)>,
) -> (usize, usize, f64) {
    let n = coords.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    if let Some((start, step)) = uniform {
        let f_pos = (coord - start) / step;
        if f_pos <= 0.0 {
            return if ascending {
                (0, 0, 0.0)
            } else {
                (n - 1, n - 1, 0.0)
            };
        }
        if f_pos >= (n - 1) as f64 {
            return if ascending {
                (n - 1, n - 1, 0.0)
            } else {
                (0, 0, 0.0)
            };
        }
        let k0 = f_pos.floor() as usize;
        let k1 = (k0 + 1).min(n - 1);
        let t = (f_pos - (k0 as f64)).clamp(0.0, 1.0);
        return if ascending {
            (k0, k1, t)
        } else {
            (n - 1 - k0, n - 1 - k1, t)
        };
    }

    if ascending {
        if coord <= coords[0] {
            return (0, 0, 0.0);
        }
        if coord >= coords[n - 1] {
            return (n - 1, n - 1, 0.0);
        }
        let hi = coords.partition_point(|&c| c <= coord).clamp(1, n - 1);
        let lo = hi - 1;
        let span = coords[hi] - coords[lo];
        let t = if span > 0.0 {
            ((coord - coords[lo]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (lo, hi, t)
    } else {
        if coord >= coords[0] {
            return (0, 0, 0.0);
        }
        if coord <= coords[n - 1] {
            return (n - 1, n - 1, 0.0);
        }
        let hi = coords.partition_point(|&c| c >= coord).clamp(1, n - 1);
        let lo = hi - 1;
        let span = coords[lo] - coords[hi];
        let t = if span > 0.0 {
            ((coords[lo] - coord) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (lo, hi, t)
    }
}

/// Rectilinear 2D `(nlat, nlon)` grid sampler supporting non-uniform axes and cyclic longitude wrap.
pub struct RectilinearSampler<'a> {
    lon: &'a [f64],
    lat: &'a [f64],
    values: &'a [f64],
    nlon: usize,
    nlat: usize,
    lon_asc: bool,
    lat_asc: bool,
    lon_uniform: Option<(f64, f64)>,
    lat_uniform: Option<(f64, f64)>,
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
    can_wrap_seam: bool,
}

impl<'a> RectilinearSampler<'a> {
    /// Build a validated rectilinear grid sampler for row-major `(lat.len(), lon.len())` values.
    pub fn new(
        lon: &'a [f64],
        lat: &'a [f64],
        values: &'a [f64],
        cfg: &RasterConfig,
    ) -> Result<Self, RasterError> {
        cfg.validate()?;
        let lon_asc = validate_strictly_monotonic(lon, "lon")?;
        let lat_asc = validate_strictly_monotonic(lat, "lat")?;
        let nlon = lon.len();
        let nlat = lat.len();
        let expected = nlon
            .checked_mul(nlat)
            .ok_or_else(|| RasterError::new("grid dimensions overflow usize"))?;
        if values.len() != expected {
            return Err(RasterError::new(format!(
                "values length {} does not match nlat * nlon ({nlat} * {nlon} = {expected})",
                values.len()
            )));
        }

        let (lon_min, lon_max) = if lon_asc {
            (lon[0], lon[nlon - 1])
        } else {
            (lon[nlon - 1], lon[0])
        };
        let (lat_min, lat_max) = if lat_asc {
            (lat[0], lat[nlat - 1])
        } else {
            (lat[nlat - 1], lat[0])
        };
        let lon_uniform = detect_uniform_step(lon, lon_asc, cfg.uniform_grid_tol);
        let lat_uniform = detect_uniform_step(lat, lat_asc, cfg.uniform_grid_tol);
        let span_lon = lon_max - lon_min;
        let last_step = if nlon >= 2 {
            if lon_asc {
                lon[nlon - 1] - lon[nlon - 2]
            } else {
                lon[0] - lon[1]
            }
        } else {
            0.0
        };
        // Full-circle periodic wrap applies only when the axis spans a complete period
        // (either closed `[0, 360]` or open `[0, 360 - dlon]`).
        let can_wrap_seam = cfg.cyclic_x
            && nlon >= 2
            && (span_lon + 1.5 * last_step) >= cfg.period_x * (1.0 - cfg.uniform_grid_tol);

        Ok(Self {
            lon,
            lat,
            values,
            nlon,
            nlat,
            lon_asc,
            lat_asc,
            lon_uniform,
            lat_uniform,
            lon_min,
            lon_max,
            lat_min,
            lat_max,
            can_wrap_seam,
        })
    }

    #[inline]
    fn resolve_unwrapped_lon(
        &self,
        lon_deg: f64,
        cfg: &RasterConfig,
        pad_half: f64,
    ) -> Option<f64> {
        if lon_deg >= self.lon_min - pad_half && lon_deg <= self.lon_max + pad_half {
            return Some(lon_deg.clamp(self.lon_min, self.lon_max));
        }
        if !cfg.cyclic_x {
            return None;
        }
        let wrapped = wrap_longitude_to_domain(lon_deg, self.lon_min, cfg.period_x);
        if wrapped >= self.lon_min - pad_half && wrapped <= self.lon_max + pad_half {
            Some(wrapped.clamp(self.lon_min, self.lon_max))
        } else {
            None
        }
    }

    #[inline]
    fn locate_nearest_lon(&self, lon_deg: f64, cfg: &RasterConfig) -> Option<usize> {
        if self.can_wrap_seam {
            let mut wrapped = wrap_longitude_to_domain(lon_deg, self.lon_min, cfg.period_x);
            if wrapped > self.lon_max {
                let d_hi = wrapped - self.lon_max;
                let d_lo = (self.lon_min + cfg.period_x) - wrapped;
                if d_lo <= d_hi {
                    wrapped = self.lon_min;
                } else {
                    wrapped = self.lon_max;
                }
            }
            Some(locate_nearest_axis(
                wrapped,
                self.lon,
                self.lon_asc,
                self.lon_uniform,
            ))
        } else {
            let dlon_half = if self.nlon >= 2 {
                0.5 * (self.lon_max - self.lon_min) / ((self.nlon - 1) as f64)
            } else {
                0.0
            };
            self.resolve_unwrapped_lon(lon_deg, cfg, dlon_half)
                .map(|target| locate_nearest_axis(target, self.lon, self.lon_asc, self.lon_uniform))
        }
    }

    #[inline]
    fn locate_bilinear_lon(&self, lon_deg: f64, cfg: &RasterConfig) -> Option<(usize, usize, f64)> {
        if self.nlon == 1 {
            return self.locate_nearest_lon(lon_deg, cfg).map(|i| (i, i, 0.0));
        }
        if self.can_wrap_seam {
            let wrapped = wrap_longitude_to_domain(lon_deg, self.lon_min, cfg.period_x);
            if wrapped > self.lon_max {
                let seam_span = (self.lon_min + cfg.period_x) - self.lon_max;
                let t = if seam_span > 0.0 {
                    ((wrapped - self.lon_max) / seam_span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (i_hi, i_lo) = if self.lon_asc {
                    (self.nlon - 1, 0)
                } else {
                    (0, self.nlon - 1)
                };
                Some((i_hi, i_lo, t))
            } else {
                Some(locate_bracket_axis(
                    wrapped,
                    self.lon,
                    self.lon_asc,
                    self.lon_uniform,
                ))
            }
        } else {
            self.resolve_unwrapped_lon(lon_deg, cfg, 0.0)
                .map(|target| locate_bracket_axis(target, self.lon, self.lon_asc, self.lon_uniform))
        }
    }
}

impl GeoGridSampler for RectilinearSampler<'_> {
    #[inline]
    fn sample(&self, lon_deg: f64, lat_deg: f64, cfg: &RasterConfig) -> (f64, i64) {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return (f64::NAN, -1);
        }
        let dlat_half = if self.nlat >= 2 {
            0.5 * (self.lat_max - self.lat_min) / ((self.nlat - 1) as f64)
        } else {
            0.0
        };
        if lat_deg < self.lat_min - dlat_half || lat_deg > self.lat_max + dlat_half {
            return (f64::NAN, -1);
        }

        match cfg.sampling {
            SamplingMode::Nearest => {
                let Some(ix) = self.locate_nearest_lon(lon_deg, cfg) else {
                    return (f64::NAN, -1);
                };
                let iy = locate_nearest_axis(lat_deg, self.lat, self.lat_asc, self.lat_uniform);
                let flat = iy * self.nlon + ix;
                let val = self.values[flat];
                if val.is_finite() {
                    (val, flat as i64)
                } else {
                    (f64::NAN, -1)
                }
            }
            SamplingMode::Bilinear => {
                let Some((ix0, ix1, tx)) = self.locate_bilinear_lon(lon_deg, cfg) else {
                    return (f64::NAN, -1);
                };
                let (iy0, iy1, ty) =
                    locate_bracket_axis(lat_deg, self.lat, self.lat_asc, self.lat_uniform);
                let v00 = self.values[iy0 * self.nlon + ix0];
                let v10 = self.values[iy0 * self.nlon + ix1];
                let v01 = self.values[iy1 * self.nlon + ix0];
                let v11 = self.values[iy1 * self.nlon + ix1];
                if !(v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite()) {
                    return (f64::NAN, -1);
                }
                let val =
                    (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
                let iy_n = if ty <= 0.5 { iy0 } else { iy1 };
                let ix_n = if tx <= 0.5 { ix0 } else { ix1 };
                (val, (iy_n * self.nlon + ix_n) as i64)
            }
        }
    }
}

/// ECMWF reduced / octahedral Gaussian grid sampler (`O96`, `N320`, asymmetric `pl` rings).
pub struct ReducedGaussianSampler<'a> {
    values: &'a [f64],
    latitudes: &'a [f64],
    pl: &'a [usize],
    ring_offsets: Vec<usize>,
    lat_asc: bool,
    lon_first_deg: f64,
    lon_span_deg: f64,
}

impl<'a> ReducedGaussianSampler<'a> {
    /// Build a validated reduced Gaussian sampler from packed ring values, `pl`, and ring latitudes.
    pub fn new(
        values: &'a [f64],
        pl: &'a [usize],
        latitudes: &'a [f64],
        lon_first_deg: f64,
        lon_span_deg: f64,
    ) -> Result<Self, RasterError> {
        let lat_asc = validate_strictly_monotonic(latitudes, "latitudes")?;
        if pl.len() != latitudes.len() {
            return Err(RasterError::new(
                "pl and latitudes must have matching ring count",
            ));
        }
        if !lon_first_deg.is_finite() || !lon_span_deg.is_finite() || lon_span_deg <= 0.0 {
            return Err(RasterError::new(
                "lon_first_deg must be finite and lon_span_deg must be positive",
            ));
        }

        let mut ring_offsets = Vec::with_capacity(pl.len());
        let mut total = 0usize;
        for (r, &count) in pl.iter().enumerate() {
            if count == 0 {
                return Err(RasterError::new(format!("pl[{r}] must be >= 1")));
            }
            ring_offsets.push(total);
            total = total
                .checked_add(count)
                .ok_or_else(|| RasterError::new("sum(pl) overflows usize"))?;
        }
        if values.len() != total {
            return Err(RasterError::new(format!(
                "values length {} does not match sum(pl) = {total}",
                values.len()
            )));
        }

        Ok(Self {
            values,
            latitudes,
            pl,
            ring_offsets,
            lat_asc,
            lon_first_deg,
            lon_span_deg,
        })
    }

    #[inline]
    fn sample_ring_nearest(&self, ring: usize, lon_deg: f64) -> (f64, i64) {
        let count = self.pl[ring];
        let u = (lon_deg - self.lon_first_deg).rem_euclid(self.lon_span_deg) / self.lon_span_deg;
        let col = ((u * (count as f64)).round() as usize) % count;
        let flat = self.ring_offsets[ring] + col;
        let val = self.values[flat];
        if val.is_finite() {
            (val, flat as i64)
        } else {
            (f64::NAN, -1)
        }
    }

    #[inline]
    fn sample_ring_linear(&self, ring: usize, lon_deg: f64) -> Option<(f64, usize)> {
        let count = self.pl[ring];
        let off = self.ring_offsets[ring];
        if count == 1 {
            let v = self.values[off];
            return v.is_finite().then_some((v, off));
        }
        let u = (lon_deg - self.lon_first_deg).rem_euclid(self.lon_span_deg) / self.lon_span_deg;
        let f_col = u * (count as f64);
        let c0 = (f_col.floor() as usize) % count;
        let c1 = (c0 + 1) % count;
        let t = (f_col - f_col.floor()).clamp(0.0, 1.0);
        let v0 = self.values[off + c0];
        let v1 = self.values[off + c1];
        if !(v0.is_finite() && v1.is_finite()) {
            return None;
        }
        let nearest_c = if t <= 0.5 { c0 } else { c1 };
        Some(((1.0 - t) * v0 + t * v1, off + nearest_c))
    }
}

impl GeoGridSampler for ReducedGaussianSampler<'_> {
    #[inline]
    fn sample(&self, lon_deg: f64, lat_deg: f64, cfg: &RasterConfig) -> (f64, i64) {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || lat_deg < -90.0 || lat_deg > 90.0 {
            return (f64::NAN, -1);
        }
        match cfg.sampling {
            SamplingMode::Nearest => {
                let ring = locate_nearest_axis(lat_deg, self.latitudes, self.lat_asc, None);
                self.sample_ring_nearest(ring, lon_deg)
            }
            SamplingMode::Bilinear => {
                let (r0, r1, ty) = locate_bracket_axis(lat_deg, self.latitudes, self.lat_asc, None);
                if r0 == r1 {
                    return match self.sample_ring_linear(r0, lon_deg) {
                        Some((v, flat)) => (v, flat as i64),
                        None => (f64::NAN, -1),
                    };
                }
                let Some((v0, flat0)) = self.sample_ring_linear(r0, lon_deg) else {
                    return (f64::NAN, -1);
                };
                let Some((v1, flat1)) = self.sample_ring_linear(r1, lon_deg) else {
                    return (f64::NAN, -1);
                };
                let val = (1.0 - ty) * v0 + ty * v1;
                let flat = if ty <= 0.5 { flat0 } else { flat1 };
                (val, flat as i64)
            }
        }
    }
}
