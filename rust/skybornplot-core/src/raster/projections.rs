//! Pure-Rust inverse formulas for common Cartopy geographic projections.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};

use super::{InverseProjection, RasterConfig, RasterError};

const ROBIN_FXC: f64 = 0.8487;
const ROBIN_FYC: f64 = 1.3523;
const ROBIN_C1: f64 = 11.459_155_902_616_464; // 36 / PI = 1 / 5 deg in rad

// Exact PROJ `PJ_robin.c` 19-knot table (lat = 0, 5, ..., 90 deg).
const ROBIN_X: [f64; 19] = [
    1.0, 0.9986, 0.9954, 0.99, 0.9822, 0.973, 0.96, 0.9427, 0.9216, 0.8962, 0.8679, 0.835, 0.7986,
    0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
];
const ROBIN_Y: [f64; 19] = [
    0.0, 0.062, 0.124, 0.186, 0.248, 0.31, 0.372, 0.434, 0.4958, 0.5571, 0.6176, 0.6769, 0.7346,
    0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0,
];

/// Closed-form and iterative Rust inverse projections matching PROJ 9 / Cartopy conventions.
#[derive(Debug, Clone, PartialEq)]
pub enum BuiltinProjection {
    /// Cartopy `PlateCarree` / `+proj=eqc` in degree units.
    PlateCarree { central_longitude: f64 },
    /// Cartopy `Mercator` / ellipsoidal `+proj=merc`.
    Mercator {
        central_longitude: f64,
        scale_k0: f64,
        a: f64,
        e: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// Cartopy `NorthPolarStereo` / `SouthPolarStereo` / ellipsoidal `+proj=stere`.
    PolarStereographic {
        central_longitude: f64,
        is_north: bool,
        a: f64,
        e: f64,
        scale_factor: f64,
        true_scale_lat_deg: Option<f64>,
        false_easting: f64,
        false_northing: f64,
    },
    /// Cartopy `LambertConformal` / ellipsoidal 1-SP or 2-SP `+proj=lcc`.
    LambertConformal {
        central_longitude: f64,
        a: f64,
        e: f64,
        n: f64,
        f_const: f64,
        rho_0: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// Cartopy `Robinson` / `+proj=robin`.
    Robinson {
        central_longitude: f64,
        a: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// Cartopy `Mollweide` / `+proj=moll`.
    Mollweide {
        central_longitude: f64,
        a: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// Cartopy `Orthographic` / `+proj=ortho` (spherical or ellipsoidal).
    Orthographic {
        central_longitude: f64,
        central_latitude: f64,
        a: f64,
        e: f64,
        false_easting: f64,
        false_northing: f64,
    },
}

#[inline]
fn snyder_m(phi: f64, e: f64) -> f64 {
    let s = e * phi.sin();
    phi.cos() / (1.0 - s * s).sqrt()
}

#[inline]
fn snyder_t(phi: f64, e: f64) -> f64 {
    let esin = e * phi.sin();
    (FRAC_PI_4 - 0.5 * phi).tan() / ((1.0 - esin) / (1.0 + esin)).powf(0.5 * e)
}

#[inline]
fn conformal_t_to_phi(t: f64, e: f64, cfg: &RasterConfig) -> f64 {
    let mut phi = FRAC_PI_2 - 2.0 * t.atan();
    if e <= 0.0 {
        return phi;
    }
    let half_e = 0.5 * e;
    for _ in 0..cfg.newton_max_iter {
        let esin = e * phi.sin();
        let next = FRAC_PI_2 - 2.0 * (t * ((1.0 - esin) / (1.0 + esin)).powf(half_e)).atan();
        if (next - phi).abs() <= cfg.newton_tol {
            return next;
        }
        phi = next;
    }
    phi
}

#[inline]
fn wrap_deg_180(deg: f64) -> f64 {
    (deg + 180.0).rem_euclid(360.0) - 180.0
}

#[inline]
fn sterling_cubic_coefs(table: &[f64; 19], idx: usize) -> [f64; 4] {
    // Match PROJ `PJ_robin.c` piecewise quadratic/cubic interpolation coefficients across 5-deg intervals.
    let v0 = table[idx];
    let vm1 = if idx == 0 {
        // Odd symmetry for Y (`Y[0] == 0`), even symmetry for X (`X[0] == 1`).
        if table[0] == 0.0 {
            -table[1]
        } else {
            table[1]
        }
    } else {
        table[idx - 1]
    };
    let vp1 = table[idx + 1];
    let vp2 = if idx + 2 <= 18 {
        table[idx + 2]
    } else {
        2.0 * table[18] - table[17]
    };
    // Catmull-Rom cubic matching values at t=0,1 and central slopes at both knots.
    let d0 = 0.5 * (vp1 - vm1);
    let d1 = 0.5 * (vp2 - v0);
    let c0 = v0;
    let c1 = d0;
    let c2 = 3.0 * (vp1 - v0) - 2.0 * d0 - d1;
    let c3 = 2.0 * (v0 - vp1) + d0 + d1;
    [c0, c1, c2, c3]
}

fn validate_positive_finite(v: f64, name: &str) -> Result<f64, RasterError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(RasterError::new(format!("{name} must be finite and > 0")));
    }
    Ok(v)
}

fn validate_finite(v: f64, name: &str) -> Result<f64, RasterError> {
    if !v.is_finite() {
        return Err(RasterError::new(format!("{name} must be finite")));
    }
    Ok(v)
}

impl BuiltinProjection {
    /// Construct a validated built-in projection from its canonical name and flat parameter list.
    ///
    /// Parameter layouts:
    /// - `"plate_carree"`: `[central_longitude]`
    /// - `"mercator"`: `[central_longitude, scale_k0, a, e, false_easting, false_northing]`
    /// - `"north_polar_stereo"` / `"south_polar_stereo"`:
    ///   `[central_longitude, a, e, scale_factor, true_scale_lat_deg_or_nan, false_easting, false_northing]`
    /// - `"lambert_conformal"`:
    ///   `[central_longitude, central_latitude, lat_1, lat_2, a, e, false_easting, false_northing]`
    /// - `"robinson"`: `[central_longitude, a, false_easting, false_northing]`
    /// - `"mollweide"`: `[central_longitude, a, false_easting, false_northing]`
    /// - `"orthographic"`:
    ///   `[central_longitude, central_latitude, a, e, false_easting, false_northing]`
    pub fn from_name(name: &str, params: &[f64]) -> Result<Self, RasterError> {
        let key = name.trim().to_ascii_lowercase();
        let req_len = |expected: usize| -> Result<(), RasterError> {
            if params.len() != expected {
                return Err(RasterError::new(format!(
                    "projection {key:?} expects {expected} parameters, got {}",
                    params.len()
                )));
            }
            Ok(())
        };

        match key.as_str() {
            "plate_carree" => {
                req_len(1)?;
                Ok(Self::PlateCarree {
                    central_longitude: validate_finite(params[0], "central_longitude")?,
                })
            }
            "mercator" => {
                req_len(6)?;
                let e = validate_finite(params[3], "e")?;
                if !(0.0..1.0).contains(&e) {
                    return Err(RasterError::new("eccentricity e must be in [0, 1)"));
                }
                Ok(Self::Mercator {
                    central_longitude: validate_finite(params[0], "central_longitude")?,
                    scale_k0: validate_positive_finite(params[1], "scale_k0")?,
                    a: validate_positive_finite(params[2], "a")?,
                    e,
                    false_easting: validate_finite(params[4], "false_easting")?,
                    false_northing: validate_finite(params[5], "false_northing")?,
                })
            }
            "north_polar_stereo" | "south_polar_stereo" => {
                req_len(7)?;
                let e = validate_finite(params[2], "e")?;
                if !(0.0..1.0).contains(&e) {
                    return Err(RasterError::new("eccentricity e must be in [0, 1)"));
                }
                let true_scale_lat_deg = if params[4].is_nan() {
                    None
                } else {
                    let lat = validate_finite(params[4], "true_scale_lat_deg")?;
                    if lat.abs() <= 0.0 || lat.abs() > 90.0 {
                        return Err(RasterError::new(
                            "true_scale_lat_deg magnitude must be in (0, 90]",
                        ));
                    }
                    Some(lat)
                };
                Ok(Self::PolarStereographic {
                    central_longitude: validate_finite(params[0], "central_longitude")?,
                    is_north: key == "north_polar_stereo",
                    a: validate_positive_finite(params[1], "a")?,
                    e,
                    scale_factor: validate_positive_finite(params[3], "scale_factor")?,
                    true_scale_lat_deg,
                    false_easting: validate_finite(params[5], "false_easting")?,
                    false_northing: validate_finite(params[6], "false_northing")?,
                })
            }
            "lambert_conformal" => {
                req_len(8)?;
                let central_longitude = validate_finite(params[0], "central_longitude")?;
                let central_latitude = validate_finite(params[1], "central_latitude")?;
                let lat_1 = validate_finite(params[2], "lat_1")?;
                let lat_2 = validate_finite(params[3], "lat_2")?;
                let a = validate_positive_finite(params[4], "a")?;
                let e = validate_finite(params[5], "e")?;
                if !(0.0..1.0).contains(&e) {
                    return Err(RasterError::new("eccentricity e must be in [0, 1)"));
                }
                let false_easting = validate_finite(params[6], "false_easting")?;
                let false_northing = validate_finite(params[7], "false_northing")?;

                let phi_0 = central_latitude.to_radians();
                let phi_1 = lat_1.to_radians();
                let phi_2 = lat_2.to_radians();
                if phi_1.abs() >= FRAC_PI_2 || phi_2.abs() >= FRAC_PI_2 {
                    return Err(RasterError::new(
                        "standard parallels must be inside (-90, 90)",
                    ));
                }
                let m1 = snyder_m(phi_1, e);
                let t1 = snyder_t(phi_1, e);
                let t0 = if phi_0.abs() >= FRAC_PI_2 - 1e-12 {
                    0.0
                } else {
                    snyder_t(phi_0, e)
                };
                let n = if (phi_1 - phi_2).abs() < 1e-10 {
                    phi_1.sin()
                } else {
                    let m2 = snyder_m(phi_2, e);
                    let t2 = snyder_t(phi_2, e);
                    (m1.ln() - m2.ln()) / (t1.ln() - t2.ln())
                };
                if !n.is_finite() || n.abs() < 1e-10 {
                    return Err(RasterError::new(
                        "LambertConformal cone constant n must be finite and non-zero",
                    ));
                }
                let f_const = m1 / (n * t1.powf(n));
                let rho_0 = if t0 <= 0.0 {
                    0.0
                } else {
                    a * f_const * t0.powf(n)
                };
                Ok(Self::LambertConformal {
                    central_longitude,
                    a,
                    e,
                    n,
                    f_const,
                    rho_0,
                    false_easting,
                    false_northing,
                })
            }
            "robinson" => {
                req_len(4)?;
                Ok(Self::Robinson {
                    central_longitude: validate_finite(params[0], "central_longitude")?,
                    a: validate_positive_finite(params[1], "a")?,
                    false_easting: validate_finite(params[2], "false_easting")?,
                    false_northing: validate_finite(params[3], "false_northing")?,
                })
            }
            "mollweide" => {
                req_len(4)?;
                Ok(Self::Mollweide {
                    central_longitude: validate_finite(params[0], "central_longitude")?,
                    a: validate_positive_finite(params[1], "a")?,
                    false_easting: validate_finite(params[2], "false_easting")?,
                    false_northing: validate_finite(params[3], "false_northing")?,
                })
            }
            "orthographic" => {
                req_len(6)?;
                let e = validate_finite(params[3], "e")?;
                if !(0.0..1.0).contains(&e) {
                    return Err(RasterError::new("eccentricity e must be in [0, 1)"));
                }
                Ok(Self::Orthographic {
                    central_longitude: validate_finite(params[0], "central_longitude")?,
                    central_latitude: validate_finite(params[1], "central_latitude")?,
                    a: validate_positive_finite(params[2], "a")?,
                    e,
                    false_easting: validate_finite(params[4], "false_easting")?,
                    false_northing: validate_finite(params[5], "false_northing")?,
                })
            }
            other => Err(RasterError::new(format!(
                "Unsupported built-in projection {other:?}"
            ))),
        }
    }
}

impl InverseProjection for BuiltinProjection {
    #[inline]
    fn inverse(&self, x: f64, y: f64, cfg: &RasterConfig) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match *self {
            Self::PlateCarree { central_longitude } => {
                if y < -90.0 || y > 90.0 {
                    return None;
                }
                Some((wrap_deg_180(x + central_longitude), y))
            }
            Self::Mercator {
                central_longitude,
                scale_k0,
                a,
                e,
                false_easting,
                false_northing,
            } => {
                let dx = x - false_easting;
                let dy = y - false_northing;
                let denom = a * scale_k0;
                let lam = dx / denom;
                if lam.abs() > PI + cfg.polar_eps {
                    return None;
                }
                let t = (-dy / denom).exp();
                let phi = conformal_t_to_phi(t, e, cfg);
                if !phi.is_finite() || phi.abs() > FRAC_PI_2 {
                    return None;
                }
                Some((
                    wrap_deg_180(central_longitude + lam.to_degrees()),
                    phi.to_degrees(),
                ))
            }
            Self::PolarStereographic {
                central_longitude,
                is_north,
                a,
                e,
                scale_factor,
                true_scale_lat_deg,
                false_easting,
                false_northing,
            } => {
                let dx = x - false_easting;
                let dy = y - false_northing;
                let rho = dx.hypot(dy);
                if rho <= cfg.polar_eps * a {
                    let lat = if is_north { 90.0 } else { -90.0 };
                    return Some((wrap_deg_180(central_longitude), lat));
                }
                let t = match true_scale_lat_deg {
                    Some(lat_ts_deg) if lat_ts_deg.abs() < 90.0 - 1e-9 => {
                        let phi_c = lat_ts_deg.abs().to_radians();
                        let m_c = snyder_m(phi_c, e);
                        let t_c = snyder_t(phi_c, e);
                        rho * t_c / (a * m_c)
                    }
                    _ => {
                        let e_term = if e > 0.0 {
                            ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt()
                        } else {
                            1.0
                        };
                        rho * e_term / (2.0 * a * scale_factor)
                    }
                };
                let phi_mag = conformal_t_to_phi(t, e, cfg);
                let phi = if is_north { phi_mag } else { -phi_mag };
                let lam = if is_north {
                    dx.atan2(-dy)
                } else {
                    dx.atan2(dy)
                };
                Some((
                    wrap_deg_180(central_longitude + lam.to_degrees()),
                    phi.to_degrees(),
                ))
            }
            Self::LambertConformal {
                central_longitude,
                a,
                e,
                n,
                f_const,
                rho_0,
                false_easting,
                false_northing,
            } => {
                let dx = x - false_easting;
                let dy_p = rho_0 - (y - false_northing);
                let rho = dx.hypot(dy_p) * n.signum();
                if rho.abs() <= cfg.polar_eps * a {
                    let lat = if n >= 0.0 { 90.0 } else { -90.0 };
                    return Some((wrap_deg_180(central_longitude), lat));
                }
                let theta = if n >= 0.0 {
                    dx.atan2(dy_p)
                } else {
                    (-dx).atan2(-dy_p)
                };
                let lam = theta / n;
                if lam.abs() > PI + cfg.polar_eps {
                    return None;
                }
                let ratio = (rho / (a * f_const)).max(0.0);
                let t = ratio.powf(1.0 / n);
                let phi = conformal_t_to_phi(t, e, cfg);
                if !phi.is_finite() || phi.abs() > FRAC_PI_2 {
                    return None;
                }
                Some((
                    wrap_deg_180(central_longitude + lam.to_degrees()),
                    phi.to_degrees(),
                ))
            }
            Self::Robinson {
                central_longitude,
                a,
                false_easting,
                false_northing,
            } => {
                let y_norm_signed = (y - false_northing) / (a * ROBIN_FYC);
                let y_abs = y_norm_signed.abs();
                if y_abs > 1.0 + cfg.polar_eps {
                    return None;
                }
                let y_clamped = y_abs.min(1.0);
                // Locate spline interval containing y_clamped (monotonically increasing).
                let idx = if y_clamped >= 1.0 {
                    17usize
                } else {
                    let pos = ROBIN_Y.partition_point(|&yk| yk <= y_clamped);
                    pos.saturating_sub(1).min(17)
                };
                let yc = sterling_cubic_coefs(&ROBIN_Y, idx);
                let xc = sterling_cubic_coefs(&ROBIN_X, idx);
                let span_y = ROBIN_Y[idx + 1] - ROBIN_Y[idx];
                let mut t = if span_y > 0.0 {
                    ((y_clamped - ROBIN_Y[idx]) / span_y).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for _ in 0..cfg.newton_max_iter {
                    let f = ((yc[3] * t + yc[2]) * t + yc[1]) * t + yc[0] - y_clamped;
                    if f.abs() <= cfg.newton_tol {
                        break;
                    }
                    let df = (3.0 * yc[3] * t + 2.0 * yc[2]) * t + yc[1];
                    if df.abs() <= cfg.polar_eps {
                        break;
                    }
                    t = (t - f / df).clamp(-0.25, 1.25);
                }
                let x_factor = ((xc[3] * t + xc[2]) * t + xc[1]) * t + xc[0];
                let lam = (x - false_easting) / (a * ROBIN_FXC * x_factor);
                if lam.abs() > PI + cfg.polar_eps {
                    return None;
                }
                let phi_rad = (((idx as f64) + t) / ROBIN_C1)
                    .clamp(0.0, FRAC_PI_2)
                    .copysign(y_norm_signed);
                Some((
                    wrap_deg_180(central_longitude + lam.to_degrees()),
                    phi_rad.to_degrees(),
                ))
            }
            Self::Mollweide {
                central_longitude,
                a,
                false_easting,
                false_northing,
            } => {
                let dx = x - false_easting;
                let dy = y - false_northing;
                let s_theta = dy / (SQRT_2 * a);
                if s_theta.abs() > 1.0 + cfg.polar_eps {
                    return None;
                }
                let theta = s_theta.clamp(-1.0, 1.0).asin();
                let cos_theta = theta.cos();
                if cos_theta.abs() <= cfg.polar_eps {
                    let lat = if dy >= 0.0 { 90.0 } else { -90.0 };
                    return Some((wrap_deg_180(central_longitude), lat));
                }
                let lam = PI * dx / (2.0 * SQRT_2 * a * cos_theta);
                if lam.abs() > PI + cfg.polar_eps {
                    return None;
                }
                let sin_phi = ((2.0 * theta + (2.0 * theta).sin()) / PI).clamp(-1.0, 1.0);
                Some((
                    wrap_deg_180(central_longitude + lam.to_degrees()),
                    sin_phi.asin().to_degrees(),
                ))
            }
            Self::Orthographic {
                central_longitude,
                central_latitude,
                a,
                e,
                false_easting,
                false_northing,
            } => {
                let dx = (x - false_easting) / a;
                let dy = (y - false_northing) / a;
                let phi0 = central_latitude.to_radians();
                let sin0 = phi0.sin();
                let cos0 = phi0.cos();

                if e == 0.0 {
                    let rho = dx.hypot(dy);
                    if rho > 1.0 + cfg.polar_eps {
                        return None;
                    }
                    if rho <= cfg.polar_eps {
                        return Some((wrap_deg_180(central_longitude), central_latitude));
                    }
                    let c = rho.min(1.0).asin();
                    let sin_c = c.sin();
                    let cos_c = c.cos();
                    let sin_phi = (cos_c * sin0 + dy * sin_c * cos0 / rho).clamp(-1.0, 1.0);
                    let phi = sin_phi.asin();
                    let lam = (dx * sin_c).atan2(rho * cos0 * cos_c - dy * sin0 * sin_c);
                    return Some((
                        wrap_deg_180(central_longitude + lam.to_degrees()),
                        phi.to_degrees(),
                    ));
                }

                // Ellipsoidal orthographic inverse matching PROJ `PJ_ortho.c`.
                let es = e * e;
                let one_minus_es = 1.0 - es;
                let nu0 = 1.0 / (1.0 - es * sin0 * sin0).sqrt();
                let xp = dx;
                let yp = dy;
                let xy_norm_sq = xp * xp + yp * yp;
                if xy_norm_sq > 1.0 + cfg.polar_eps {
                    return None;
                }
                let rho = xy_norm_sq.sqrt();
                if rho <= cfg.polar_eps {
                    return Some((wrap_deg_180(central_longitude), central_latitude));
                }
                let mut c = rho.min(1.0).asin();
                let mut phi = (c.cos() * sin0 + yp * c.sin() * cos0 / rho)
                    .clamp(-1.0, 1.0)
                    .asin();
                let mut lam = (xp * c.sin()).atan2(rho * cos0 * c.cos() - yp * sin0 * c.sin());
                let mut converged = false;
                for _ in 0..cfg.newton_max_iter {
                    let (sp, cp) = phi.sin_cos();
                    let (sl, cl) = lam.sin_cos();
                    let nu = 1.0 / (1.0 - es * sp * sp).sqrt();
                    let dnu_dp = nu * nu * nu * es * sp * cp;
                    let fx = nu * cp * sl - xp;
                    let fy = cp * nu * (-sin0 * cl)
                        + cos0 * (one_minus_es * nu * sp + es * nu0 * sin0)
                        - yp;
                    if fx.hypot(fy) <= cfg.newton_tol {
                        converged = true;
                        break;
                    }
                    let dfx_dp = (dnu_dp * cp - nu * sp) * sl;
                    let dfx_dl = nu * cp * cl;
                    let dfy_dp = -(dnu_dp * cp - nu * sp) * sin0 * cl
                        + cos0 * one_minus_es * (dnu_dp * sp + nu * cp);
                    let dfy_dl = nu * cp * sin0 * sl;
                    let det = dfx_dp * dfy_dl - dfx_dl * dfy_dp;
                    if det.abs() <= cfg.polar_eps {
                        break;
                    }
                    let dp = ((fx * dfy_dl - fy * dfx_dl) / det).clamp(-0.5, 0.5);
                    let dl = ((dfx_dp * fy - dfy_dp * fx) / det).clamp(-0.5, 0.5);
                    phi = (phi - dp).clamp(-FRAC_PI_2 + 1e-12, FRAC_PI_2 - 1e-12);
                    lam -= dl;
                    if dp.hypot(dl) <= cfg.newton_tol {
                        break;
                    }
                }
                if !converged {
                    let (sp, cp) = phi.sin_cos();
                    let (sl, cl) = lam.sin_cos();
                    let nu = 1.0 / (1.0 - es * sp * sp).sqrt();
                    let fx = nu * cp * sl - xp;
                    let fy = cp * nu * (-sin0 * cl)
                        + cos0 * (one_minus_es * nu * sp + es * nu0 * sin0)
                        - yp;
                    if fx.hypot(fy) > cfg.newton_tol.max(1e-6) {
                        return None;
                    }
                }
                // Front-hemisphere visibility test.
                let (sp, cp) = phi.sin_cos();
                c = sin0 * sp + cos0 * cp * lam.cos();
                if c < -cfg.polar_eps {
                    return None;
                }
                Some((
                    wrap_deg_180(central_longitude + lam.to_degrees()),
                    phi.to_degrees(),
                ))
            }
        }
    }
}
