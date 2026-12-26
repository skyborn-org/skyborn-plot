//! PyO3 bindings for `skybornplot_core::lic`.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::lic::{
    blend_lic_rgba as rs_blend_lic_rgba, compute_lic_projected as rs_compute_lic_projected,
    compute_lic_rectilinear as rs_compute_lic_rectilinear, LicBlendMode, LicConfig, LicOutput,
};
use skybornplot_core::ncl_stream::InterpolationMode;

use crate::raster_py::{extract_rgba_lut, parse_extent_and_proj};
use crate::{
    extract_f64_no_bool, extract_opt_f64_no_bool, maybe_detach, parse_opt_nonneg_usize,
    parse_opt_positive_usize, parse_positive_usize, reject_bool, F64Buffer,
};

fn require_1d(buf: &F64Buffer<'_>, name: &str) -> PyResult<usize> {
    if buf.shape().len() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
    }
    Ok(buf.shape()[0])
}

fn require_2d_shape(buf: &F64Buffer<'_>, expected: [usize; 2], name: &str) -> PyResult<()> {
    let sh = buf.shape();
    if sh.len() != 2 || sh[0] != expected[0] || sh[1] != expected[1] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({}, {})",
            expected[0], expected[1]
        )));
    }
    Ok(())
}

type LicReturn = (Py<PyArray2<f64>>, Py<PyArray2<f64>>);

#[inline]
fn to_py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

fn parse_u64_no_bool(obj: Option<&Bound<'_, PyAny>>, default: u64, name: &str) -> PyResult<u64> {
    match obj {
        Some(v) if !v.is_none() => {
            reject_bool(v, name)?;
            v.extract::<u64>()
        }
        _ => Ok(default),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_lic_config(
    kernel_length: Option<&Bound<'_, PyAny>>,
    step_px: Option<&Bound<'_, PyAny>>,
    stagnation_eps: Option<&Bound<'_, PyAny>>,
    contrast_low_pct: Option<&Bound<'_, PyAny>>,
    contrast_high_pct: Option<&Bound<'_, PyAny>>,
    blend_mode: &str,
    blend_strength: Option<&Bound<'_, PyAny>>,
    seed: Option<&Bound<'_, PyAny>>,
    interpolation: &str,
    cyclic_x: bool,
    period_x: Option<&Bound<'_, PyAny>>,
    map_direction: bool,
    pole_cos_floor: Option<&Bound<'_, PyAny>>,
    jacobian_det_eps: Option<&Bound<'_, PyAny>>,
    luminance_base_weight: Option<&Bound<'_, PyAny>>,
    luminance_midtone_weight: Option<&Bound<'_, PyAny>>,
    multiply_floor: Option<&Bound<'_, PyAny>>,
    multiply_span: Option<&Bound<'_, PyAny>>,
    newton_max_iter: Option<&Bound<'_, PyAny>>,
    newton_tol: Option<&Bound<'_, PyAny>>,
    polar_eps: Option<&Bound<'_, PyAny>>,
    parallel_min_pixels: Option<&Bound<'_, PyAny>>,
    max_resolution: Option<&Bound<'_, PyAny>>,
) -> PyResult<LicConfig> {
    let def = LicConfig::default();
    let cfg = LicConfig {
        kernel_length: parse_opt_positive_usize(kernel_length, def.kernel_length, "kernel_length")?,
        step_px: extract_opt_f64_no_bool(step_px, def.step_px, "step_px")?,
        stagnation_eps: extract_opt_f64_no_bool(
            stagnation_eps,
            def.stagnation_eps,
            "stagnation_eps",
        )?,
        contrast_low_pct: extract_opt_f64_no_bool(
            contrast_low_pct,
            def.contrast_low_pct,
            "contrast_low_pct",
        )?,
        contrast_high_pct: extract_opt_f64_no_bool(
            contrast_high_pct,
            def.contrast_high_pct,
            "contrast_high_pct",
        )?,
        blend_mode: LicBlendMode::parse(blend_mode).map_err(to_py_err)?,
        blend_strength: extract_opt_f64_no_bool(
            blend_strength,
            def.blend_strength,
            "blend_strength",
        )?,
        seed: parse_u64_no_bool(seed, def.seed, "seed")?,
        interpolation: InterpolationMode::parse(interpolation)
            .map_err(|e| PyValueError::new_err(e.message))?,
        cyclic_x,
        period_x: extract_opt_f64_no_bool(period_x, def.period_x, "period_x")?,
        map_direction,
        pole_cos_floor: extract_opt_f64_no_bool(
            pole_cos_floor,
            def.pole_cos_floor,
            "pole_cos_floor",
        )?,
        jacobian_det_eps: extract_opt_f64_no_bool(
            jacobian_det_eps,
            def.jacobian_det_eps,
            "jacobian_det_eps",
        )?,
        luminance_base_weight: extract_opt_f64_no_bool(
            luminance_base_weight,
            def.luminance_base_weight,
            "luminance_base_weight",
        )?,
        luminance_midtone_weight: extract_opt_f64_no_bool(
            luminance_midtone_weight,
            def.luminance_midtone_weight,
            "luminance_midtone_weight",
        )?,
        multiply_floor: extract_opt_f64_no_bool(
            multiply_floor,
            def.multiply_floor,
            "multiply_floor",
        )?,
        multiply_span: extract_opt_f64_no_bool(multiply_span, def.multiply_span, "multiply_span")?,
        newton_max_iter: parse_opt_positive_usize(
            newton_max_iter,
            def.newton_max_iter,
            "newton_max_iter",
        )?,
        newton_tol: extract_opt_f64_no_bool(newton_tol, def.newton_tol, "newton_tol")?,
        polar_eps: extract_opt_f64_no_bool(polar_eps, def.polar_eps, "polar_eps")?,
        parallel_min_pixels: parse_opt_nonneg_usize(
            parallel_min_pixels,
            def.parallel_min_pixels,
            "parallel_min_pixels",
        )?,
        max_resolution: parse_opt_positive_usize(
            max_resolution,
            def.max_resolution,
            "max_resolution",
        )?,
    };
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

fn finish_lic_output<'py>(
    py: Python<'py>,
    out: LicOutput,
    height: usize,
    width: usize,
) -> PyResult<LicReturn> {
    let lic_arr = PyArray1::from_vec(py, out.lic)
        .reshape([height, width])?
        .unbind();
    let scalar_arr = PyArray1::from_vec(py, out.scalar)
        .reshape([height, width])?
        .unbind();
    Ok((lic_arr, scalar_arr))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    x_coords,
    y_coords,
    u,
    v,
    x_pixel_coords,
    y_pixel_coords,
    *,
    scalar=None,
    kernel_length=None,
    step_px=None,
    stagnation_eps=None,
    contrast_low_pct=None,
    contrast_high_pct=None,
    blend_mode="luminance",
    blend_strength=None,
    seed=None,
    interpolation="bessel",
    cyclic_x=false,
    period_x=None,
    map_direction=true,
    pole_cos_floor=None,
    jacobian_det_eps=None,
    luminance_base_weight=None,
    luminance_midtone_weight=None,
    multiply_floor=None,
    multiply_span=None,
    newton_max_iter=None,
    newton_tol=None,
    polar_eps=None,
    parallel_min_pixels=None,
    max_resolution=None,
))]
fn compute_lic_rectilinear<'py>(
    py: Python<'py>,
    x_coords: &Bound<'py, PyAny>,
    y_coords: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    x_pixel_coords: &Bound<'py, PyAny>,
    y_pixel_coords: &Bound<'py, PyAny>,
    scalar: Option<&Bound<'py, PyAny>>,
    kernel_length: Option<&Bound<'py, PyAny>>,
    step_px: Option<&Bound<'py, PyAny>>,
    stagnation_eps: Option<&Bound<'py, PyAny>>,
    contrast_low_pct: Option<&Bound<'py, PyAny>>,
    contrast_high_pct: Option<&Bound<'py, PyAny>>,
    blend_mode: &str,
    blend_strength: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    interpolation: &str,
    cyclic_x: bool,
    period_x: Option<&Bound<'py, PyAny>>,
    map_direction: bool,
    pole_cos_floor: Option<&Bound<'py, PyAny>>,
    jacobian_det_eps: Option<&Bound<'py, PyAny>>,
    luminance_base_weight: Option<&Bound<'py, PyAny>>,
    luminance_midtone_weight: Option<&Bound<'py, PyAny>>,
    multiply_floor: Option<&Bound<'py, PyAny>>,
    multiply_span: Option<&Bound<'py, PyAny>>,
    newton_max_iter: Option<&Bound<'py, PyAny>>,
    newton_tol: Option<&Bound<'py, PyAny>>,
    polar_eps: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
    max_resolution: Option<&Bound<'py, PyAny>>,
) -> PyResult<LicReturn> {
    let cfg = build_lic_config(
        kernel_length,
        step_px,
        stagnation_eps,
        contrast_low_pct,
        contrast_high_pct,
        blend_mode,
        blend_strength,
        seed,
        interpolation,
        cyclic_x,
        period_x,
        map_direction,
        pole_cos_floor,
        jacobian_det_eps,
        luminance_base_weight,
        luminance_midtone_weight,
        multiply_floor,
        multiply_span,
        newton_max_iter,
        newton_tol,
        polar_eps,
        parallel_min_pixels,
        max_resolution,
    )?;
    let x_buf = F64Buffer::extract(py, x_coords)?;
    let y_buf = F64Buffer::extract(py, y_coords)?;
    let nx = require_1d(&x_buf, "x_coords")?;
    let ny = require_1d(&y_buf, "y_coords")?;
    let u_buf = F64Buffer::extract(py, u)?;
    let v_buf = F64Buffer::extract(py, v)?;
    require_2d_shape(&u_buf, [ny, nx], "u")?;
    require_2d_shape(&v_buf, [ny, nx], "v")?;
    let xp_buf = F64Buffer::extract(py, x_pixel_coords)?;
    let yp_buf = F64Buffer::extract(py, y_pixel_coords)?;
    let width = require_1d(&xp_buf, "x_pixel_coords")?;
    let height = require_1d(&yp_buf, "y_pixel_coords")?;
    let sc_buf = match scalar {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            require_2d_shape(&buf, [ny, nx], "scalar")?;
            Some(buf)
        }
        _ => None,
    };
    let x_slice = x_buf.as_slice();
    let y_slice = y_buf.as_slice();
    let u_slice = u_buf.as_slice();
    let v_slice = v_buf.as_slice();
    let sc_slice = sc_buf.as_ref().map(|b| b.as_slice());
    let xp_slice = xp_buf.as_slice();
    let yp_slice = yp_buf.as_slice();
    let work_elems = width.saturating_mul(height);

    let out = maybe_detach(py, work_elems, || {
        rs_compute_lic_rectilinear(
            x_slice, y_slice, u_slice, v_slice, sc_slice, xp_slice, yp_slice, &cfg,
        )
    })
    .map_err(to_py_err)?;
    finish_lic_output(py, out, height, width)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    lon_coords,
    lat_coords,
    u,
    v,
    width,
    height,
    *,
    scalar=None,
    extent=None,
    proj_name=None,
    proj_params=None,
    lon_grid=None,
    lat_grid=None,
    kernel_length=None,
    step_px=None,
    stagnation_eps=None,
    contrast_low_pct=None,
    contrast_high_pct=None,
    blend_mode="luminance",
    blend_strength=None,
    seed=None,
    interpolation="bessel",
    cyclic_x=false,
    period_x=None,
    map_direction=true,
    pole_cos_floor=None,
    jacobian_det_eps=None,
    luminance_base_weight=None,
    luminance_midtone_weight=None,
    multiply_floor=None,
    multiply_span=None,
    newton_max_iter=None,
    newton_tol=None,
    polar_eps=None,
    parallel_min_pixels=None,
    max_resolution=None,
))]
fn compute_lic_projected<'py>(
    py: Python<'py>,
    lon_coords: &Bound<'py, PyAny>,
    lat_coords: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    width: &Bound<'py, PyAny>,
    height: &Bound<'py, PyAny>,
    scalar: Option<&Bound<'py, PyAny>>,
    extent: Option<&Bound<'py, PyAny>>,
    proj_name: Option<&str>,
    proj_params: Option<&Bound<'py, PyAny>>,
    lon_grid: Option<&Bound<'py, PyAny>>,
    lat_grid: Option<&Bound<'py, PyAny>>,
    kernel_length: Option<&Bound<'py, PyAny>>,
    step_px: Option<&Bound<'py, PyAny>>,
    stagnation_eps: Option<&Bound<'py, PyAny>>,
    contrast_low_pct: Option<&Bound<'py, PyAny>>,
    contrast_high_pct: Option<&Bound<'py, PyAny>>,
    blend_mode: &str,
    blend_strength: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    interpolation: &str,
    cyclic_x: bool,
    period_x: Option<&Bound<'py, PyAny>>,
    map_direction: bool,
    pole_cos_floor: Option<&Bound<'py, PyAny>>,
    jacobian_det_eps: Option<&Bound<'py, PyAny>>,
    luminance_base_weight: Option<&Bound<'py, PyAny>>,
    luminance_midtone_weight: Option<&Bound<'py, PyAny>>,
    multiply_floor: Option<&Bound<'py, PyAny>>,
    multiply_span: Option<&Bound<'py, PyAny>>,
    newton_max_iter: Option<&Bound<'py, PyAny>>,
    newton_tol: Option<&Bound<'py, PyAny>>,
    polar_eps: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
    max_resolution: Option<&Bound<'py, PyAny>>,
) -> PyResult<LicReturn> {
    let w = parse_positive_usize(width, "width")?;
    let h = parse_positive_usize(height, "height")?;
    let cfg = build_lic_config(
        kernel_length,
        step_px,
        stagnation_eps,
        contrast_low_pct,
        contrast_high_pct,
        blend_mode,
        blend_strength,
        seed,
        interpolation,
        cyclic_x,
        period_x,
        map_direction,
        pole_cos_floor,
        jacobian_det_eps,
        luminance_base_weight,
        luminance_midtone_weight,
        multiply_floor,
        multiply_span,
        newton_max_iter,
        newton_tol,
        polar_eps,
        parallel_min_pixels,
        max_resolution,
    )?;
    let lon_buf = F64Buffer::extract(py, lon_coords)?;
    let lat_buf = F64Buffer::extract(py, lat_coords)?;
    let nx = require_1d(&lon_buf, "lon_coords")?;
    let ny = require_1d(&lat_buf, "lat_coords")?;
    let u_buf = F64Buffer::extract(py, u)?;
    let v_buf = F64Buffer::extract(py, v)?;
    require_2d_shape(&u_buf, [ny, nx], "u")?;
    require_2d_shape(&v_buf, [ny, nx], "v")?;
    let sc_buf = match scalar {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            require_2d_shape(&buf, [ny, nx], "scalar")?;
            Some(buf)
        }
        _ => None,
    };
    let parsed_proj = match proj_name {
        Some(name) => Some(parse_extent_and_proj(py, name, extent, proj_params)?),
        None => None,
    };
    let lg_buf = match lon_grid {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            require_2d_shape(&buf, [h, w], "lon_grid")?;
            Some(buf)
        }
        _ => None,
    };
    let ltg_buf = match lat_grid {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            require_2d_shape(&buf, [h, w], "lat_grid")?;
            Some(buf)
        }
        _ => None,
    };
    let lon_slice = lon_buf.as_slice();
    let lat_slice = lat_buf.as_slice();
    let u_slice = u_buf.as_slice();
    let v_slice = v_buf.as_slice();
    let sc_slice = sc_buf.as_ref().map(|b| b.as_slice());
    let lg_slice = lg_buf.as_ref().map(|b| b.as_slice());
    let ltg_slice = ltg_buf.as_ref().map(|b| b.as_slice());
    let work_elems = w.saturating_mul(h);

    let out = maybe_detach(py, work_elems, || {
        rs_compute_lic_projected(
            lon_slice,
            lat_slice,
            u_slice,
            v_slice,
            sc_slice,
            w,
            h,
            parsed_proj.as_ref().map(|(p, _)| p),
            parsed_proj.as_ref().map(|(_, ext)| *ext),
            lg_slice,
            ltg_slice,
            &cfg,
        )
    })
    .map_err(to_py_err)?;
    finish_lic_output(py, out, h, w)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    lic,
    vmin,
    vmax,
    *,
    scalar=None,
    lut=None,
    alpha=None,
    contrast_low_pct=None,
    contrast_high_pct=None,
    blend_mode="luminance",
    blend_strength=None,
    luminance_base_weight=None,
    luminance_midtone_weight=None,
    multiply_floor=None,
    multiply_span=None,
    parallel_min_pixels=None,
))]
fn blend_lic_rgba<'py>(
    py: Python<'py>,
    lic: &Bound<'py, PyAny>,
    vmin: &Bound<'py, PyAny>,
    vmax: &Bound<'py, PyAny>,
    scalar: Option<&Bound<'py, PyAny>>,
    lut: Option<&Bound<'py, PyAny>>,
    alpha: Option<&Bound<'py, PyAny>>,
    contrast_low_pct: Option<&Bound<'py, PyAny>>,
    contrast_high_pct: Option<&Bound<'py, PyAny>>,
    blend_mode: &str,
    blend_strength: Option<&Bound<'py, PyAny>>,
    luminance_base_weight: Option<&Bound<'py, PyAny>>,
    luminance_midtone_weight: Option<&Bound<'py, PyAny>>,
    multiply_floor: Option<&Bound<'py, PyAny>>,
    multiply_span: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyArray3<u8>>> {
    let vmin_val = extract_f64_no_bool(vmin, "vmin")?;
    let vmax_val = extract_f64_no_bool(vmax, "vmax")?;
    let alpha_val = extract_opt_f64_no_bool(alpha, 1.0, "alpha")?;
    let def = LicConfig::default();
    let cfg = LicConfig {
        contrast_low_pct: extract_opt_f64_no_bool(
            contrast_low_pct,
            def.contrast_low_pct,
            "contrast_low_pct",
        )?,
        contrast_high_pct: extract_opt_f64_no_bool(
            contrast_high_pct,
            def.contrast_high_pct,
            "contrast_high_pct",
        )?,
        blend_mode: LicBlendMode::parse(blend_mode).map_err(to_py_err)?,
        blend_strength: extract_opt_f64_no_bool(
            blend_strength,
            def.blend_strength,
            "blend_strength",
        )?,
        luminance_base_weight: extract_opt_f64_no_bool(
            luminance_base_weight,
            def.luminance_base_weight,
            "luminance_base_weight",
        )?,
        luminance_midtone_weight: extract_opt_f64_no_bool(
            luminance_midtone_weight,
            def.luminance_midtone_weight,
            "luminance_midtone_weight",
        )?,
        multiply_floor: extract_opt_f64_no_bool(
            multiply_floor,
            def.multiply_floor,
            "multiply_floor",
        )?,
        multiply_span: extract_opt_f64_no_bool(multiply_span, def.multiply_span, "multiply_span")?,
        parallel_min_pixels: parse_opt_nonneg_usize(
            parallel_min_pixels,
            def.parallel_min_pixels,
            "parallel_min_pixels",
        )?,
        ..def
    };
    cfg.validate().map_err(to_py_err)?;

    let lic_buf = F64Buffer::extract(py, lic)?;
    let shape = lic_buf.shape().to_vec();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("lic must be a 2D float64 array"));
    }
    let (height, width) = (shape[0], shape[1]);
    let lic_slice = lic_buf.as_slice();

    let sc_buf = match scalar {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            require_2d_shape(&buf, [height, width], "scalar")?;
            Some(buf)
        }
        _ => None,
    };
    let lut_vec: Option<Vec<u8>> = match lut {
        Some(obj) if !obj.is_none() => Some(extract_rgba_lut(obj)?),
        _ => None,
    };

    let sc_slice = sc_buf.as_ref().map(|b| b.as_slice());
    let work_elems = height.saturating_mul(width);
    let rgba = maybe_detach(py, work_elems, || {
        rs_blend_lic_rgba(
            lic_slice,
            sc_slice,
            vmin_val,
            vmax_val,
            lut_vec.as_deref(),
            alpha_val,
            &cfg,
        )
    })
    .map_err(to_py_err)?;

    Ok(PyArray1::from_vec(py, rgba)
        .reshape([height, width, 4])?
        .unbind())
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "lic")?;
    sub.add_function(wrap_pyfunction!(compute_lic_rectilinear, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_lic_projected, &sub)?)?;
    sub.add_function(wrap_pyfunction!(blend_lic_rgba, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
