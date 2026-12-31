//! PyO3 bindings for `skybornplot_core::raster`.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::raster::{
    ang2pix_nest, ang2pix_ring, build_cell_edge_rgba as rs_build_cell_edge_rgba, pix2ang_nest,
    pix2ang_ring, rasterize_lonlat_grid, rasterize_projected, values_to_rgba as rs_values_to_rgba,
    BuiltinProjection, GeoGridSampler, HealpixOrdering, HealpixSampler, RasterConfig, RasterError,
    RasterOutput, RectilinearSampler, ReducedGaussianSampler, SamplingMode,
};

use crate::{
    extract_f64_no_bool, extract_opt_f64_no_bool, maybe_detach, parse_opt_nonneg_usize,
    parse_opt_positive_usize, parse_positive_usize, require_1d, require_2d_shape, F64Buffer,
    Isize1DBuffer,
};

type RasterReturn = (Py<PyArray2<f64>>, Option<Py<PyArray2<i64>>>);

#[inline]
fn to_py_err(err: RasterError) -> PyErr {
    PyValueError::new_err(err.message)
}

fn parse_sampling_mode(sampling: &str) -> PyResult<SamplingMode> {
    match sampling.trim().to_ascii_lowercase().as_str() {
        "nearest" => Ok(SamplingMode::Nearest),
        "bilinear" | "linear" => Ok(SamplingMode::Bilinear),
        other => Err(PyValueError::new_err(format!(
            "Unsupported sampling mode {other:?}; expected 'nearest' or 'bilinear'"
        ))),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "config builder unpacks optional Python keyword arguments for rasterization"
)]
fn build_raster_config(
    sampling: &str,
    cyclic_x: bool,
    period_x: Option<&Bound<'_, PyAny>>,
    newton_max_iter: Option<&Bound<'_, PyAny>>,
    newton_tol: Option<&Bound<'_, PyAny>>,
    polar_eps: Option<&Bound<'_, PyAny>>,
    uniform_grid_tol: Option<&Bound<'_, PyAny>>,
    parallel_min_pixels: Option<&Bound<'_, PyAny>>,
) -> PyResult<RasterConfig> {
    let def = RasterConfig::default();
    let cfg = RasterConfig {
        sampling: parse_sampling_mode(sampling)?,
        cyclic_x,
        period_x: extract_opt_f64_no_bool(period_x, def.period_x, "period_x")?,
        newton_max_iter: parse_opt_positive_usize(
            newton_max_iter,
            def.newton_max_iter,
            "newton_max_iter",
        )?,
        newton_tol: extract_opt_f64_no_bool(newton_tol, def.newton_tol, "newton_tol")?,
        polar_eps: extract_opt_f64_no_bool(polar_eps, def.polar_eps, "polar_eps")?,
        uniform_grid_tol: extract_opt_f64_no_bool(
            uniform_grid_tol,
            def.uniform_grid_tol,
            "uniform_grid_tol",
        )?,
        parallel_min_pixels: parse_opt_nonneg_usize(
            parallel_min_pixels,
            def.parallel_min_pixels,
            "parallel_min_pixels",
        )?,
    };
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

fn finish_raster_output<'py>(
    py: Python<'py>,
    out: RasterOutput,
    height: usize,
    width: usize,
) -> PyResult<RasterReturn> {
    let values_arr = PyArray1::from_vec(py, out.values)
        .reshape([height, width])?
        .unbind();
    let ids_arr = match out.cell_ids {
        Some(ids) => Some(
            PyArray1::from_vec(py, ids)
                .reshape([height, width])?
                .unbind(),
        ),
        None => None,
    };
    Ok((values_arr, ids_arr))
}

/// Parse and construct a `BuiltinProjection` plus 4-element extent `[x0, y0, x1, y1]`.
pub(crate) fn parse_extent_and_proj<'py>(
    py: Python<'py>,
    name: &str,
    extent: Option<&Bound<'py, PyAny>>,
    proj_params: Option<&Bound<'py, PyAny>>,
) -> PyResult<(BuiltinProjection, [f64; 4])> {
    let ext_obj = extent.ok_or_else(|| {
        PyValueError::new_err("extent=(x0, y0, x1, y1) is required with proj_name")
    })?;
    let ext_buf = F64Buffer::extract(py, ext_obj)?;
    let ext_slice = ext_buf.as_slice();
    if ext_slice.len() != 4 {
        return Err(PyValueError::new_err(
            "extent must contain 4 numbers (x0, y0, x1, y1)",
        ));
    }
    let extent_arr = [ext_slice[0], ext_slice[1], ext_slice[2], ext_slice[3]];
    let params_buf = match proj_params {
        Some(obj) if !obj.is_none() => Some(F64Buffer::extract(py, obj)?),
        _ => None,
    };
    let params_slice = params_buf.as_ref().map_or(&[][..], |b| b.as_slice());
    let proj = BuiltinProjection::from_name(name, params_slice).map_err(to_py_err)?;
    Ok((proj, extent_arr))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal rasterization dispatcher forwards unpacked Python grid, projection, and config arguments"
)]
fn dispatch_rasterize<'py, S: GeoGridSampler>(
    py: Python<'py>,
    sampler: &S,
    width: usize,
    height: usize,
    extent: Option<&Bound<'py, PyAny>>,
    proj_name: Option<&str>,
    proj_params: Option<&Bound<'py, PyAny>>,
    lon_grid: Option<&Bound<'py, PyAny>>,
    lat_grid: Option<&Bound<'py, PyAny>>,
    return_cell_ids: bool,
    cfg: &RasterConfig,
) -> PyResult<RasterReturn> {
    let work_elems = width.saturating_mul(height);

    if let Some(name) = proj_name {
        let (proj, extent_arr) = parse_extent_and_proj(py, name, extent, proj_params)?;
        let out = maybe_detach(py, work_elems, || {
            rasterize_projected(
                &proj,
                sampler,
                width,
                height,
                extent_arr,
                return_cell_ids,
                cfg,
            )
        })
        .map_err(to_py_err)?;
        return finish_raster_output(py, out, height, width);
    }

    let (Some(lon_obj), Some(lat_obj)) = (lon_grid, lat_grid) else {
        return Err(PyValueError::new_err(
            "Provide either (proj_name, extent) or fallback (lon_grid, lat_grid)",
        ));
    };
    let lon_buf = F64Buffer::extract(py, lon_obj)?;
    let lat_buf = F64Buffer::extract(py, lat_obj)?;
    require_2d_shape(&lon_buf, [height, width], "lon_grid")?;
    require_2d_shape(&lat_buf, [height, width], "lat_grid")?;
    let lon_slice = lon_buf.as_slice();
    let lat_slice = lat_buf.as_slice();
    let out = maybe_detach(py, work_elems, || {
        rasterize_lonlat_grid(
            sampler,
            lon_slice,
            lat_slice,
            width,
            height,
            return_cell_ids,
            cfg,
        )
    })
    .map_err(to_py_err)?;
    finish_raster_output(py, out, height, width)
}

#[pyfunction]
#[pyo3(signature = (
    lon,
    lat,
    values,
    width,
    height,
    *,
    extent=None,
    proj_name=None,
    proj_params=None,
    lon_grid=None,
    lat_grid=None,
    sampling="nearest",
    cyclic_x=true,
    period_x=None,
    return_cell_ids=false,
    newton_max_iter=None,
    newton_tol=None,
    polar_eps=None,
    uniform_grid_tol=None,
    parallel_min_pixels=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for rectilinear rasterization"
)]
fn rasterize_rectilinear<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    width: &Bound<'py, PyAny>,
    height: &Bound<'py, PyAny>,
    extent: Option<&Bound<'py, PyAny>>,
    proj_name: Option<&str>,
    proj_params: Option<&Bound<'py, PyAny>>,
    lon_grid: Option<&Bound<'py, PyAny>>,
    lat_grid: Option<&Bound<'py, PyAny>>,
    sampling: &str,
    cyclic_x: bool,
    period_x: Option<&Bound<'py, PyAny>>,
    return_cell_ids: bool,
    newton_max_iter: Option<&Bound<'py, PyAny>>,
    newton_tol: Option<&Bound<'py, PyAny>>,
    polar_eps: Option<&Bound<'py, PyAny>>,
    uniform_grid_tol: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
) -> PyResult<RasterReturn> {
    let w = parse_positive_usize(width, "width")?;
    let h = parse_positive_usize(height, "height")?;
    let cfg = build_raster_config(
        sampling,
        cyclic_x,
        period_x,
        newton_max_iter,
        newton_tol,
        polar_eps,
        uniform_grid_tol,
        parallel_min_pixels,
    )?;

    let lon_buf = F64Buffer::extract(py, lon)?;
    let lat_buf = F64Buffer::extract(py, lat)?;
    let val_buf = F64Buffer::extract(py, values)?;
    if lon_buf.shape().len() != 1 || lat_buf.shape().len() != 1 {
        return Err(PyValueError::new_err("lon and lat must be 1D arrays"));
    }
    let val_shape = val_buf.shape();
    if val_shape.len() != 2
        || val_shape[0] != lat_buf.shape()[0]
        || val_shape[1] != lon_buf.shape()[0]
    {
        return Err(PyValueError::new_err(
            "values must have shape (len(lat), len(lon))",
        ));
    }

    let sampler = RectilinearSampler::new(
        lon_buf.as_slice(),
        lat_buf.as_slice(),
        val_buf.as_slice(),
        &cfg,
    )
    .map_err(to_py_err)?;
    dispatch_rasterize(
        py,
        &sampler,
        w,
        h,
        extent,
        proj_name,
        proj_params,
        lon_grid,
        lat_grid,
        return_cell_ids,
        &cfg,
    )
}

#[pyfunction]
#[pyo3(signature = (
    values,
    pl,
    latitudes,
    width,
    height,
    *,
    lon_first_deg=None,
    lon_span_deg=None,
    extent=None,
    proj_name=None,
    proj_params=None,
    lon_grid=None,
    lat_grid=None,
    sampling="nearest",
    return_cell_ids=false,
    newton_max_iter=None,
    newton_tol=None,
    polar_eps=None,
    uniform_grid_tol=None,
    parallel_min_pixels=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for reduced Gaussian grid rasterization"
)]
fn rasterize_reduced_gg<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    latitudes: &Bound<'py, PyAny>,
    width: &Bound<'py, PyAny>,
    height: &Bound<'py, PyAny>,
    lon_first_deg: Option<&Bound<'py, PyAny>>,
    lon_span_deg: Option<&Bound<'py, PyAny>>,
    extent: Option<&Bound<'py, PyAny>>,
    proj_name: Option<&str>,
    proj_params: Option<&Bound<'py, PyAny>>,
    lon_grid: Option<&Bound<'py, PyAny>>,
    lat_grid: Option<&Bound<'py, PyAny>>,
    sampling: &str,
    return_cell_ids: bool,
    newton_max_iter: Option<&Bound<'py, PyAny>>,
    newton_tol: Option<&Bound<'py, PyAny>>,
    polar_eps: Option<&Bound<'py, PyAny>>,
    uniform_grid_tol: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
) -> PyResult<RasterReturn> {
    let w = parse_positive_usize(width, "width")?;
    let h = parse_positive_usize(height, "height")?;
    let lon_first = extract_opt_f64_no_bool(lon_first_deg, 0.0, "lon_first_deg")?;
    let lon_span = extract_opt_f64_no_bool(lon_span_deg, 360.0, "lon_span_deg")?;
    let cfg = build_raster_config(
        sampling,
        true,
        None,
        newton_max_iter,
        newton_tol,
        polar_eps,
        uniform_grid_tol,
        parallel_min_pixels,
    )?;

    let val_buf = F64Buffer::extract(py, values)?;
    if val_buf.shape().len() != 1 {
        return Err(PyValueError::new_err(
            "reduced Gaussian values must be a 1D packed array",
        ));
    }
    let lat_buf = F64Buffer::extract(py, latitudes)?;
    if lat_buf.shape().len() != 1 {
        return Err(PyValueError::new_err("latitudes must be a 1D array"));
    }
    let pl_vec = crate::extract_1d_usize_offsets(
        py,
        pl,
        "pl must be a 1D integer array",
        "pl entries must be non-negative",
    )?;
    let sampler = ReducedGaussianSampler::new(
        val_buf.as_slice(),
        &pl_vec,
        lat_buf.as_slice(),
        lon_first,
        lon_span,
    )
    .map_err(to_py_err)?;
    dispatch_rasterize(
        py,
        &sampler,
        w,
        h,
        extent,
        proj_name,
        proj_params,
        lon_grid,
        lat_grid,
        return_cell_ids,
        &cfg,
    )
}

#[pyfunction]
#[pyo3(signature = (
    values,
    nside,
    ordering,
    width,
    height,
    *,
    extent=None,
    proj_name=None,
    proj_params=None,
    lon_grid=None,
    lat_grid=None,
    return_cell_ids=false,
    newton_max_iter=None,
    newton_tol=None,
    polar_eps=None,
    uniform_grid_tol=None,
    parallel_min_pixels=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for HEALPix rasterization"
)]
fn rasterize_healpix<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: &Bound<'py, PyAny>,
    ordering: &str,
    width: &Bound<'py, PyAny>,
    height: &Bound<'py, PyAny>,
    extent: Option<&Bound<'py, PyAny>>,
    proj_name: Option<&str>,
    proj_params: Option<&Bound<'py, PyAny>>,
    lon_grid: Option<&Bound<'py, PyAny>>,
    lat_grid: Option<&Bound<'py, PyAny>>,
    return_cell_ids: bool,
    newton_max_iter: Option<&Bound<'py, PyAny>>,
    newton_tol: Option<&Bound<'py, PyAny>>,
    polar_eps: Option<&Bound<'py, PyAny>>,
    uniform_grid_tol: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
) -> PyResult<RasterReturn> {
    let w = parse_positive_usize(width, "width")?;
    let h = parse_positive_usize(height, "height")?;
    let nside_u = parse_positive_usize(nside, "nside")? as u64;
    let ord = HealpixOrdering::from_name(ordering).map_err(to_py_err)?;
    let cfg = build_raster_config(
        "nearest",
        true,
        None,
        newton_max_iter,
        newton_tol,
        polar_eps,
        uniform_grid_tol,
        parallel_min_pixels,
    )?;

    let val_buf = F64Buffer::extract(py, values)?;
    if val_buf.shape().len() != 1 {
        return Err(PyValueError::new_err(
            "HEALPix values must be a 1D array of length 12 * nside^2",
        ));
    }
    let sampler = HealpixSampler::new(val_buf.as_slice(), nside_u, ord).map_err(to_py_err)?;
    dispatch_rasterize(
        py,
        &sampler,
        w,
        h,
        extent,
        proj_name,
        proj_params,
        lon_grid,
        lat_grid,
        return_cell_ids,
        &cfg,
    )
}

#[pyfunction]
#[pyo3(signature = (cell_ids, width, height, edge_rgba=(0, 0, 0, 255), parallel_min_pixels=None))]
fn build_cell_edge_rgba<'py>(
    py: Python<'py>,
    cell_ids: &Bound<'py, PyAny>,
    width: &Bound<'py, PyAny>,
    height: &Bound<'py, PyAny>,
    edge_rgba: (u8, u8, u8, u8),
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyArray3<u8>>> {
    let w = parse_positive_usize(width, "width")?;
    let h = parse_positive_usize(height, "height")?;
    let cfg = build_raster_config(
        "nearest",
        true,
        None,
        None,
        None,
        None,
        None,
        parallel_min_pixels,
    )?;
    let ids_buf = cell_ids
        .extract::<numpy::PyReadonlyArray2<i64>>()
        .map_err(|_| PyValueError::new_err("cell_ids must be a 2D int64 array"))?;
    let shape = ids_buf.shape();
    if shape[0] != h || shape[1] != w {
        return Err(PyValueError::new_err(
            "cell_ids shape must match (height, width)",
        ));
    }
    let contig = crate::readonly_array_to_contig_vec(&ids_buf);
    let edge = [edge_rgba.0, edge_rgba.1, edge_rgba.2, edge_rgba.3];
    let rgba = maybe_detach(py, w.saturating_mul(h), || {
        rs_build_cell_edge_rgba(&contig, w, h, edge, &cfg)
    })
    .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, rgba).reshape([h, w, 4])?.unbind())
}

/// Extract a contiguous `(M, 4)` `uint8` RGBA lookup table.
pub(crate) fn extract_rgba_lut(lut: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let lut_arr = lut
        .extract::<numpy::PyReadonlyArray2<u8>>()
        .map_err(|_| PyValueError::new_err("lut must be a 2D uint8 array of shape (M, 4)"))?;
    if lut_arr.shape()[0] == 0 || lut_arr.shape()[1] != 4 {
        return Err(PyValueError::new_err(
            "lut must have non-empty shape (M, 4)",
        ));
    }
    Ok(crate::readonly_array_to_contig_vec(&lut_arr))
}

#[pyfunction]
#[pyo3(signature = (values, vmin, vmax, lut, alpha=None, parallel_min_pixels=None))]
fn values_to_rgba<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    vmin: &Bound<'py, PyAny>,
    vmax: &Bound<'py, PyAny>,
    lut: &Bound<'py, PyAny>,
    alpha: Option<&Bound<'py, PyAny>>,
    parallel_min_pixels: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyArray3<u8>>> {
    let vmin_f = extract_f64_no_bool(vmin, "vmin")?;
    let vmax_f = extract_f64_no_bool(vmax, "vmax")?;
    let alpha_f = extract_opt_f64_no_bool(alpha, 1.0, "alpha")?;
    let cfg = build_raster_config(
        "nearest",
        true,
        None,
        None,
        None,
        None,
        None,
        parallel_min_pixels,
    )?;

    let val_buf = F64Buffer::extract(py, values)?;
    let shape = val_buf.shape().to_vec();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("values must be a 2D array (H, W)"));
    }
    let lut_contig = extract_rgba_lut(lut)?;
    let vals_slice = val_buf.as_slice();
    let rgba = maybe_detach(py, vals_slice.len(), || {
        rs_values_to_rgba(vals_slice, vmin_f, vmax_f, &lut_contig, alpha_f, &cfg)
    })
    .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, rgba)
        .reshape([shape[0], shape[1], 4])?
        .unbind())
}

#[pyfunction]
#[pyo3(signature = (nside, lon_deg, lat_deg, ordering="ring"))]
fn healpix_ang2pix<'py>(
    py: Python<'py>,
    nside: &Bound<'py, PyAny>,
    lon_deg: &Bound<'py, PyAny>,
    lat_deg: &Bound<'py, PyAny>,
    ordering: &str,
) -> PyResult<Py<PyArray1<i64>>> {
    let nside_u = parse_positive_usize(nside, "nside")? as u64;
    let ord = HealpixOrdering::from_name(ordering).map_err(to_py_err)?;
    let lon_buf = F64Buffer::extract(py, lon_deg)?;
    let lat_buf = F64Buffer::extract(py, lat_deg)?;
    let n_lon = require_1d(&lon_buf, "lon_deg")?;
    let n_lat = require_1d(&lat_buf, "lat_deg")?;
    if n_lon != n_lat {
        return Err(PyValueError::new_err(
            "lon_deg and lat_deg must have the same length",
        ));
    }
    let lons = lon_buf.as_slice();
    let lats = lat_buf.as_slice();
    let mut out = Vec::with_capacity(lons.len());
    for (&lon, &lat) in lons.iter().zip(lats.iter()) {
        let pix = match ord {
            HealpixOrdering::Ring => ang2pix_ring(nside_u, lon, lat),
            HealpixOrdering::Nested => ang2pix_nest(nside_u, lon, lat),
        }
        .map_err(to_py_err)?;
        out.push(pix as i64);
    }
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
#[pyo3(signature = (nside, pix, ordering="ring"))]
fn healpix_pix2ang<'py>(
    py: Python<'py>,
    nside: &Bound<'py, PyAny>,
    pix: &Bound<'py, PyAny>,
    ordering: &str,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    let nside_u = parse_positive_usize(nside, "nside")? as u64;
    let ord = HealpixOrdering::from_name(ordering).map_err(to_py_err)?;
    let pix_buf = Isize1DBuffer::extract(py, pix, "pix must be a 1D integer array")?;
    let pix_slice = pix_buf.as_slice();
    let mut lons = Vec::with_capacity(pix_slice.len());
    let mut lats = Vec::with_capacity(pix_slice.len());
    for &p in pix_slice {
        if p < 0 {
            return Err(PyValueError::new_err("pix indices must be non-negative"));
        }
        let (lon, lat) = match ord {
            HealpixOrdering::Ring => pix2ang_ring(nside_u, p as u64),
            HealpixOrdering::Nested => pix2ang_nest(nside_u, p as u64),
        }
        .map_err(to_py_err)?;
        lons.push(lon);
        lats.push(lat);
    }
    Ok((
        PyArray1::from_vec(py, lons).unbind(),
        PyArray1::from_vec(py, lats).unbind(),
    ))
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "raster")?;
    sub.add_function(wrap_pyfunction!(rasterize_rectilinear, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rasterize_reduced_gg, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rasterize_healpix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_cell_edge_rgba, &sub)?)?;
    sub.add_function(wrap_pyfunction!(values_to_rgba, &sub)?)?;
    sub.add_function(wrap_pyfunction!(healpix_ang2pix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(healpix_pix2ang, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
