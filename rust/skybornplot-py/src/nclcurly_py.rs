//! PyO3 bindings for `skybornplot_core::ncl_curly`.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::ncl_curly::{
    build_filled_arrow_polygons as rs_build_filled_arrow_polygons,
    build_open_arrow_segments as rs_build_open_arrow_segments,
    compute_display_cell_valid as rs_compute_display_cell_valid,
    filter_non_overlapping_curves as rs_filter_non_overlapping_curves,
    generate_cell_candidates as rs_generate_cell_candidates,
    generate_pattern_candidates as rs_generate_pattern_candidates,
    sample_display_grid as rs_sample_display_grid, sample_grid_field as rs_sample_grid_field,
    sample_grid_field_array as rs_sample_grid_field_array,
    thin_display_candidates_ordered as rs_thin_display_candidates_ordered,
    thin_display_candidates_with_aspect as rs_thin_display_candidates_with_aspect,
    thin_mapped_candidates as rs_thin_mapped_candidates,
    trace_ncl_direction_with_config as rs_trace_ncl_direction_with_config,
    trace_ncl_glyphs_batch_with_config as rs_trace_ncl_glyphs_batch_with_config,
    validate_display_curve_with_config as rs_validate_display_curve_with_config,
    CurveValidationConfig, HexBinConfig, NclCurlyError, PatternConfig, PatternMode, ThinMethod,
    TraceAnchor, TraceControlConfig, DEFAULT_THIN_SEED,
};

use crate::{
    extract_1d_usize_offsets, maybe_detach, require_n2_shape, usize_vec_to_intp, validate_n2_shape,
    validate_points_shape, BoolBuffer, F64Buffer,
};

type TraceGridBuffers<'py> = (
    F64Buffer<'py>,
    F64Buffer<'py>,
    F64Buffer<'py>,
    BoolBuffer<'py>,
    usize,
    usize,
);

fn extract_trace_grid_buffers<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    display_grid: &Bound<'py, PyAny>,
    cell_valid: &Bound<'py, PyAny>,
    allow_degenerate: bool,
    cyclic_x: bool,
) -> PyResult<Option<TraceGridBuffers<'py>>> {
    let u_buf = F64Buffer::extract(py, u)?;
    let v_buf = F64Buffer::extract(py, v)?;
    let disp_buf = F64Buffer::extract(py, display_grid)?;
    let valid_buf = BoolBuffer::extract(py, cell_valid)?;

    let u_shape = u_buf.shape();
    let v_shape = v_buf.shape();
    let disp_shape = disp_buf.shape();
    let valid_shape = valid_buf.shape();

    if u_shape.len() != 2 || v_shape.len() != 2 {
        return Err(PyValueError::new_err("u and v must be 2D float64 arrays"));
    }
    if disp_shape.len() != 3 || disp_shape[2] != 2 {
        return Err(PyValueError::new_err(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }
    if valid_shape.len() != 2 {
        return Err(PyValueError::new_err(
            "cell_valid must be a 2D boolean array",
        ));
    }

    let ny = u_shape[0];
    let nx = u_shape[1];
    if v_shape[0] != ny || v_shape[1] != nx {
        return Err(PyValueError::new_err("u and v must share the same shape"));
    }
    if disp_shape[0] != ny || disp_shape[1] != nx {
        return Err(PyValueError::new_err(
            "display_grid must match the u/v grid shape",
        ));
    }
    if ny < 2 || nx < 2 {
        return if allow_degenerate {
            Ok(None)
        } else {
            Err(PyValueError::new_err("grid must contain at least one cell"))
        };
    }
    let expected_cell_nx = if cyclic_x { nx } else { nx - 1 };
    if valid_shape[0] != ny - 1 || valid_shape[1] != expected_cell_nx {
        return Err(PyValueError::new_err(if cyclic_x {
            "cell_valid must have shape (ny-1, nx)"
        } else {
            "cell_valid must have shape (ny-1, nx-1)"
        }));
    }

    Ok(Some((u_buf, v_buf, disp_buf, valid_buf, ny, nx)))
}

#[inline]
fn to_py_err(err: NclCurlyError) -> PyErr {
    PyValueError::new_err(err.message)
}

#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    display_grid,
    cell_valid,
    x_origin,
    y_origin,
    dx,
    dy,
    start_x,
    start_y,
    max_length_px,
    direction_sign,
    step_px,
    speed_scale,
    viewport_x0,
    viewport_y0,
    viewport_x1,
    viewport_y1,
    max_steps=512,
    return_display=None,
    cyclic_x=false,
    min_speed_ratio=0.25,
    geographic_cos_lat=false,
    polar_lat_limit_deg=89.5
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for directional curve tracing"
)]
fn trace_ncl_direction<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    display_grid: &Bound<'py, PyAny>,
    cell_valid: &Bound<'py, PyAny>,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    start_x: f64,
    start_y: f64,
    max_length_px: f64,
    direction_sign: f64,
    step_px: f64,
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    max_steps: isize,
    return_display: Option<&Bound<'py, PyAny>>,
    cyclic_x: bool,
    min_speed_ratio: f64,
    geographic_cos_lat: bool,
    polar_lat_limit_deg: f64,
) -> PyResult<Py<PyAny>> {
    let config = TraceControlConfig {
        min_speed_ratio,
        cyclic_x,
        geographic_cos_lat,
        polar_lat_limit_deg,
        ..TraceControlConfig::default()
    };
    config.validate().map_err(to_py_err)?;
    if !step_px.is_finite() || step_px <= 0.0 {
        return Err(PyValueError::new_err("step_px must be finite and positive"));
    }

    let ret_display = match return_display {
        Some(obj) => obj.is_truthy()?,
        None => false,
    };

    let Some((u_buf, v_buf, disp_buf, valid_buf, ny, nx)) =
        extract_trace_grid_buffers(py, u, v, display_grid, cell_valid, true, cyclic_x)?
    else {
        return Ok(py.None());
    };

    let clamped_steps = max_steps.clamp(1, 4096) as usize;
    let u_slice = u_buf.as_slice();
    let v_slice = v_buf.as_slice();
    let disp_slice = disp_buf.as_slice();
    let valid_slice = valid_buf.as_slice();
    let res = maybe_detach(py, clamped_steps.saturating_mul(8), || {
        rs_trace_ncl_direction_with_config(
            u_slice,
            v_slice,
            disp_slice,
            valid_slice,
            ny,
            nx,
            x_origin,
            y_origin,
            dx,
            dy,
            start_x,
            start_y,
            max_length_px,
            direction_sign,
            step_px,
            speed_scale,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            clamped_steps,
            ret_display,
            config,
        )
    })
    .map_err(to_py_err)?;

    match res {
        None => Ok(py.None()),
        Some(traced) => {
            let npts = traced.curve.len() / 2;
            let curve_arr = PyArray1::from_vec(py, traced.curve)
                .reshape([npts, 2])?
                .into_any()
                .unbind();
            if ret_display {
                let disp_vec = traced.display_curve.unwrap_or_default();
                let disp_arr = PyArray1::from_vec(py, disp_vec)
                    .reshape([npts, 2])?
                    .into_any()
                    .unbind();
                Ok((curve_arr, disp_arr).into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(curve_arr)
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (field, x_origin, y_origin, dx, dy, x, y, cyclic_x=false))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python arguments for single-point grid field sampling"
)]
fn sample_grid_field<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    x: f64,
    y: f64,
    cyclic_x: bool,
) -> PyResult<Option<f64>> {
    let field_buf = F64Buffer::extract(py, field)?;
    let shape = field_buf.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("field must be a 2D float64 array"));
    }
    let ny = shape[0];
    let nx = shape[1];
    rs_sample_grid_field(
        field_buf.as_slice(),
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        x,
        y,
        cyclic_x,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (field, x_origin, y_origin, dx, dy, points, cyclic_x=false))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python arguments for batch grid field sampling"
)]
fn sample_grid_field_array<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    points: &Bound<'py, PyAny>,
    cyclic_x: bool,
) -> PyResult<Py<PyArray1<f64>>> {
    let field_buf = F64Buffer::extract(py, field)?;
    let f_shape = field_buf.shape();
    if f_shape.len() != 2 {
        return Err(PyValueError::new_err("field must be a 2D float64 array"));
    }
    let pts_buf = F64Buffer::extract(py, points)?;
    let n_pts = validate_points_shape(pts_buf.shape())?;

    let ny = f_shape[0];
    let nx = f_shape[1];
    let f_slice = field_buf.as_slice();
    let pts_slice = pts_buf.as_slice();

    let out = maybe_detach(py, n_pts * 2, || {
        rs_sample_grid_field_array(
            f_slice, ny, nx, x_origin, y_origin, dx, dy, pts_slice, cyclic_x,
        )
    })
    .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
#[pyo3(signature = (display_grid, cyclic_x=false))]
fn compute_display_cell_valid<'py>(
    py: Python<'py>,
    display_grid: &Bound<'py, PyAny>,
    cyclic_x: bool,
) -> PyResult<Py<PyArray2<bool>>> {
    let disp_buf = F64Buffer::extract(py, display_grid)?;
    let shape = disp_buf.shape();
    if shape.len() != 3 || shape[2] != 2 {
        return Err(PyValueError::new_err(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }
    let ny = shape[0];
    let nx = shape[1];
    if ny < 2 || nx < 2 {
        return Err(PyValueError::new_err(
            "display_grid must contain at least one cell",
        ));
    }
    let disp_slice = disp_buf.as_slice();
    let valid = maybe_detach(py, ny * nx * 2, || {
        rs_compute_display_cell_valid(disp_slice, ny, nx, cyclic_x)
    })
    .map_err(to_py_err)?;
    let cell_nx = if cyclic_x { nx } else { nx - 1 };
    let arr = PyArray1::from_vec(py, valid).reshape([ny - 1, cell_nx])?;
    Ok(arr.unbind())
}

#[pyfunction]
#[pyo3(signature = (display_grid, cell_valid, x_origin, y_origin, dx, dy, points, include_jacobian=None, cyclic_x=false))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python arguments for display-grid sampling"
)]
fn sample_display_grid<'py>(
    py: Python<'py>,
    display_grid: &Bound<'py, PyAny>,
    cell_valid: &Bound<'py, PyAny>,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    points: &Bound<'py, PyAny>,
    include_jacobian: Option<&Bound<'py, PyAny>>,
    cyclic_x: bool,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyAny>, Py<PyArray1<bool>>)> {
    let inc_jac = match include_jacobian {
        Some(obj) => obj.is_truthy()?,
        None => false,
    };

    let disp_buf = F64Buffer::extract(py, display_grid)?;
    let valid_buf = BoolBuffer::extract(py, cell_valid)?;
    let pts_buf = F64Buffer::extract(py, points)?;

    let disp_shape = disp_buf.shape();
    let valid_shape = valid_buf.shape();
    if disp_shape.len() != 3 || disp_shape[2] != 2 {
        return Err(PyValueError::new_err(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }
    if valid_shape.len() != 2 {
        return Err(PyValueError::new_err(
            "cell_valid must be a 2D boolean array",
        ));
    }
    let n_pts = validate_points_shape(pts_buf.shape())?;
    let ny = disp_shape[0];
    let nx = disp_shape[1];
    if ny == 0 || nx == 0 {
        return Err(PyValueError::new_err(
            "display_grid must have non-zero shape",
        ));
    }
    let expected_cell_nx = if cyclic_x { nx } else { nx - 1 };
    if valid_shape[0] != ny - 1 || valid_shape[1] != expected_cell_nx {
        return Err(PyValueError::new_err(if cyclic_x {
            "cell_valid must have shape (ny-1, nx)"
        } else {
            "cell_valid must have shape (ny-1, nx-1)"
        }));
    }

    let disp_slice = disp_buf.as_slice();
    let valid_slice = valid_buf.as_slice();
    let pts_slice = pts_buf.as_slice();

    let res = maybe_detach(py, n_pts * 4, || {
        rs_sample_display_grid(
            disp_slice,
            ny,
            nx,
            valid_slice,
            x_origin,
            y_origin,
            dx,
            dy,
            pts_slice,
            inc_jac,
            cyclic_x,
        )
    })
    .map_err(to_py_err)?;

    let out_pts = PyArray1::from_vec(py, res.display_points)
        .reshape([n_pts, 2])?
        .unbind();
    let out_jac = match res.jacobians {
        Some(jac) => PyArray1::from_vec(py, jac)
            .reshape([n_pts, 2, 2])?
            .into_any()
            .unbind(),
        None => py.None(),
    };
    let out_valid = PyArray1::from_vec(py, res.valid).unbind();
    Ok((out_pts, out_jac, out_valid))
}

#[pyfunction]
#[pyo3(signature = (mapped_points, spacing_frac))]
fn thin_mapped_candidates<'py>(
    py: Python<'py>,
    mapped_points: &Bound<'py, PyAny>,
    spacing_frac: f64,
) -> PyResult<Py<PyArray1<isize>>> {
    let pts_buf = F64Buffer::extract(py, mapped_points)?;
    validate_n2_shape(pts_buf.shape(), "mapped_points")?;
    let pts_slice = pts_buf.as_slice();
    let selected = maybe_detach(py, pts_slice.len(), || {
        rs_thin_mapped_candidates(pts_slice, spacing_frac)
    })
    .map_err(to_py_err)?;
    Ok(usize_vec_to_intp(py, selected))
}

#[pyfunction]
#[pyo3(signature = (display_points, viewport_x0, viewport_y0, viewport_width, viewport_height, spacing_frac, isotropic=true))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for candidate thinning"
)]
fn thin_display_candidates<'py>(
    py: Python<'py>,
    display_points: &Bound<'py, PyAny>,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
    isotropic: bool,
) -> PyResult<Py<PyArray1<isize>>> {
    let pts_buf = F64Buffer::extract(py, display_points)?;
    validate_n2_shape(pts_buf.shape(), "display_points")?;
    let pts_slice = pts_buf.as_slice();
    let selected = maybe_detach(py, pts_slice.len(), || {
        rs_thin_display_candidates_with_aspect(
            pts_slice,
            viewport_x0,
            viewport_y0,
            viewport_width,
            viewport_height,
            spacing_frac,
            isotropic,
        )
    })
    .map_err(to_py_err)?;
    Ok(usize_vec_to_intp(py, selected))
}

#[pyfunction]
#[pyo3(signature = (
    display_points,
    viewport_x0,
    viewport_y0,
    viewport_width,
    viewport_height,
    spacing_frac,
    method="greedy",
    priority=None,
    seed=None,
    isotropic=true,
    hexbin_cleanup_frac=0.5
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for ordered candidate thinning"
)]
fn thin_display_candidates_ordered<'py>(
    py: Python<'py>,
    display_points: &Bound<'py, PyAny>,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
    method: &str,
    priority: Option<&Bound<'py, PyAny>>,
    seed: Option<u64>,
    isotropic: bool,
    hexbin_cleanup_frac: f64,
) -> PyResult<Py<PyArray1<isize>>> {
    let parsed_method = ThinMethod::parse(method).map_err(to_py_err)?;
    let hexbin_config = HexBinConfig {
        cleanup_min_frac: hexbin_cleanup_frac,
    };
    hexbin_config.validate().map_err(to_py_err)?;

    let pts_buf = F64Buffer::extract(py, display_points)?;
    let n_pts = validate_n2_shape(pts_buf.shape(), "display_points")?;
    let prio_buf = match priority {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            if buf.shape().len() != 1 || buf.shape()[0] != n_pts {
                return Err(PyValueError::new_err(
                    "priority must be a 1D array matching display_points length",
                ));
            }
            Some(buf)
        }
        _ => None,
    };

    let pts_slice = pts_buf.as_slice();
    let prio_slice = prio_buf.as_ref().map(F64Buffer::as_slice);
    let resolved_seed = seed.unwrap_or(DEFAULT_THIN_SEED);
    let selected = maybe_detach(py, pts_slice.len(), || {
        rs_thin_display_candidates_ordered(
            pts_slice,
            viewport_x0,
            viewport_y0,
            viewport_width,
            viewport_height,
            spacing_frac,
            parsed_method,
            prio_slice,
            resolved_seed,
            isotropic,
            hexbin_config,
        )
    })
    .map_err(to_py_err)?;
    Ok(usize_vec_to_intp(py, selected))
}

#[pyfunction]
#[pyo3(signature = (
    corners,
    display_corners,
    viewport_x0,
    viewport_y0,
    viewport_width,
    viewport_height,
    spacing_frac,
    pattern="hex",
    angle=None,
    seed=None,
    poisson_attempts=None,
    max_candidates=None,
    seam_viewport_frac=None,
    seam_diag_ratio=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for pattern candidate generation"
)]
fn generate_pattern_candidates<'py>(
    py: Python<'py>,
    corners: &Bound<'py, PyAny>,
    display_corners: &Bound<'py, PyAny>,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    spacing_frac: f64,
    pattern: &str,
    angle: Option<f64>,
    seed: Option<u64>,
    poisson_attempts: Option<u32>,
    max_candidates: Option<usize>,
    seam_viewport_frac: Option<f64>,
    seam_diag_ratio: Option<f64>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<isize>>)> {
    let parsed_mode = PatternMode::parse(pattern).map_err(to_py_err)?;
    let defaults = PatternConfig::default();
    let config = PatternConfig {
        angle_deg: angle,
        seed: seed.unwrap_or(DEFAULT_THIN_SEED),
        poisson_attempts: poisson_attempts.unwrap_or(defaults.poisson_attempts),
        max_candidates: max_candidates.unwrap_or(defaults.max_candidates),
        seam_viewport_frac: seam_viewport_frac.unwrap_or(defaults.seam_viewport_frac),
        seam_diag_ratio: seam_diag_ratio.unwrap_or(defaults.seam_diag_ratio),
    };
    config.validate().map_err(to_py_err)?;

    let corners_buf = F64Buffer::extract(py, corners)?;
    let disp_buf = F64Buffer::extract(py, display_corners)?;
    let c_shape = corners_buf.shape();
    let d_shape = disp_buf.shape();
    if c_shape.len() != 3 || c_shape[1] != 4 || c_shape[2] != 2 {
        return Err(PyValueError::new_err("corners must have shape (N, 4, 2)"));
    }
    if d_shape.len() != 3 || d_shape[1] != 4 || d_shape[2] != 2 || d_shape[0] != c_shape[0] {
        return Err(PyValueError::new_err(
            "display_corners must have shape (N, 4, 2) matching corners",
        ));
    }

    let c_slice = corners_buf.as_slice();
    let d_slice = disp_buf.as_slice();
    let res = maybe_detach(py, c_shape[0].saturating_mul(8), || {
        rs_generate_pattern_candidates(
            c_slice,
            d_slice,
            viewport_x0,
            viewport_y0,
            viewport_width,
            viewport_height,
            spacing_frac,
            parsed_mode,
            config,
        )
    })
    .map_err(to_py_err)?;

    let out_count = res.source_positions.len();
    let out_pts = PyArray1::from_vec(py, res.candidate_points)
        .reshape([out_count, 2])?
        .unbind();
    let out_pos = usize_vec_to_intp(py, res.source_positions);
    Ok((out_pts, out_pos))
}

#[pyfunction]
#[pyo3(signature = (
    display_points,
    curve_offsets,
    viewport_x0,
    viewport_y0,
    viewport_width,
    viewport_height,
    min_clearance_frac
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python arguments for curve overlap filtering"
)]
fn filter_non_overlapping_curves<'py>(
    py: Python<'py>,
    display_points: &Bound<'py, PyAny>,
    curve_offsets: &Bound<'py, PyAny>,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_width: f64,
    viewport_height: f64,
    min_clearance_frac: f64,
) -> PyResult<Py<PyArray1<isize>>> {
    let pts_buf = F64Buffer::extract(py, display_points)?;
    require_n2_shape(pts_buf.shape(), "display_points must have shape (M, 2)")?;
    let offsets = extract_1d_usize_offsets(
        py,
        curve_offsets,
        "curve_offsets must be a 1D array",
        "curve_offsets must be monotonic and stay within display_points",
    )?;
    let pts_slice = pts_buf.as_slice();
    let selected = maybe_detach(py, pts_slice.len(), || {
        rs_filter_non_overlapping_curves(
            pts_slice,
            &offsets,
            viewport_x0,
            viewport_y0,
            viewport_width,
            viewport_height,
            min_clearance_frac,
        )
    })
    .map_err(to_py_err)?;
    Ok(usize_vec_to_intp(py, selected))
}

#[pyfunction]
#[pyo3(signature = (corners, mapped_corners, source_points, spacing_frac))]
fn generate_cell_candidates<'py>(
    py: Python<'py>,
    corners: &Bound<'py, PyAny>,
    mapped_corners: &Bound<'py, PyAny>,
    source_points: &Bound<'py, PyAny>,
    spacing_frac: f64,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<isize>>)> {
    let corners_buf = F64Buffer::extract(py, corners)?;
    let mapped_buf = F64Buffer::extract(py, mapped_corners)?;
    let source_buf = F64Buffer::extract(py, source_points)?;

    let c_shape = corners_buf.shape();
    let m_shape = mapped_buf.shape();

    if c_shape.len() != 3 || c_shape[1] != 4 || c_shape[2] != 2 {
        return Err(PyValueError::new_err("corners must have shape (N, 4, 2)"));
    }
    if m_shape.len() != 3 || m_shape[1] != 4 || m_shape[2] != 2 {
        return Err(PyValueError::new_err(
            "mapped_corners must have shape (N, 4, 2)",
        ));
    }
    let n_source = validate_n2_shape(source_buf.shape(), "source_points")?;
    let n_cells = c_shape[0];
    if m_shape[0] != n_cells || n_source != n_cells {
        return Err(PyValueError::new_err(
            "corners, mapped_corners, and source_points must share N",
        ));
    }

    let c_slice = corners_buf.as_slice();
    let m_slice = mapped_buf.as_slice();
    let s_slice = source_buf.as_slice();
    let res = maybe_detach(py, n_cells * 8, || {
        rs_generate_cell_candidates(c_slice, m_slice, s_slice, spacing_frac)
    })
    .map_err(to_py_err)?;

    let out_count = res.source_positions.len();
    let out_pts = PyArray1::from_vec(py, res.candidate_points)
        .reshape([out_count, 2])?
        .unbind();
    let out_pos = usize_vec_to_intp(py, res.source_positions);
    Ok((out_pts, out_pos))
}

#[pyfunction]
#[pyo3(signature = (
    display_curve,
    viewport_width=0.0,
    viewport_height=0.0,
    max_step_turn=36.0,
    max_total_turn=95.0,
    max_inflection_total_turn=45.0,
    max_inflection_minor_turn=10.0,
    max_tortuosity=1.18
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python arguments for display curve validation"
)]
fn validate_display_curve<'py>(
    py: Python<'py>,
    display_curve: &Bound<'py, PyAny>,
    viewport_width: f64,
    viewport_height: f64,
    max_step_turn: f64,
    max_total_turn: f64,
    max_inflection_total_turn: f64,
    max_inflection_minor_turn: f64,
    max_tortuosity: f64,
) -> PyResult<bool> {
    let config = CurveValidationConfig {
        max_step_turn_deg: max_step_turn,
        max_total_turn_deg: max_total_turn,
        max_inflection_total_turn_deg: max_inflection_total_turn,
        max_inflection_minor_turn_deg: max_inflection_minor_turn,
        max_tortuosity,
    };
    config.validate().map_err(to_py_err)?;
    let curve_buf = F64Buffer::extract(py, display_curve)?;
    validate_n2_shape(curve_buf.shape(), "display_curve")?;
    rs_validate_display_curve_with_config(
        curve_buf.as_slice(),
        viewport_width,
        viewport_height,
        config,
    )
    .map_err(to_py_err)
}

fn validate_arrow_batch_inputs<'py>(
    py: Python<'py>,
    display_points: &Bound<'py, PyAny>,
    curve_offsets: &Bound<'py, PyAny>,
    head_lengths_px: &Bound<'py, PyAny>,
    head_widths_px: &Bound<'py, PyAny>,
) -> PyResult<(F64Buffer<'py>, Vec<usize>, F64Buffer<'py>, F64Buffer<'py>)> {
    let pts_buf = F64Buffer::extract(py, display_points)?;
    require_n2_shape(pts_buf.shape(), "display_points must have shape (M, 2)")?;
    let offsets = extract_1d_usize_offsets(
        py,
        curve_offsets,
        "curve_offsets must be a 1D array",
        "curve_offsets must be monotonic and stay within display_points",
    )?;
    let lengths_buf = F64Buffer::extract(py, head_lengths_px)?;
    let widths_buf = F64Buffer::extract(py, head_widths_px)?;
    if lengths_buf.shape().len() != 1 || widths_buf.shape().len() != 1 {
        return Err(PyValueError::new_err(
            "head_lengths_px and head_widths_px must be 1D arrays",
        ));
    }
    if lengths_buf.shape()[0] != widths_buf.shape()[0] {
        return Err(PyValueError::new_err(
            "head_lengths_px and head_widths_px must have the same length",
        ));
    }
    if offsets.len() != lengths_buf.shape()[0] + 1 {
        return Err(PyValueError::new_err(
            "curve_offsets must have length len(head_lengths_px) + 1",
        ));
    }
    Ok((pts_buf, offsets, lengths_buf, widths_buf))
}

#[pyfunction]
#[pyo3(signature = (display_points, curve_offsets, head_lengths_px, head_widths_px))]
fn build_open_arrow_segments<'py>(
    py: Python<'py>,
    display_points: &Bound<'py, PyAny>,
    curve_offsets: &Bound<'py, PyAny>,
    head_lengths_px: &Bound<'py, PyAny>,
    head_widths_px: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray1<isize>>)> {
    let (pts_buf, offsets, lengths_buf, widths_buf) = validate_arrow_batch_inputs(
        py,
        display_points,
        curve_offsets,
        head_lengths_px,
        head_widths_px,
    )?;
    let pts_slice = pts_buf.as_slice();
    let l_slice = lengths_buf.as_slice();
    let w_slice = widths_buf.as_slice();

    let res = maybe_detach(py, pts_slice.len(), || {
        rs_build_open_arrow_segments(pts_slice, &offsets, l_slice, w_slice)
    })
    .map_err(to_py_err)?;

    let out_count = res.source_positions.len();
    let verts = PyArray1::from_vec(py, res.vertices)
        .reshape([out_count, 3, 2])?
        .unbind();
    let pos = usize_vec_to_intp(py, res.source_positions);
    Ok((verts, pos))
}

#[pyfunction]
#[pyo3(signature = (display_points, curve_offsets, head_lengths_px, head_widths_px))]
fn build_filled_arrow_polygons<'py>(
    py: Python<'py>,
    display_points: &Bound<'py, PyAny>,
    curve_offsets: &Bound<'py, PyAny>,
    head_lengths_px: &Bound<'py, PyAny>,
    head_widths_px: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray1<isize>>)> {
    let (pts_buf, offsets, lengths_buf, widths_buf) = validate_arrow_batch_inputs(
        py,
        display_points,
        curve_offsets,
        head_lengths_px,
        head_widths_px,
    )?;
    let pts_slice = pts_buf.as_slice();
    let l_slice = lengths_buf.as_slice();
    let w_slice = widths_buf.as_slice();

    let res = maybe_detach(py, pts_slice.len(), || {
        rs_build_filled_arrow_polygons(pts_slice, &offsets, l_slice, w_slice)
    })
    .map_err(to_py_err)?;

    let out_count = res.source_positions.len();
    let verts = PyArray1::from_vec(py, res.vertices)
        .reshape([out_count, 3, 2])?
        .unbind();
    let pos = usize_vec_to_intp(py, res.source_positions);
    Ok((verts, pos))
}

#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    display_grid,
    cell_valid,
    x_origin,
    y_origin,
    dx,
    dy,
    centers,
    target_lengths_px,
    anchor,
    step_px,
    speed_scale,
    viewport_x0,
    viewport_y0,
    viewport_x1,
    viewport_y1,
    cyclic_x=false,
    min_speed_ratio=0.25,
    max_step_turn=36.0,
    max_total_turn=95.0,
    max_inflection_total_turn=45.0,
    max_inflection_minor_turn=10.0,
    max_tortuosity=1.18,
    geographic_cos_lat=false,
    polar_lat_limit_deg=89.5
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for batch glyph tracing"
)]
fn trace_ncl_glyphs_batch<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    display_grid: &Bound<'py, PyAny>,
    cell_valid: &Bound<'py, PyAny>,
    x_origin: f64,
    y_origin: f64,
    dx: f64,
    dy: f64,
    centers: &Bound<'py, PyAny>,
    target_lengths_px: &Bound<'py, PyAny>,
    anchor: &str,
    step_px: f64,
    speed_scale: f64,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    cyclic_x: bool,
    min_speed_ratio: f64,
    max_step_turn: f64,
    max_total_turn: f64,
    max_inflection_total_turn: f64,
    max_inflection_minor_turn: f64,
    max_tortuosity: f64,
    geographic_cos_lat: bool,
    polar_lat_limit_deg: f64,
) -> PyResult<(
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<isize>>,
    Py<PyArray1<isize>>,
    usize,
)> {
    let config = TraceControlConfig {
        min_speed_ratio,
        cyclic_x,
        geographic_cos_lat,
        polar_lat_limit_deg,
        validation: CurveValidationConfig {
            max_step_turn_deg: max_step_turn,
            max_total_turn_deg: max_total_turn,
            max_inflection_total_turn_deg: max_inflection_total_turn,
            max_inflection_minor_turn_deg: max_inflection_minor_turn,
            max_tortuosity,
        },
        ..TraceControlConfig::default()
    };
    config.validate().map_err(to_py_err)?;
    if !step_px.is_finite() || step_px <= 0.0 {
        return Err(PyValueError::new_err("step_px must be finite and positive"));
    }
    let parsed_anchor = TraceAnchor::parse(anchor).map_err(to_py_err)?;

    let grid_bufs = extract_trace_grid_buffers(py, u, v, display_grid, cell_valid, true, cyclic_x)?;
    let centers_buf = F64Buffer::extract(py, centers)?;
    let lengths_buf = F64Buffer::extract(py, target_lengths_px)?;

    let n_centers = require_n2_shape(centers_buf.shape(), "centers must have shape (M, 2)")?;
    let l_shape = lengths_buf.shape();
    if l_shape.len() != 1 || l_shape[0] != n_centers {
        return Err(PyValueError::new_err(
            "target_lengths_px must have the same length as centers",
        ));
    }

    let Some((u_buf, v_buf, disp_buf, valid_buf, ny, nx)) = grid_bufs else {
        let data_arr = PyArray1::from_vec(py, Vec::<f64>::new())
            .reshape([0, 2])?
            .unbind();
        let disp_arr = PyArray1::from_vec(py, Vec::<f64>::new())
            .reshape([0, 2])?
            .unbind();
        let offsets_arr = usize_vec_to_intp(py, vec![0]);
        let valid_idx_arr = usize_vec_to_intp(py, Vec::new());
        return Ok((data_arr, disp_arr, offsets_arr, valid_idx_arr, 0));
    };

    let u_slice = u_buf.as_slice();
    let v_slice = v_buf.as_slice();
    let disp_slice = disp_buf.as_slice();
    let valid_slice = valid_buf.as_slice();
    let c_slice = centers_buf.as_slice();
    let l_slice = lengths_buf.as_slice();

    let res = maybe_detach(py, n_centers.saturating_mul(512), || {
        rs_trace_ncl_glyphs_batch_with_config(
            u_slice,
            v_slice,
            disp_slice,
            valid_slice,
            ny,
            nx,
            x_origin,
            y_origin,
            dx,
            dy,
            c_slice,
            l_slice,
            parsed_anchor,
            step_px,
            speed_scale,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            config,
        )
    })
    .map_err(to_py_err)?;

    let total_pts = res.data_points.len() / 2;
    let data_arr = PyArray1::from_vec(py, res.data_points)
        .reshape([total_pts, 2])?
        .unbind();
    let disp_arr = PyArray1::from_vec(py, res.display_points)
        .reshape([total_pts, 2])?
        .unbind();
    let offsets_arr = usize_vec_to_intp(py, res.curve_offsets);
    let valid_idx_arr = usize_vec_to_intp(py, res.valid_indices);

    Ok((
        data_arr,
        disp_arr,
        offsets_arr,
        valid_idx_arr,
        res.truncated_count,
    ))
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "nclcurly")?;
    sub.add_function(wrap_pyfunction!(trace_ncl_direction, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_grid_field, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_grid_field_array, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_display_cell_valid, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_display_grid, &sub)?)?;
    sub.add_function(wrap_pyfunction!(thin_mapped_candidates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(thin_display_candidates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(thin_display_candidates_ordered, &sub)?)?;
    sub.add_function(wrap_pyfunction!(filter_non_overlapping_curves, &sub)?)?;
    sub.add_function(wrap_pyfunction!(generate_cell_candidates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(generate_pattern_candidates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(validate_display_curve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_open_arrow_segments, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_filled_arrow_polygons, &sub)?)?;
    sub.add_function(wrap_pyfunction!(trace_ncl_glyphs_batch, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
