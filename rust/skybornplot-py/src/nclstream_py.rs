//! PyO3 bindings for `skybornplot_core::ncl_stream`.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::ncl_stream::{
    build_streamline_arrow_geometry as rs_build_streamline_arrow_geometry,
    compute_rectilinear_display_cell_valid_with_config as rs_compute_rectilinear_display_cell_valid_with_config,
    expected_cell_nx as rs_expected_cell_nx,
    sample_rectilinear_field_array as rs_sample_rectilinear_field_array,
    trace_ncl_streamlines as rs_trace_ncl_streamlines, IntegrationDirection, InterpolationMode,
    NclStreamError, SeamDetectionConfig, StreamArrowStyle, StreamlineConfig,
};

use crate::{
    maybe_detach, parse_opt_nonneg_usize, parse_opt_positive_usize, usize_vec_to_intp,
    validate_points_shape, BoolBuffer, F64Buffer,
};

type StreamlineTraceArrays = (
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<isize>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<isize>>,
);

#[inline]
fn to_py_err(err: NclStreamError) -> PyErr {
    PyValueError::new_err(err.message)
}

type RectilinearDisplayInputs<'py> = (F64Buffer<'py>, F64Buffer<'py>, F64Buffer<'py>, usize, usize);

fn extract_rectilinear_display_inputs<'py>(
    py: Python<'py>,
    x_coords: &Bound<'py, PyAny>,
    y_coords: &Bound<'py, PyAny>,
    display_grid: &Bound<'py, PyAny>,
) -> PyResult<RectilinearDisplayInputs<'py>> {
    let x_buf = F64Buffer::extract(py, x_coords)?;
    let y_buf = F64Buffer::extract(py, y_coords)?;
    let disp_buf = F64Buffer::extract(py, display_grid)?;

    if x_buf.shape().len() != 1 || y_buf.shape().len() != 1 {
        return Err(PyValueError::new_err(
            "x_coords and y_coords must be 1D float64 arrays",
        ));
    }
    let disp_shape = disp_buf.shape();
    if disp_shape.len() != 3 || disp_shape[2] != 2 {
        return Err(PyValueError::new_err(
            "display_grid must have shape (ny, nx, 2)",
        ));
    }

    let ny = y_buf.shape()[0];
    let nx = x_buf.shape()[0];
    if nx < 2 || ny < 2 {
        return Err(PyValueError::new_err(
            "x_coords and y_coords must contain at least 2 coordinates",
        ));
    }
    if disp_shape[0] != ny || disp_shape[1] != nx {
        return Err(PyValueError::new_err("display_grid must match (ny, nx, 2)"));
    }

    Ok((x_buf, y_buf, disp_buf, ny, nx))
}

#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    x_coords,
    y_coords,
    display_grid,
    cell_valid,
    viewport_x0,
    viewport_y0,
    viewport_x1,
    viewport_y1,
    step_px,
    min_line_spacing_px,
    min_distance_px=0.0,
    min_arrow_spacing_px=0.0,
    arrow_length_px=8.0,
    line_start_stride=None,
    arrow_stride=None,
    min_step_factor=2.0,
    length_check_count=None,
    crossover_check_count=-99,
    interpolation="bessel",
    map_direction=true,
    geographic_cos_lat=false,
    cyclic_x=false,
    period_x=360.0,
    min_magnitude=None,
    max_magnitude=None,
    integration_direction="both",
    start_points=None,
    arrow_half_angle_rad=0.5,
    self_exclusion_boxes=None,
    self_exclusion_arc_factor=None,
    polar_lat_limit_deg=None,
    seed_spacing_factor=None,
    min_curve_length_factor=None,
    arrow_cross_sep_factor=None,
    min_arrow_sep_factor=None,
    min_duv_cutoff=None,
    max_steps_per_direction=None,
    inverse_max_iters=None,
    boundary_bisect_iters=None,
    max_step_jump_mult=None,
    subsample_ratio=None,
    newton_residual_sq_loose=None,
    newton_max_cell_step=None,
    swept_notch_ratio=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for streamline tracing"
)]
fn trace_ncl_streamlines<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    x_coords: &Bound<'py, PyAny>,
    y_coords: &Bound<'py, PyAny>,
    display_grid: &Bound<'py, PyAny>,
    cell_valid: &Bound<'py, PyAny>,
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    step_px: f64,
    min_line_spacing_px: f64,
    min_distance_px: f64,
    min_arrow_spacing_px: f64,
    arrow_length_px: f64,
    line_start_stride: Option<&Bound<'py, PyAny>>,
    arrow_stride: Option<&Bound<'py, PyAny>>,
    min_step_factor: f64,
    length_check_count: Option<&Bound<'py, PyAny>>,
    crossover_check_count: isize,
    interpolation: &str,
    map_direction: bool,
    geographic_cos_lat: bool,
    cyclic_x: bool,
    period_x: f64,
    min_magnitude: Option<f64>,
    max_magnitude: Option<f64>,
    integration_direction: &str,
    start_points: Option<&Bound<'py, PyAny>>,
    arrow_half_angle_rad: f64,
    self_exclusion_boxes: Option<&Bound<'py, PyAny>>,
    self_exclusion_arc_factor: Option<f64>,
    polar_lat_limit_deg: Option<f64>,
    seed_spacing_factor: Option<f64>,
    min_curve_length_factor: Option<f64>,
    arrow_cross_sep_factor: Option<f64>,
    min_arrow_sep_factor: Option<f64>,
    min_duv_cutoff: Option<f64>,
    max_steps_per_direction: Option<&Bound<'py, PyAny>>,
    inverse_max_iters: Option<&Bound<'py, PyAny>>,
    boundary_bisect_iters: Option<&Bound<'py, PyAny>>,
    max_step_jump_mult: Option<f64>,
    subsample_ratio: Option<f64>,
    newton_residual_sq_loose: Option<f64>,
    newton_max_cell_step: Option<f64>,
    swept_notch_ratio: Option<f64>,
) -> PyResult<StreamlineTraceArrays> {
    let defaults = StreamlineConfig::default();
    let config = StreamlineConfig {
        step_px,
        min_line_spacing_px,
        min_distance_px,
        min_arrow_spacing_px,
        arrow_length_px,
        arrow_half_angle_rad,
        line_start_stride: parse_opt_positive_usize(
            line_start_stride,
            defaults.line_start_stride,
            "line_start_stride",
        )?,
        arrow_stride: parse_opt_positive_usize(
            arrow_stride,
            defaults.arrow_stride,
            "arrow_stride",
        )?,
        min_step_factor,
        length_check_count: parse_opt_positive_usize(
            length_check_count,
            defaults.length_check_count,
            "length_check_count",
        )?,
        crossover_check_count,
        self_exclusion_boxes: parse_opt_nonneg_usize(
            self_exclusion_boxes,
            defaults.self_exclusion_boxes,
            "self_exclusion_boxes",
        )?,
        self_exclusion_arc_factor: self_exclusion_arc_factor
            .unwrap_or(defaults.self_exclusion_arc_factor),
        interpolation: InterpolationMode::parse(interpolation).map_err(to_py_err)?,
        map_direction,
        geographic_cos_lat,
        cyclic_x,
        period_x,
        min_magnitude,
        max_magnitude,
        integration_direction: IntegrationDirection::parse(integration_direction)
            .map_err(to_py_err)?,
        polar_lat_limit_deg: polar_lat_limit_deg.unwrap_or(defaults.polar_lat_limit_deg),
        seed_spacing_factor: seed_spacing_factor.unwrap_or(defaults.seed_spacing_factor),
        min_curve_length_factor: min_curve_length_factor
            .unwrap_or(defaults.min_curve_length_factor),
        arrow_cross_sep_factor: arrow_cross_sep_factor.unwrap_or(defaults.arrow_cross_sep_factor),
        min_arrow_sep_factor: min_arrow_sep_factor.unwrap_or(defaults.min_arrow_sep_factor),
        min_duv_cutoff: min_duv_cutoff.unwrap_or(defaults.min_duv_cutoff),
        max_steps_per_direction: parse_opt_positive_usize(
            max_steps_per_direction,
            defaults.max_steps_per_direction,
            "max_steps_per_direction",
        )?,
        inverse_max_iters: parse_opt_positive_usize(
            inverse_max_iters,
            defaults.inverse_max_iters,
            "inverse_max_iters",
        )?,
        boundary_bisect_iters: parse_opt_positive_usize(
            boundary_bisect_iters,
            defaults.boundary_bisect_iters,
            "boundary_bisect_iters",
        )?,
        max_step_jump_mult: max_step_jump_mult.unwrap_or(defaults.max_step_jump_mult),
        subsample_ratio: subsample_ratio.unwrap_or(defaults.subsample_ratio),
        newton_residual_sq_loose: newton_residual_sq_loose
            .unwrap_or(defaults.newton_residual_sq_loose),
        newton_max_cell_step: newton_max_cell_step.unwrap_or(defaults.newton_max_cell_step),
        swept_notch_ratio: swept_notch_ratio.unwrap_or(defaults.swept_notch_ratio),
    };
    config.validate().map_err(to_py_err)?;

    let u_buf = F64Buffer::extract(py, u)?;
    let v_buf = F64Buffer::extract(py, v)?;
    let (x_buf, y_buf, disp_buf, ny, nx) =
        extract_rectilinear_display_inputs(py, x_coords, y_coords, display_grid)?;
    let valid_buf = BoolBuffer::extract(py, cell_valid)?;

    if u_buf.shape().len() != 2 || v_buf.shape().len() != 2 {
        return Err(PyValueError::new_err("u and v must be 2D float64 arrays"));
    }
    if valid_buf.shape().len() != 2 {
        return Err(PyValueError::new_err(
            "cell_valid must be a 2D boolean array",
        ));
    }
    if u_buf.shape() != [ny, nx] || v_buf.shape() != [ny, nx] {
        return Err(PyValueError::new_err(
            "u and v must have shape (len(y_coords), len(x_coords))",
        ));
    }
    let expected_cell_nx = rs_expected_cell_nx(x_buf.as_slice(), cyclic_x, period_x);
    if valid_buf.shape() != [ny - 1, expected_cell_nx] {
        return Err(PyValueError::new_err(if expected_cell_nx == nx {
            "cell_valid must have shape (ny - 1, nx)"
        } else {
            "cell_valid must have shape (ny - 1, nx - 1)"
        }));
    }

    let sp_buf = match start_points {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            validate_points_shape(buf.shape())?;
            Some(buf)
        }
        _ => None,
    };

    let u_slice = u_buf.as_slice();
    let v_slice = v_buf.as_slice();
    let x_slice = x_buf.as_slice();
    let y_slice = y_buf.as_slice();
    let disp_slice = disp_buf.as_slice();
    let valid_slice = valid_buf.as_slice();
    let sp_slice = sp_buf.as_ref().map(F64Buffer::as_slice);

    let res = maybe_detach(py, ny.saturating_mul(nx), || {
        rs_trace_ncl_streamlines(
            u_slice,
            v_slice,
            x_slice,
            y_slice,
            disp_slice,
            valid_slice,
            viewport_x0,
            viewport_y0,
            viewport_x1,
            viewport_y1,
            sp_slice,
            config,
        )
    })
    .map_err(to_py_err)?;

    let n_pts = res.data_points.len() / 2;
    let n_arrows = res.arrow_curve_idx.len();
    let data_arr = PyArray1::from_vec(py, res.data_points)
        .reshape([n_pts, 2])?
        .unbind();
    let disp_arr = PyArray1::from_vec(py, res.display_points)
        .reshape([n_pts, 2])?
        .unbind();
    let offsets_arr = usize_vec_to_intp(py, res.curve_offsets);
    let arrow_disp_arr = PyArray1::from_vec(py, res.arrow_disp)
        .reshape([n_arrows, 4])?
        .unbind();
    let arrow_data_arr = PyArray1::from_vec(py, res.arrow_data)
        .reshape([n_arrows, 2])?
        .unbind();
    let arrow_idx_arr = usize_vec_to_intp(py, res.arrow_curve_idx);

    Ok((
        data_arr,
        disp_arr,
        offsets_arr,
        arrow_disp_arr,
        arrow_data_arr,
        arrow_idx_arr,
    ))
}

#[pyfunction]
#[pyo3(signature = (field, x_coords, y_coords, points, cyclic_x=false, period_x=360.0))]
fn sample_rectilinear_field_array<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    x_coords: &Bound<'py, PyAny>,
    y_coords: &Bound<'py, PyAny>,
    points: &Bound<'py, PyAny>,
    cyclic_x: bool,
    period_x: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let field_buf = F64Buffer::extract(py, field)?;
    let x_buf = F64Buffer::extract(py, x_coords)?;
    let y_buf = F64Buffer::extract(py, y_coords)?;
    let pts_buf = F64Buffer::extract(py, points)?;

    if field_buf.shape().len() != 2 {
        return Err(PyValueError::new_err("field must be a 2D float64 array"));
    }
    if x_buf.shape().len() != 1 || y_buf.shape().len() != 1 {
        return Err(PyValueError::new_err(
            "x_coords and y_coords must be 1D float64 arrays",
        ));
    }
    let ny = y_buf.shape()[0];
    let nx = x_buf.shape()[0];
    if field_buf.shape() != [ny, nx] {
        return Err(PyValueError::new_err(
            "field must have shape (len(y_coords), len(x_coords))",
        ));
    }
    let point_count = validate_points_shape(pts_buf.shape())?;

    let field_slice = field_buf.as_slice();
    let x_slice = x_buf.as_slice();
    let y_slice = y_buf.as_slice();
    let pts_slice = pts_buf.as_slice();

    let out = maybe_detach(py, point_count, || {
        rs_sample_rectilinear_field_array(
            field_slice,
            x_slice,
            y_slice,
            pts_slice,
            cyclic_x,
            period_x,
        )
    })
    .map_err(to_py_err)?;

    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
#[pyo3(signature = (arrow_disp, head_lengths_px, arrowstyle="->", arrow_half_angle_rad=0.5, swept_notch_ratio=None))]
fn build_streamline_arrow_geometry<'py>(
    py: Python<'py>,
    arrow_disp: &Bound<'py, PyAny>,
    head_lengths_px: &Bound<'py, PyAny>,
    arrowstyle: &str,
    arrow_half_angle_rad: f64,
    swept_notch_ratio: Option<f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    let style = StreamArrowStyle::parse(arrowstyle).map_err(to_py_err)?;
    let disp_buf = F64Buffer::extract(py, arrow_disp)?;
    let disp_shape = disp_buf.shape();
    if disp_shape.len() != 2 || disp_shape[1] != 4 {
        return Err(PyValueError::new_err("arrow_disp must have shape (A, 4)"));
    }
    let n_arrows = disp_shape[0];

    let lengths_buf = F64Buffer::extract(py, head_lengths_px)?;
    let lengths_shape = lengths_buf.shape();
    let broadcast_len: Vec<f64>;
    let lengths_slice: &[f64] = if lengths_shape.is_empty() {
        let scalar = lengths_buf.as_slice()[0];
        broadcast_len = vec![scalar; n_arrows];
        &broadcast_len
    } else if lengths_shape.len() == 1 && lengths_shape[0] == n_arrows {
        lengths_buf.as_slice()
    } else {
        return Err(PyValueError::new_err(
            "head_lengths_px must be a scalar or 1D array matching len(arrow_disp)",
        ));
    };

    let notch = swept_notch_ratio.unwrap_or(StreamlineConfig::default().swept_notch_ratio);
    let disp_slice = disp_buf.as_slice();
    let verts = maybe_detach(py, n_arrows, || {
        rs_build_streamline_arrow_geometry(
            disp_slice,
            lengths_slice,
            style,
            arrow_half_angle_rad,
            notch,
        )
    })
    .map_err(to_py_err)?;

    let v_per_arrow = style.vertices_per_arrow();
    Ok(PyArray1::from_vec(py, verts)
        .reshape([n_arrows, v_per_arrow, 2])?
        .unbind())
}

#[pyfunction]
#[pyo3(signature = (
    x_coords,
    y_coords,
    display_grid,
    cyclic_x=false,
    period_x=360.0,
    seam_ratio_limit=12.0,
    seam_viewport_frac=0.15
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python arguments for rectilinear display-cell validation"
)]
fn compute_rectilinear_display_cell_valid<'py>(
    py: Python<'py>,
    x_coords: &Bound<'py, PyAny>,
    y_coords: &Bound<'py, PyAny>,
    display_grid: &Bound<'py, PyAny>,
    cyclic_x: bool,
    period_x: f64,
    seam_ratio_limit: f64,
    seam_viewport_frac: f64,
) -> PyResult<Py<PyArray2<bool>>> {
    let config = SeamDetectionConfig {
        seam_ratio_limit,
        seam_viewport_frac,
    };
    config.validate().map_err(to_py_err)?;

    let (x_buf, y_buf, disp_buf, ny, nx) =
        extract_rectilinear_display_inputs(py, x_coords, y_coords, display_grid)?;

    let x_slice = x_buf.as_slice();
    let y_slice = y_buf.as_slice();
    let disp_slice = disp_buf.as_slice();
    let valid = maybe_detach(py, ny.saturating_mul(nx).saturating_mul(2), || {
        rs_compute_rectilinear_display_cell_valid_with_config(
            disp_slice, x_slice, y_slice, cyclic_x, period_x, config,
        )
    })
    .map_err(to_py_err)?;

    let cell_nx = rs_expected_cell_nx(x_slice, cyclic_x, period_x);
    let arr = PyArray1::from_vec(py, valid).reshape([ny - 1, cell_nx])?;
    Ok(arr.unbind())
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "nclstream")?;
    sub.add_function(wrap_pyfunction!(trace_ncl_streamlines, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_rectilinear_field_array, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_streamline_arrow_geometry, &sub)?)?;
    sub.add_function(wrap_pyfunction!(
        compute_rectilinear_display_cell_valid,
        &sub
    )?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
