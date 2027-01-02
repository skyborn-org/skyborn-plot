//! PyO3 bindings for `skybornplot_core::repel`.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::repel::{repel_boxes as rs_repel_boxes, MoveMask, RepelConfig, RepelError};

use crate::{
    extract_f64_no_bool, extract_opt_f64_no_bool, extract_opt_u64_no_bool, maybe_detach,
    parse_opt_nonneg_usize, parse_opt_positive_usize, usize_vec_to_intp, validate_n2_shape,
    F64Buffer,
};

type RepelOutputs = (
    Py<PyArray2<f64>>,
    Py<PyArray3<f64>>,
    Py<PyArray1<isize>>,
    usize,
    usize,
    usize,
);

#[inline]
fn to_py_err(err: RepelError) -> PyErr {
    PyValueError::new_err(err.message)
}

fn extract_opt_bool(obj: Option<&Bound<'_, PyAny>>, default: bool, name: &str) -> PyResult<bool> {
    match obj {
        Some(v) if !v.is_none() => v
            .extract::<bool>()
            .map_err(|_| PyValueError::new_err(format!("{name} must be a bool"))),
        _ => Ok(default),
    }
}

fn extract_opt_move_mask(
    obj: Option<&Bound<'_, PyAny>>,
    default: MoveMask,
    name: &str,
) -> PyResult<MoveMask> {
    match obj {
        Some(v) if !v.is_none() => {
            let s = v
                .extract::<String>()
                .map_err(|_| PyValueError::new_err(format!("{name} must be a string")))?;
            MoveMask::parse(&s).map_err(to_py_err)
        }
        _ => Ok(default),
    }
}

fn validate_n4_shape(shape: &[usize], name: &str) -> PyResult<usize> {
    if shape.len() != 2 || shape[1] != 4 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (K, 4)"
        )));
    }
    Ok(shape[0])
}
#[pyfunction]
#[pyo3(signature = (
    anchors,
    box_sizes,
    viewport_x0,
    viewport_y0,
    viewport_x1,
    viewport_y1,
    obstacles=None,
    obstacle_boxes=None,
    max_iter=None,
    force_repel=None,
    force_pull=None,
    padding_px=None,
    point_padding_px=None,
    xlim_pad_px=None,
    ylim_pad_px=None,
    leader_min_dist_px=None,
    leader_inset_px=None,
    seed=None,
    init_offset_x_px=None,
    init_offset_y_px=None,
    overlap_push_gain=None,
    overlap_push_bias_px=None,
    max_step_px=None,
    spring_decay_frac=None,
    early_stop_min_iter=None,
    settle_eps_px=None,
    broadphase_threshold=None,
    fallback_rings=None,
    fallback_angles=None,
    fallback_min_radius_px=None,
    fallback_max_radius_px=None,
    momentum=None,
    bias_min_frac=None,
    stall_patience=None,
    ensure_inside_axes=None,
    move_text=None,
    move_static=None,
    move_explode=None,
    move_pull=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python keyword arguments for label repulsion"
)]
fn solve_repel_labels<'py>(
    py: Python<'py>,
    anchors: &Bound<'py, PyAny>,
    box_sizes: &Bound<'py, PyAny>,
    viewport_x0: &Bound<'py, PyAny>,
    viewport_y0: &Bound<'py, PyAny>,
    viewport_x1: &Bound<'py, PyAny>,
    viewport_y1: &Bound<'py, PyAny>,
    obstacles: Option<&Bound<'py, PyAny>>,
    obstacle_boxes: Option<&Bound<'py, PyAny>>,
    max_iter: Option<&Bound<'py, PyAny>>,
    force_repel: Option<&Bound<'py, PyAny>>,
    force_pull: Option<&Bound<'py, PyAny>>,
    padding_px: Option<&Bound<'py, PyAny>>,
    point_padding_px: Option<&Bound<'py, PyAny>>,
    xlim_pad_px: Option<&Bound<'py, PyAny>>,
    ylim_pad_px: Option<&Bound<'py, PyAny>>,
    leader_min_dist_px: Option<&Bound<'py, PyAny>>,
    leader_inset_px: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    init_offset_x_px: Option<&Bound<'py, PyAny>>,
    init_offset_y_px: Option<&Bound<'py, PyAny>>,
    overlap_push_gain: Option<&Bound<'py, PyAny>>,
    overlap_push_bias_px: Option<&Bound<'py, PyAny>>,
    max_step_px: Option<&Bound<'py, PyAny>>,
    spring_decay_frac: Option<&Bound<'py, PyAny>>,
    early_stop_min_iter: Option<&Bound<'py, PyAny>>,
    settle_eps_px: Option<&Bound<'py, PyAny>>,
    broadphase_threshold: Option<&Bound<'py, PyAny>>,
    fallback_rings: Option<&Bound<'py, PyAny>>,
    fallback_angles: Option<&Bound<'py, PyAny>>,
    fallback_min_radius_px: Option<&Bound<'py, PyAny>>,
    fallback_max_radius_px: Option<&Bound<'py, PyAny>>,
    momentum: Option<&Bound<'py, PyAny>>,
    bias_min_frac: Option<&Bound<'py, PyAny>>,
    stall_patience: Option<&Bound<'py, PyAny>>,
    ensure_inside_axes: Option<&Bound<'py, PyAny>>,
    move_text: Option<&Bound<'py, PyAny>>,
    move_static: Option<&Bound<'py, PyAny>>,
    move_explode: Option<&Bound<'py, PyAny>>,
    move_pull: Option<&Bound<'py, PyAny>>,
) -> PyResult<RepelOutputs> {
    let anchors_buf = F64Buffer::extract(py, anchors)?;
    let box_sizes_buf = F64Buffer::extract(py, box_sizes)?;
    let n_anchors = validate_n2_shape(anchors_buf.shape(), "anchors")?;
    let n_boxes = validate_n2_shape(box_sizes_buf.shape(), "box_sizes")?;
    if n_anchors != n_boxes {
        return Err(PyValueError::new_err(
            "anchors and box_sizes must have the same length N",
        ));
    }

    let obs_buf = match obstacles {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            validate_n2_shape(buf.shape(), "obstacles")?;
            Some(buf)
        }
        _ => None,
    };

    let obs_boxes_buf = match obstacle_boxes {
        Some(obj) if !obj.is_none() => {
            let buf = F64Buffer::extract(py, obj)?;
            validate_n4_shape(buf.shape(), "obstacle_boxes")?;
            Some(buf)
        }
        _ => None,
    };

    let vx0 = extract_f64_no_bool(viewport_x0, "viewport_x0")?;
    let vy0 = extract_f64_no_bool(viewport_y0, "viewport_y0")?;
    let vx1 = extract_f64_no_bool(viewport_x1, "viewport_x1")?;
    let vy1 = extract_f64_no_bool(viewport_y1, "viewport_y1")?;

    let defaults = RepelConfig::default();
    let config = RepelConfig {
        max_iter: parse_opt_nonneg_usize(max_iter, defaults.max_iter, "max_iter")?,
        force_repel: extract_opt_f64_no_bool(force_repel, defaults.force_repel, "force_repel")?,
        force_pull: extract_opt_f64_no_bool(force_pull, defaults.force_pull, "force_pull")?,
        padding_px: extract_opt_f64_no_bool(padding_px, defaults.padding_px, "padding_px")?,
        point_padding_px: extract_opt_f64_no_bool(
            point_padding_px,
            defaults.point_padding_px,
            "point_padding_px",
        )?,
        xlim_pad_px: extract_opt_f64_no_bool(xlim_pad_px, defaults.xlim_pad_px, "xlim_pad_px")?,
        ylim_pad_px: extract_opt_f64_no_bool(ylim_pad_px, defaults.ylim_pad_px, "ylim_pad_px")?,
        leader_min_dist_px: extract_opt_f64_no_bool(
            leader_min_dist_px,
            defaults.leader_min_dist_px,
            "leader_min_dist_px",
        )?,
        leader_inset_px: extract_opt_f64_no_bool(
            leader_inset_px,
            defaults.leader_inset_px,
            "leader_inset_px",
        )?,
        seed: extract_opt_u64_no_bool(seed, defaults.seed, "seed")?,
        init_offset_x_px: extract_opt_f64_no_bool(
            init_offset_x_px,
            defaults.init_offset_x_px,
            "init_offset_x_px",
        )?,
        init_offset_y_px: extract_opt_f64_no_bool(
            init_offset_y_px,
            defaults.init_offset_y_px,
            "init_offset_y_px",
        )?,
        overlap_push_gain: extract_opt_f64_no_bool(
            overlap_push_gain,
            defaults.overlap_push_gain,
            "overlap_push_gain",
        )?,
        overlap_push_bias_px: extract_opt_f64_no_bool(
            overlap_push_bias_px,
            defaults.overlap_push_bias_px,
            "overlap_push_bias_px",
        )?,
        max_step_px: extract_opt_f64_no_bool(max_step_px, defaults.max_step_px, "max_step_px")?,
        spring_decay_frac: extract_opt_f64_no_bool(
            spring_decay_frac,
            defaults.spring_decay_frac,
            "spring_decay_frac",
        )?,
        early_stop_min_iter: parse_opt_nonneg_usize(
            early_stop_min_iter,
            defaults.early_stop_min_iter,
            "early_stop_min_iter",
        )?,
        settle_eps_px: extract_opt_f64_no_bool(
            settle_eps_px,
            defaults.settle_eps_px,
            "settle_eps_px",
        )?,
        broadphase_threshold: parse_opt_positive_usize(
            broadphase_threshold,
            defaults.broadphase_threshold,
            "broadphase_threshold",
        )?,
        fallback_rings: parse_opt_nonneg_usize(
            fallback_rings,
            defaults.fallback_rings,
            "fallback_rings",
        )?,
        fallback_angles: parse_opt_nonneg_usize(
            fallback_angles,
            defaults.fallback_angles,
            "fallback_angles",
        )?,
        fallback_min_radius_px: extract_opt_f64_no_bool(
            fallback_min_radius_px,
            defaults.fallback_min_radius_px,
            "fallback_min_radius_px",
        )?,
        fallback_max_radius_px: extract_opt_f64_no_bool(
            fallback_max_radius_px,
            defaults.fallback_max_radius_px,
            "fallback_max_radius_px",
        )?,
        momentum: extract_opt_f64_no_bool(momentum, defaults.momentum, "momentum")?,
        bias_min_frac: extract_opt_f64_no_bool(
            bias_min_frac,
            defaults.bias_min_frac,
            "bias_min_frac",
        )?,
        stall_patience: parse_opt_nonneg_usize(
            stall_patience,
            defaults.stall_patience,
            "stall_patience",
        )?,
        ensure_inside_axes: extract_opt_bool(
            ensure_inside_axes,
            defaults.ensure_inside_axes,
            "ensure_inside_axes",
        )?,
        move_text: extract_opt_move_mask(move_text, defaults.move_text, "move_text")?,
        move_static: extract_opt_move_mask(move_static, defaults.move_static, "move_static")?,
        move_explode: extract_opt_move_mask(move_explode, defaults.move_explode, "move_explode")?,
        move_pull: extract_opt_move_mask(move_pull, defaults.move_pull, "move_pull")?,
    };
    config.validate().map_err(to_py_err)?;

    let anchors_slice = anchors_buf.as_slice();
    let boxes_slice = box_sizes_buf.as_slice();
    let obs_slice = obs_buf.as_ref().map_or(&[][..], |b| b.as_slice());
    let obs_boxes_slice = obs_boxes_buf.as_ref().map(|b| b.as_slice());
    let viewport = [vx0, vy0, vx1, vy1];
    let work_elems = n_anchors.saturating_mul(config.max_iter.max(1));

    let res = maybe_detach(py, work_elems, || {
        rs_repel_boxes(
            anchors_slice,
            boxes_slice,
            obs_slice,
            obs_boxes_slice,
            viewport,
            &config,
        )
    })
    .map_err(to_py_err)?;

    let positions_arr = PyArray1::from_vec(py, res.positions)
        .reshape([n_anchors, 2])?
        .unbind();
    let n_leaders = res.leader_indices.len();
    let segments_arr = PyArray1::from_vec(py, res.leader_segments)
        .reshape([n_leaders, 2, 2])?
        .unbind();
    let indices_arr = usize_vec_to_intp(py, res.leader_indices);

    Ok((
        positions_arr,
        segments_arr,
        indices_arr,
        res.overlaps,
        res.point_overlaps,
        res.iterations,
    ))
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "repel")?;
    sub.add_function(wrap_pyfunction!(solve_repel_labels, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
