//! PyO3 bindings for `skybornplot_core::contour_arrows`.

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use skybornplot_core::contour_arrows::{
    build_contour_arrows_batch as rs_build_contour_arrows_batch,
    build_filled_arrow_triangles as rs_build_filled_arrow_triangles,
    build_line_arrow_segments as rs_build_line_arrow_segments,
    local_straightness_score as rs_local_straightness_score,
    local_tangent_at_distance as rs_local_tangent_at_distance,
    point_at_distance as rs_point_at_distance,
    select_arrow_end_distances as rs_select_arrow_end_distances,
    select_contour_label_anchors_batch as rs_select_contour_label_anchors_batch,
    stitch_display_contour_subpaths as rs_stitch_display_contour_subpaths, ArrowHeadBatch,
    ContourArrowLengthSpec, ContourArrowStyle,
};

use crate::{
    extract_1d_usize_offsets, maybe_detach, usize_vec_to_intp, BoolBuffer, F64Buffer, I81DBuffer,
    Isize1DBuffer,
};

enum StrictVertices<'py> {
    Borrowed(PyReadonlyArray2<'py, f64>, usize),
    Owned(Vec<f64>, usize),
}

impl<'py> StrictVertices<'py> {
    fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let untyped = obj
            .cast::<PyUntypedArray>()
            .map_err(|_| PyTypeError::new_err("vertices must be a numpy.ndarray"))?;
        let shape = untyped.shape();
        if shape.len() != 2 || shape[1] != 2 {
            return Err(PyValueError::new_err("vertices must be (N, 2) array"));
        }
        if !untyped.dtype().is_equiv_to(&numpy::dtype::<f64>(py)) {
            return Err(PyTypeError::new_err(
                "vertices must be float64 (np.float64) array",
            ));
        }
        let nverts = shape[0];
        if crate::is_masked_array(py, obj)? {
            let arr_obj = crate::masked_to_f64_ndarray(py, obj)?;
            let arr2 = arr_obj.extract::<PyReadonlyArray2<'py, f64>>()?;
            let vec = crate::readonly_array_to_contig_vec(&arr2);
            return Ok(Self::Owned(vec, nverts));
        }
        let arr2 = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
        if arr2.is_c_contiguous() && arr2.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr2, nverts));
        }
        let contig = arr2.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        Ok(Self::Owned(vec, nverts))
    }

    #[inline]
    fn nverts(&self) -> usize {
        match self {
            Self::Borrowed(_, n) | Self::Owned(_, n) => *n,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(arr, _) => arr.as_slice().unwrap_or(&[]),
            Self::Owned(vec, _) => vec.as_slice(),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (vertices, distance))]
fn point_at_distance<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    distance: f64,
) -> PyResult<Py<PyAny>> {
    let verts = StrictVertices::extract(py, vertices)?;
    let nverts = verts.nverts();
    let slice = verts.as_slice();
    let out = maybe_detach(py, nverts * 2, || {
        rs_point_at_distance(slice, nverts, distance)
    });
    match out {
        Some(pt) => Ok(PyArray1::from_slice(py, &pt).into_any().unbind()),
        None => Ok(py.None()),
    }
}

#[pyfunction]
#[pyo3(signature = (vertices, distance, total_length, probe))]
fn local_tangent_at_distance<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    distance: f64,
    total_length: f64,
    probe: f64,
) -> PyResult<Py<PyAny>> {
    let verts = StrictVertices::extract(py, vertices)?;
    let nverts = verts.nverts();
    let slice = verts.as_slice();
    let out = maybe_detach(py, nverts * 2, || {
        rs_local_tangent_at_distance(slice, nverts, distance, total_length, probe)
    });
    match out {
        Some(vec2) => Ok(PyArray1::from_slice(py, &vec2).into_any().unbind()),
        None => Ok(py.None()),
    }
}

#[pyfunction]
#[pyo3(signature = (vertices, distance, arrow_length))]
fn local_straightness_score<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    distance: f64,
    arrow_length: f64,
) -> PyResult<f64> {
    let verts = StrictVertices::extract(py, vertices)?;
    let nverts = verts.nverts();
    let slice = verts.as_slice();
    Ok(maybe_detach(py, nverts * 2, || {
        rs_local_straightness_score(slice, nverts, distance, arrow_length)
    }))
}

#[pyfunction]
#[pyo3(signature = (vertices, total_length, arrow_count, arrow_length, min_spacing_override=None))]
fn select_arrow_end_distances<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    total_length: f64,
    arrow_count: isize,
    arrow_length: f64,
    min_spacing_override: Option<f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let verts = StrictVertices::extract(py, vertices)?;
    if arrow_count < 0 {
        return Err(PyValueError::new_err("arrow_count must be non-negative"));
    }
    let count = arrow_count as usize;
    let nverts = verts.nverts();
    let slice = verts.as_slice();
    let work = nverts.saturating_mul(2).max(count.saturating_mul(28));
    let selected = maybe_detach(py, work, || {
        rs_select_arrow_end_distances(
            slice,
            nverts,
            total_length,
            count,
            arrow_length,
            min_spacing_override,
        )
    });
    Ok(PyArray1::from_vec(py, selected).unbind())
}

fn package_arrow_batch<'py>(
    py: Python<'py>,
    batch: ArrowHeadBatch,
    filled: bool,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    let count = batch.count;
    let heads = if filled {
        PyArray1::from_vec(py, batch.heads)
            .reshape([count, 3, 2])?
            .unbind()
    } else {
        PyArray1::from_vec(py, batch.heads)
            .reshape([count * 2, 2, 2])?
            .unbind()
    };
    let meta = PyArray1::from_vec(py, batch.meta)
        .reshape([count, 2, 2])?
        .unbind();
    Ok((heads, meta))
}

fn dispatch_arrow_batch<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    total_length: f64,
    arrow_count: isize,
    arrow_length: f64,
    arrow_size: f64,
    min_spacing_override: Option<f64>,
    filled: bool,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    let verts = F64Buffer::extract(py, vertices)?;
    let shape = verts.shape();
    if shape.len() != 2 || shape[1] != 2 {
        return Err(PyValueError::new_err(
            "vertices must be a 2D array with shape (n, 2)",
        ));
    }
    if arrow_count < 1 {
        return package_arrow_batch(py, ArrowHeadBatch::default(), filled);
    }
    let nverts = shape[0];
    let count = arrow_count as usize;
    let slice = verts.as_slice();
    let work = nverts.saturating_mul(2).max(count.saturating_mul(28));
    let batch = maybe_detach(py, work, || {
        if filled {
            rs_build_filled_arrow_triangles(
                slice,
                nverts,
                total_length,
                count,
                arrow_length,
                arrow_size,
                min_spacing_override,
            )
        } else {
            rs_build_line_arrow_segments(
                slice,
                nverts,
                total_length,
                count,
                arrow_length,
                arrow_size,
                min_spacing_override,
            )
        }
    });
    package_arrow_batch(py, batch, filled)
}

#[pyfunction]
#[pyo3(signature = (vertices, total_length, arrow_count, arrow_length, arrow_size, min_spacing_override=None))]
fn build_filled_arrow_triangles<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    total_length: f64,
    arrow_count: isize,
    arrow_length: f64,
    arrow_size: f64,
    min_spacing_override: Option<f64>,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    dispatch_arrow_batch(
        py,
        vertices,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        min_spacing_override,
        true,
    )
}

#[pyfunction]
#[pyo3(signature = (vertices, total_length, arrow_count, arrow_length, arrow_size, min_spacing_override=None))]
fn build_line_arrow_segments<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    total_length: f64,
    arrow_count: isize,
    arrow_length: f64,
    arrow_size: f64,
    min_spacing_override: Option<f64>,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    dispatch_arrow_batch(
        py,
        vertices,
        total_length,
        arrow_count,
        arrow_length,
        arrow_size,
        min_spacing_override,
        false,
    )
}

#[pyfunction]
#[pyo3(signature = (
    vertices,
    poly_offsets,
    segment_ids,
    group_ids,
    raw_closed_flags,
    orient_modes,
    tol_px=1e-2,
    min_length_px=0.5
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn stitch_display_contour_subpaths<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    poly_offsets: &Bound<'py, PyAny>,
    segment_ids: &Bound<'py, PyAny>,
    group_ids: &Bound<'py, PyAny>,
    raw_closed_flags: &Bound<'py, PyAny>,
    orient_modes: &Bound<'py, PyAny>,
    tol_px: f64,
    min_length_px: f64,
) -> PyResult<(
    Py<PyArray2<f64>>,
    Py<PyArray1<isize>>,
    Py<PyArray1<isize>>,
    Py<PyArray1<bool>>,
    Py<PyArray1<bool>>,
    Py<PyArray1<f64>>,
)> {
    let verts_buf = F64Buffer::extract(py, vertices)?;
    let v_shape = verts_buf.shape();
    if v_shape.len() != 2 || v_shape[1] != 2 {
        return Err(PyValueError::new_err(
            "vertices must be a 2D array with shape (M, 2)",
        ));
    }
    let offsets = extract_1d_usize_offsets(
        py,
        poly_offsets,
        "poly_offsets must be a 1D array",
        "poly_offsets must be monotonic and stay within vertices",
    )?;
    if offsets.is_empty() {
        return Err(PyValueError::new_err(
            "poly_offsets must contain at least one element",
        ));
    }
    let n_polys = offsets.len() - 1;
    let seg_ids_buf = Isize1DBuffer::extract(py, segment_ids, "segment_ids must be a 1D array")?;
    let grp_ids_buf = Isize1DBuffer::extract(py, group_ids, "group_ids must be a 1D array")?;
    let raw_closed_buf = BoolBuffer::extract(py, raw_closed_flags)?;
    if raw_closed_buf.shape().len() != 1 || raw_closed_buf.shape()[0] != n_polys {
        return Err(PyValueError::new_err(
            "raw_closed_flags must be a 1D boolean array matching poly_offsets",
        ));
    }
    let orient_buf = I81DBuffer::extract(py, orient_modes, "orient_modes must be a 1D array")?;
    if seg_ids_buf.as_slice().len() != n_polys
        || grp_ids_buf.as_slice().len() != n_polys
        || orient_buf.as_slice().len() != n_polys
    {
        return Err(PyValueError::new_err(
            "segment_ids, group_ids, raw_closed_flags, and orient_modes must have length len(poly_offsets) - 1",
        ));
    }

    let v_slice = verts_buf.as_slice();
    let seg_slice = seg_ids_buf.as_slice();
    let grp_slice = grp_ids_buf.as_slice();
    let rc_slice = raw_closed_buf.as_slice();
    let orient_slice = orient_buf.as_slice();

    let work = v_slice.len().max(n_polys.saturating_mul(8));
    let res = maybe_detach(py, work, || {
        rs_stitch_display_contour_subpaths(
            v_slice,
            &offsets,
            seg_slice,
            grp_slice,
            rc_slice,
            orient_slice,
            tol_px,
            min_length_px,
        )
    })
    .map_err(PyValueError::new_err)?;

    let out_nverts = res.vertices.len() / 2;
    let out_verts = PyArray1::from_vec(py, res.vertices)
        .reshape([out_nverts, 2])?
        .unbind();
    let out_offsets = usize_vec_to_intp(py, res.offsets);
    let out_group_ids = PyArray1::from_vec(py, res.group_ids).unbind();
    let out_raw_closed = PyArray1::from_vec(py, res.raw_closed).unbind();
    let out_closed = PyArray1::from_vec(py, res.closed).unbind();
    let out_lengths = PyArray1::from_vec(py, res.lengths).unbind();

    Ok((
        out_verts,
        out_offsets,
        out_group_ids,
        out_raw_closed,
        out_closed,
        out_lengths,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    vertices,
    path_offsets,
    arrow_style,
    arrow_count,
    arrow_lengths,
    arrow_size,
    arrow_angle=22.5,
    min_spacing_override=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_contour_arrows_batch<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    path_offsets: &Bound<'py, PyAny>,
    arrow_style: &str,
    arrow_count: isize,
    arrow_lengths: &Bound<'py, PyAny>,
    arrow_size: f64,
    arrow_angle: f64,
    min_spacing_override: Option<f64>,
) -> PyResult<(
    Py<PyArray3<f64>>,
    Py<PyArray1<isize>>,
    Py<PyArray3<f64>>,
    Py<PyArray1<isize>>,
)> {
    let style = ContourArrowStyle::parse(arrow_style).map_err(PyValueError::new_err)?;
    if arrow_count < 0 {
        return Err(PyValueError::new_err("arrow_count must be non-negative"));
    }
    let verts_buf = F64Buffer::extract(py, vertices)?;
    let v_shape = verts_buf.shape();
    if v_shape.len() != 2 || v_shape[1] != 2 {
        return Err(PyValueError::new_err(
            "vertices must be a 2D array with shape (M, 2)",
        ));
    }
    let offsets = extract_1d_usize_offsets(
        py,
        path_offsets,
        "path_offsets must be a 1D array",
        "path_offsets must be monotonic and stay within vertices",
    )?;
    if offsets.is_empty() {
        return Err(PyValueError::new_err(
            "path_offsets must contain at least one element",
        ));
    }
    let n_paths = offsets.len() - 1;
    let lengths_buf = F64Buffer::extract(py, arrow_lengths)?;
    if lengths_buf.shape().len() != 1 || lengths_buf.shape()[0] != n_paths {
        return Err(PyValueError::new_err(
            "arrow_lengths must be a 1D array with length len(path_offsets) - 1",
        ));
    }

    let count = arrow_count as usize;
    let total_verts = v_shape[0];
    let v_slice = verts_buf.as_slice();
    let l_slice = lengths_buf.as_slice();

    let work = total_verts
        .saturating_mul(2)
        .max(n_paths.saturating_mul(count.saturating_mul(28)));
    let res = maybe_detach(py, work, || {
        rs_build_contour_arrows_batch(
            v_slice,
            &offsets,
            count,
            arrow_size,
            style,
            arrow_angle,
            ContourArrowLengthSpec::Explicit(l_slice),
            min_spacing_override,
        )
    })
    .map_err(PyValueError::new_err)?;

    let total_arrows = res.total_arrows;
    let heads = if matches!(style, ContourArrowStyle::Filled) {
        PyArray1::from_vec(py, res.heads)
            .reshape([total_arrows, 3, 2])?
            .unbind()
    } else {
        PyArray1::from_vec(py, res.heads)
            .reshape([total_arrows * 2, 2, 2])?
            .unbind()
    };
    let head_offsets = usize_vec_to_intp(py, res.head_offsets);
    let meta = PyArray1::from_vec(py, res.meta)
        .reshape([total_arrows, 2, 2])?
        .unbind();
    let meta_offsets = usize_vec_to_intp(py, res.meta_offsets);

    Ok((heads, head_offsets, meta, meta_offsets))
}

#[pyfunction]
#[pyo3(signature = (
    vertices,
    path_offsets,
    arrow_midpoints,
    midpoint_offsets,
    closed_flags,
    n_candidates=200
))]
#[allow(clippy::too_many_arguments)]
fn select_contour_label_anchors_batch<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    path_offsets: &Bound<'py, PyAny>,
    arrow_midpoints: &Bound<'py, PyAny>,
    midpoint_offsets: &Bound<'py, PyAny>,
    closed_flags: &Bound<'py, PyAny>,
    n_candidates: isize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<bool>>)> {
    if n_candidates < 1 {
        return Err(PyValueError::new_err("n_candidates must be at least 1"));
    }
    let verts_buf = F64Buffer::extract(py, vertices)?;
    let v_shape = verts_buf.shape();
    if v_shape.len() != 2 || v_shape[1] != 2 {
        return Err(PyValueError::new_err(
            "vertices must be a 2D array with shape (M, 2)",
        ));
    }
    let p_offsets = extract_1d_usize_offsets(
        py,
        path_offsets,
        "path_offsets must be a 1D array",
        "path_offsets must be monotonic and stay within vertices",
    )?;
    if p_offsets.is_empty() {
        return Err(PyValueError::new_err(
            "path_offsets must contain at least one element",
        ));
    }
    let n_paths = p_offsets.len() - 1;

    let mids_buf = F64Buffer::extract(py, arrow_midpoints)?;
    let m_shape = mids_buf.shape();
    if m_shape.len() != 2 || m_shape[1] != 2 {
        return Err(PyValueError::new_err(
            "arrow_midpoints must be a 2D array with shape (K, 2)",
        ));
    }
    let m_offsets = extract_1d_usize_offsets(
        py,
        midpoint_offsets,
        "midpoint_offsets must be a 1D array",
        "midpoint_offsets must be monotonic and stay within arrow_midpoints",
    )?;
    if m_offsets.len() != n_paths + 1 {
        return Err(PyValueError::new_err(
            "midpoint_offsets must have length len(path_offsets)",
        ));
    }

    let closed_buf = BoolBuffer::extract(py, closed_flags)?;
    if closed_buf.shape().len() != 1 || closed_buf.shape()[0] != n_paths {
        return Err(PyValueError::new_err(
            "closed_flags must be a 1D boolean array matching path_offsets",
        ));
    }

    let n_cand = n_candidates as usize;
    let v_slice = verts_buf.as_slice();
    let m_slice = mids_buf.as_slice();
    let c_slice = closed_buf.as_slice();
    let work = v_shape[0]
        .saturating_mul(2)
        .max(n_paths.saturating_mul(n_cand));

    let res = maybe_detach(py, work, || {
        rs_select_contour_label_anchors_batch(
            v_slice, &p_offsets, m_slice, &m_offsets, c_slice, n_cand,
        )
    })
    .map_err(PyValueError::new_err)?;

    let anchors = PyArray1::from_vec(py, res.anchors)
        .reshape([n_paths, 2])?
        .unbind();
    let valid = PyArray1::from_vec(py, res.valid).unbind();
    Ok((anchors, valid))
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "contour_arrows")?;
    sub.add_function(wrap_pyfunction!(point_at_distance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(local_tangent_at_distance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(local_straightness_score, &sub)?)?;
    sub.add_function(wrap_pyfunction!(select_arrow_end_distances, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_filled_arrow_triangles, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_line_arrow_segments, &sub)?)?;
    sub.add_function(wrap_pyfunction!(stitch_display_contour_subpaths, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_contour_arrows_batch, &sub)?)?;
    sub.add_function(wrap_pyfunction!(select_contour_label_anchors_batch, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
