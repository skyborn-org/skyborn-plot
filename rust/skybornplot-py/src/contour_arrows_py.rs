//! PyO3 bindings for `skybornplot_core::contour_arrows`.

use numpy::{
    PyArray1, PyArray3, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use skybornplot_core::contour_arrows::{
    build_filled_arrow_triangles as rs_build_filled_arrow_triangles,
    build_line_arrow_segments as rs_build_line_arrow_segments,
    local_straightness_score as rs_local_straightness_score,
    local_tangent_at_distance as rs_local_tangent_at_distance,
    point_at_distance as rs_point_at_distance,
    select_arrow_end_distances as rs_select_arrow_end_distances,
    ArrowHeadBatch,
};

use crate::{maybe_detach, F64Buffer};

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
        let arr2 = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
        let nverts = shape[0];
        if arr2.as_slice().is_ok() {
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
            Self::Borrowed(arr, _) => arr.as_slice().expect("validated contiguous f64 array"),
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
    let out = maybe_detach(py, nverts * 2, || rs_point_at_distance(slice, nverts, distance));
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

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "contour_arrows")?;
    sub.add_function(wrap_pyfunction!(point_at_distance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(local_tangent_at_distance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(local_straightness_score, &sub)?)?;
    sub.add_function(wrap_pyfunction!(select_arrow_end_distances, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_filled_arrow_triangles, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_line_arrow_segments, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
