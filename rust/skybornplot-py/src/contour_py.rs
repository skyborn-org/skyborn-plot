//! PyO3 bindings for `skybornplot_core::contour`.

use numpy::{PyArray1, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::contour::{
    build_arrow_segments as rs_build_arrow_segments,
    build_swept_arrow_segments as rs_build_swept_arrow_segments, ContourArrowSegments,
};

use crate::{maybe_detach, F64Buffer};

fn package_arrow_segments<'py>(
    py: Python<'py>,
    res: ContourArrowSegments,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    let count = res.count;
    let heads = PyArray1::from_vec(py, res.heads)
        .reshape([count * 2, 2, 2])?
        .unbind();
    let meta = PyArray1::from_vec(py, res.meta)
        .reshape([count, 2, 2])?
        .unbind();
    Ok((heads, meta))
}

#[pyfunction]
#[pyo3(signature = (vertices, arrow_count, arrow_length, arrow_size=0.45))]
fn build_arrow_segments<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    arrow_count: isize,
    arrow_length: f64,
    arrow_size: f64,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    let verts = F64Buffer::extract(py, vertices)?;
    let shape = verts.shape();
    if shape.len() != 2 || shape[1] != 2 {
        return Err(PyValueError::new_err(
            "vertices must be a 2D array with shape (n, 2)",
        ));
    }
    let nverts = shape[0];
    if arrow_count < 1 {
        return package_arrow_segments(py, ContourArrowSegments::default());
    }
    let count = arrow_count as usize;
    let slice = verts.as_slice();
    let work = nverts.saturating_mul(2).max(count.saturating_mul(28));
    let res = maybe_detach(py, work, || {
        rs_build_arrow_segments(slice, nverts, count, arrow_length, arrow_size)
    });
    package_arrow_segments(py, res)
}

#[pyfunction]
#[pyo3(signature = (vertices, total_length, arrow_count, arrow_length, arrow_size, arrow_angle=22.5, min_spacing_override=None))]
#[allow(clippy::too_many_arguments)]
fn build_swept_arrow_segments<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    total_length: f64,
    arrow_count: isize,
    arrow_length: f64,
    arrow_size: f64,
    arrow_angle: f64,
    min_spacing_override: Option<f64>,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray3<f64>>)> {
    let verts = F64Buffer::extract(py, vertices)?;
    let shape = verts.shape();
    if shape.len() != 2 || shape[1] != 2 {
        return Err(PyValueError::new_err(
            "vertices must be a 2D array with shape (n, 2)",
        ));
    }
    let nverts = shape[0];
    if arrow_count < 1 {
        return package_arrow_segments(py, ContourArrowSegments::default());
    }
    let count = arrow_count as usize;
    let slice = verts.as_slice();
    let work = nverts.saturating_mul(2).max(count.saturating_mul(28));
    let res = maybe_detach(py, work, || {
        rs_build_swept_arrow_segments(
            slice,
            nverts,
            total_length,
            count,
            arrow_length,
            arrow_size,
            arrow_angle,
            min_spacing_override,
        )
    });
    package_arrow_segments(py, res)
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "contour")?;
    sub.add_function(wrap_pyfunction!(build_arrow_segments, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_swept_arrow_segments, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
