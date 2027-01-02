//! PyO3 bindings for `skybornplot_core::contour`.

use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use skybornplot_core::contour::{
    blur_shadow_rgba_f32 as rs_blur_shadow_rgba_f32,
    blur_shadow_rgba_f64 as rs_blur_shadow_rgba_f64,
    build_arrow_segments as rs_build_arrow_segments,
    build_swept_arrow_segments as rs_build_swept_arrow_segments, ContourArrowSegments,
    ShadowBlurOutcome,
};

use crate::{maybe_detach, require_n2_shape, F64Buffer};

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
    let nverts = require_n2_shape(
        verts.shape(),
        "vertices must be a 2D array with shape (n, 2)",
    )?;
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
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 binding mirrors flat Python contour arrow geometry and styling arguments"
)]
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
    let nverts = require_n2_shape(
        verts.shape(),
        "vertices must be a 2D array with shape (n, 2)",
    )?;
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

type ShadowBlurPyOutput = Option<(Option<Py<PyArray3<f32>>>, isize, isize, u64)>;

fn package_shadow_blur<'py>(
    py: Python<'py>,
    outcome: ShadowBlurOutcome,
) -> PyResult<ShadowBlurPyOutput> {
    match outcome {
        ShadowBlurOutcome::Empty => Ok(None),
        ShadowBlurOutcome::CacheHit { digest } => Ok(Some((None, 0, 0, digest))),
        ShadowBlurOutcome::Blurred { result, digest } => {
            let arr = PyArray1::from_vec(py, result.rgba)
                .reshape([result.height, result.width, 4])?
                .unbind();
            Ok(Some((Some(arr), result.offset_x, result.offset_y, digest)))
        }
    }
}

#[pyfunction]
#[pyo3(signature = (image, sigma_pixels, color_rgb=None, truncate=4.0, cached_digest=None))]
fn blur_shadow_rgba<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    sigma_pixels: f64,
    color_rgb: Option<(f32, f32, f32)>,
    truncate: f64,
    cached_digest: Option<u64>,
) -> PyResult<ShadowBlurPyOutput> {
    let rgb = color_rgb.map(|(r, g, b)| [r, g, b]);

    if let Ok(arr64) = image.extract::<PyReadonlyArray3<'py, f64>>() {
        let shape = arr64.shape();
        if shape[2] != 4 {
            return Err(PyValueError::new_err(
                "image must be a 3D array with shape (h, w, 4)",
            ));
        }
        let (h, w) = (shape[0], shape[1]);
        if arr64.is_c_contiguous() {
            if let Ok(slice) = arr64.as_slice() {
                let work = h.saturating_mul(w);
                let outcome = maybe_detach(py, work, || {
                    rs_blur_shadow_rgba_f64(slice, h, w, sigma_pixels, rgb, truncate, cached_digest)
                });
                return package_shadow_blur(py, outcome);
            }
        }
        let contig = arr64.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        let work = h.saturating_mul(w);
        let outcome = maybe_detach(py, work, || {
            rs_blur_shadow_rgba_f64(&vec, h, w, sigma_pixels, rgb, truncate, cached_digest)
        });
        return package_shadow_blur(py, outcome);
    }

    if let Ok(arr32) = image.extract::<PyReadonlyArray3<'py, f32>>() {
        let shape = arr32.shape();
        if shape[2] != 4 {
            return Err(PyValueError::new_err(
                "image must be a 3D array with shape (h, w, 4)",
            ));
        }
        let (h, w) = (shape[0], shape[1]);
        if arr32.is_c_contiguous() {
            if let Ok(slice) = arr32.as_slice() {
                let work = h.saturating_mul(w);
                let outcome = maybe_detach(py, work, || {
                    rs_blur_shadow_rgba_f32(slice, h, w, sigma_pixels, rgb, truncate, cached_digest)
                });
                return package_shadow_blur(py, outcome);
            }
        }
        let contig = arr32.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        let work = h.saturating_mul(w);
        let outcome = maybe_detach(py, work, || {
            rs_blur_shadow_rgba_f32(&vec, h, w, sigma_pixels, rgb, truncate, cached_digest)
        });
        return package_shadow_blur(py, outcome);
    }

    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (image, np.getattr("float32")?, "C"))?;
    let arr32 = arr_obj
        .extract::<PyReadonlyArray3<'py, f32>>()
        .map_err(|_| PyValueError::new_err("image must be a 3D array with shape (h, w, 4)"))?;
    let shape = arr32.shape();
    if shape[2] != 4 {
        return Err(PyValueError::new_err(
            "image must be a 3D array with shape (h, w, 4)",
        ));
    }
    let (h, w) = (shape[0], shape[1]);
    let slice = arr32
        .as_slice()
        .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
    let work = h.saturating_mul(w);
    let outcome = maybe_detach(py, work, || {
        rs_blur_shadow_rgba_f32(slice, h, w, sigma_pixels, rgb, truncate, cached_digest)
    });
    package_shadow_blur(py, outcome)
}

pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(parent.py(), "contour")?;
    sub.add_function(wrap_pyfunction!(build_arrow_segments, &sub)?)?;
    sub.add_function(wrap_pyfunction!(build_swept_arrow_segments, &sub)?)?;
    sub.add_function(wrap_pyfunction!(blur_shadow_rgba, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
