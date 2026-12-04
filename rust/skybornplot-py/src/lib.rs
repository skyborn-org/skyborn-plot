//! Unified PyO3 extension module `_plot_rs` for `skybornplot`.

mod contour_arrows_py;
mod contour_py;
mod nclcurly_py;

use numpy::{
    PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const PAR_DETACH_THRESHOLD: usize = 2048;

/// Release the Python GIL when `work_elems >= PAR_DETACH_THRESHOLD`.
#[inline]
pub(crate) fn maybe_detach<F, R>(py: Python<'_>, work_elems: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if work_elems >= PAR_DETACH_THRESHOLD {
        py.detach(f)
    } else {
        f()
    }
}

/// Contiguous `f64` array buffer coerced from any NumPy array or Python sequence.
pub(crate) enum F64Buffer<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, f64>, Vec<usize>),
    Owned(Vec<f64>, Vec<usize>),
}

impl<'py> F64Buffer<'py> {
    pub(crate) fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            let shape = arr64.shape().to_vec();
            // The kernels index flat buffers in row-major order.
            if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr64, shape));
            }
            let contig = arr64.as_array().as_standard_layout().into_owned();
            let (vec, _offset) = contig.into_raw_vec_and_offset();
            return Ok(Self::Owned(vec, shape));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            let shape = arr32.shape().to_vec();
            let vec: Vec<f64> = arr32.as_array().iter().map(|&v| v as f64).collect();
            return Ok(Self::Owned(vec, shape));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?, "C"))?;
        let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let shape = arr64.shape().to_vec();
        if let Ok(slice) = arr64.as_slice() {
            return Ok(Self::Owned(slice.to_vec(), shape));
        }
        let contig = arr64.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        Ok(Self::Owned(vec, shape))
    }

    #[inline]
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::Borrowed(_, shape) | Self::Owned(_, shape) => shape.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(arr, _) => arr.as_slice().expect("validated contiguous f64 array"),
            Self::Owned(vec, _) => vec.as_slice(),
        }
    }
}

/// Contiguous `bool` array buffer coerced from any NumPy array or Python sequence.
pub(crate) enum BoolBuffer<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, bool>, Vec<usize>),
    Owned(Vec<bool>, Vec<usize>),
}

impl<'py> BoolBuffer<'py> {
    pub(crate) fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, bool>>() {
            let shape = arr.shape().to_vec();
            if arr.is_c_contiguous() && arr.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr, shape));
            }
            let contig = arr.as_array().as_standard_layout().into_owned();
            let (vec, _offset) = contig.into_raw_vec_and_offset();
            return Ok(Self::Owned(vec, shape));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("bool_")?, "C"))?;
        let arr = arr_obj.extract::<PyReadonlyArrayDyn<'py, bool>>()?;
        let shape = arr.shape().to_vec();
        if let Ok(slice) = arr.as_slice() {
            return Ok(Self::Owned(slice.to_vec(), shape));
        }
        let contig = arr.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        Ok(Self::Owned(vec, shape))
    }

    #[inline]
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::Borrowed(_, shape) | Self::Owned(_, shape) => shape.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[bool] {
        match self {
            Self::Borrowed(arr, _) => arr.as_slice().expect("validated contiguous bool array"),
            Self::Owned(vec, _) => vec.as_slice(),
        }
    }
}

/// Extract a 1D `usize` offset buffer coerced via NumPy `intp`, rejecting negative values.
pub(crate) fn extract_1d_usize_offsets<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
    negative_err: &str,
) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, isize>>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        let mut out = Vec::with_capacity(arr.len());
        for &val in arr.as_array().iter() {
            if val < 0 {
                return Err(PyValueError::new_err(negative_err.to_string()));
            }
            out.push(val as usize);
        }
        return Ok(out);
    }
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj, np.getattr("intp")?))?;
    let arr = arr_obj
        .extract::<PyReadonlyArrayDyn<'py, isize>>()
        .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(ndim_err.to_string()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for &val in arr.as_array().iter() {
        if val < 0 {
            return Err(PyValueError::new_err(negative_err.to_string()));
        }
        out.push(val as usize);
    }
    Ok(out)
}

#[pymodule]
fn _plot_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    nclcurly_py::register(m)?;
    contour_arrows_py::register(m)?;
    contour_py::register(m)?;

    // Register submodules in `sys.modules` so `from skybornplot._plot_rs.<sub> import ...` works.
    let modules = m.py().import("sys")?.getattr("modules")?;
    for name in ["nclcurly", "contour_arrows", "contour"] {
        let sub = m.getattr(name)?;
        modules.set_item(format!("skybornplot._plot_rs.{name}"), sub)?;
    }
    Ok(())
}
