//! Unified PyO3 extension module `_plot_rs` for `skybornplot`.

mod contour_arrows_py;
mod contour_py;
mod lic_py;
mod nclcurly_py;
mod nclstream_py;
mod raster_py;
mod repel_py;

use numpy::{
    ndarray::Dimension, Element, PyArray1, PyReadonlyArray, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyFloat, PyInt, PyType};

const PAR_DETACH_THRESHOLD: usize = 2048;

static NUMPY_BOOL_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static NUMPY_NDARRAY_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static NUMPY_MASKED_ARRAY_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static NUMPY_MA_FILLED: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static NUMPY_MA_IS_MASKED: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Check whether `obj` is a `numpy.ma.MaskedArray` (or subclass), taking a
/// zero-overhead exact-type pointer comparison fast path for plain `numpy.ndarray`.
#[inline]
pub(crate) fn is_masked_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<bool> {
    let ndarray_ty = NUMPY_NDARRAY_TYPE.import(py, "numpy", "ndarray")?;
    if obj.get_type().as_any().is(ndarray_ty) {
        return Ok(false);
    }
    let masked_ty = NUMPY_MASKED_ARRAY_TYPE.import(py, "numpy.ma", "MaskedArray")?;
    obj.is_instance(masked_ty.as_any())
}

/// Convert a `numpy.ma.MaskedArray` to a C-contiguous `float64` `numpy.ndarray`
/// with masked entries replaced by `NaN`.
pub(crate) fn masked_to_f64_ndarray<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let filled_fn = NUMPY_MA_FILLED
        .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
            Ok(py.import("numpy.ma")?.getattr("filled")?.unbind())
        })?
        .bind(py);
    let arr_f64 = obj.call_method1("astype", ("float64",))?;
    let filled = filled_fn.call1((arr_f64, f64::NAN))?;
    let np = py.import("numpy")?;
    np.call_method1("asarray", (filled, np.getattr("float64")?, "C"))
}

/// Convert a `numpy.ma.MaskedArray` to a C-contiguous `bool` `numpy.ndarray`
/// with masked entries replaced by `False`.
fn masked_to_bool_ndarray<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let filled_fn = NUMPY_MA_FILLED
        .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
            Ok(py.import("numpy.ma")?.getattr("filled")?.unbind())
        })?
        .bind(py);
    let filled = filled_fn.call1((obj, false))?;
    let np = py.import("numpy")?;
    np.call_method1("asarray", (filled, np.getattr("bool_")?, "C"))
}

pub(crate) fn require_1d(buf: &F64Buffer<'_>, name: &str) -> PyResult<usize> {
    if buf.shape().len() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
    }
    Ok(buf.shape()[0])
}

pub(crate) fn require_2d_shape(
    buf: &F64Buffer<'_>,
    expected: [usize; 2],
    name: &str,
) -> PyResult<()> {
    let sh = buf.shape();
    if sh.len() != 2 || sh[0] != expected[0] || sh[1] != expected[1] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({}, {})",
            expected[0], expected[1]
        )));
    }
    Ok(())
}

/// Extract a contiguous `Vec<T>` from any `PyReadonlyArray`, copying directly when already C-contiguous.
#[inline]
pub(crate) fn readonly_array_to_contig_vec<T, D>(arr: &PyReadonlyArray<'_, T, D>) -> Vec<T>
where
    T: Element + Copy,
    D: Dimension,
{
    if arr.is_c_contiguous() {
        if let Ok(slice) = arr.as_slice() {
            return slice.to_vec();
        }
    }
    arr.as_array()
        .as_standard_layout()
        .into_owned()
        .into_raw_vec_and_offset()
        .0
}

/// Reject masked integer `MaskedArray`s with `PyValueError`; otherwise unwrap `.data`.
fn unwrap_unmasked_int_array<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let is_masked_fn = NUMPY_MA_IS_MASKED
        .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
            Ok(py.import("numpy.ma")?.getattr("is_masked")?.unbind())
        })?
        .bind(py);
    if is_masked_fn.call1((obj,))?.is_truthy()? {
        return Err(PyValueError::new_err(
            "masked integer arrays are not supported",
        ));
    }
    obj.getattr("data")
}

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

/// Zero-copy conversion of `Vec<usize>` to a 1D NumPy `intp` (`isize`) array.
#[inline]
pub(crate) fn usize_vec_to_intp<'py>(py: Python<'py>, mut vec: Vec<usize>) -> Py<PyArray1<isize>> {
    const { assert!(std::mem::size_of::<usize>() == std::mem::size_of::<isize>()) };
    const { assert!(std::mem::align_of::<usize>() == std::mem::align_of::<isize>()) };
    let len = vec.len();
    let cap = vec.capacity();
    let ptr = vec.as_mut_ptr();
    std::mem::forget(vec);
    // Safety: `usize` and `isize` have identical size and alignment, and Vec
    // indices cannot exceed `isize::MAX`. Reusing the buffer avoids a 2x copy.
    let signed = unsafe { Vec::from_raw_parts(ptr.cast::<isize>(), len, cap) };
    PyArray1::from_vec(py, signed).unbind()
}

/// Stack-allocated shape descriptor for arrays up to 4D (zero heap allocation in hot FFI paths).
pub(crate) enum ShapeBuf {
    Inline([usize; 4], u8),
    Spill(Vec<usize>),
}

impl ShapeBuf {
    #[inline]
    fn from_slice(shape: &[usize]) -> Self {
        if shape.len() <= 4 {
            let mut dims = [0usize; 4];
            dims[..shape.len()].copy_from_slice(shape);
            Self::Inline(dims, shape.len() as u8)
        } else {
            Self::Spill(shape.to_vec())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline(dims, len) => &dims[..*len as usize],
            Self::Spill(vec) => vec.as_slice(),
        }
    }
}

/// Contiguous `f64` array buffer coerced from any NumPy array or Python sequence.
pub(crate) enum F64Buffer<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, f64>, ShapeBuf),
    Owned(Vec<f64>, ShapeBuf),
}

impl<'py> F64Buffer<'py> {
    pub(crate) fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if is_masked_array(py, obj)? {
            let arr_obj = masked_to_f64_ndarray(py, obj)?;
            let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
            let shape = ShapeBuf::from_slice(arr64.shape());
            let vec = readonly_array_to_contig_vec(&arr64);
            return Ok(Self::Owned(vec, shape));
        }
        if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            let shape = ShapeBuf::from_slice(arr64.shape());
            // The kernels index flat buffers in row-major order.
            if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr64, shape));
            }
            let contig = arr64.as_array().as_standard_layout().into_owned();
            let (vec, _offset) = contig.into_raw_vec_and_offset();
            return Ok(Self::Owned(vec, shape));
        }
        if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
            let shape = ShapeBuf::from_slice(arr32.shape());
            let vec: Vec<f64> = if arr32.is_c_contiguous() {
                if let Ok(slice32) = arr32.as_slice() {
                    slice32.iter().map(|&v| v as f64).collect()
                } else {
                    arr32.as_array().iter().map(|&v| v as f64).collect()
                }
            } else {
                arr32.as_array().iter().map(|&v| v as f64).collect()
            };
            return Ok(Self::Owned(vec, shape));
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("float64")?, "C"))?;
        let arr64 = arr_obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let shape = ShapeBuf::from_slice(arr64.shape());
        if arr64.is_c_contiguous() && arr64.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr64, shape));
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
            Self::Borrowed(arr, _) => arr.as_slice().unwrap_or(&[]),
            Self::Owned(vec, _) => vec.as_slice(),
        }
    }
}

/// Contiguous `bool` array buffer coerced from any NumPy array or Python sequence.
pub(crate) enum BoolBuffer<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, bool>, ShapeBuf),
    Owned(Vec<bool>, ShapeBuf),
}

impl<'py> BoolBuffer<'py> {
    pub(crate) fn extract(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if is_masked_array(py, obj)? {
            let arr_obj = masked_to_bool_ndarray(py, obj)?;
            let arr = arr_obj.extract::<PyReadonlyArrayDyn<'py, bool>>()?;
            let shape = ShapeBuf::from_slice(arr.shape());
            let vec = readonly_array_to_contig_vec(&arr);
            return Ok(Self::Owned(vec, shape));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, bool>>() {
            let shape = ShapeBuf::from_slice(arr.shape());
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
        let shape = ShapeBuf::from_slice(arr.shape());
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr, shape));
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
            Self::Borrowed(arr, _) => arr.as_slice().unwrap_or(&[]),
            Self::Owned(vec, _) => vec.as_slice(),
        }
    }
}

/// Mapping from Rust integer element type to its NumPy dtype attribute name.
pub(crate) trait NumPyIntDtype: Element + Copy + 'static {
    const NUMPY_DTYPE_ATTR: &'static str;
}

impl NumPyIntDtype for isize {
    const NUMPY_DTYPE_ATTR: &'static str = "intp";
}

impl NumPyIntDtype for i8 {
    const NUMPY_DTYPE_ATTR: &'static str = "int8";
}

/// Contiguous 1D integer buffer coerced from any NumPy array or Python sequence.
pub(crate) enum Int1DBuffer<'py, T: NumPyIntDtype> {
    Borrowed(PyReadonlyArrayDyn<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: NumPyIntDtype> Int1DBuffer<'py, T> {
    pub(crate) fn extract(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        ndim_err: &str,
    ) -> PyResult<Self> {
        let unmasked;
        let src = if is_masked_array(py, obj)? {
            unmasked = unwrap_unmasked_int_array(py, obj)?;
            &unmasked
        } else {
            obj
        };
        if let Ok(arr) = src.extract::<PyReadonlyArrayDyn<'py, T>>() {
            if arr.ndim() != 1 {
                return Err(PyValueError::new_err(ndim_err.to_string()));
            }
            if arr.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr));
            }
            return Ok(Self::Owned(readonly_array_to_contig_vec(&arr)));
        }
        if let Ok(untyped) = src.cast::<PyUntypedArray>() {
            if untyped.ndim() != 1 {
                return Err(PyValueError::new_err(ndim_err.to_string()));
            }
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (src, np.getattr(T::NUMPY_DTYPE_ATTR)?))?;
        let arr = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, T>>()
            .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        if arr.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr));
        }
        Ok(Self::Owned(readonly_array_to_contig_vec(&arr)))
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().unwrap_or(&[]),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

/// Contiguous 1D `isize` (`intp`) buffer coerced from any NumPy array or Python sequence.
pub(crate) type Isize1DBuffer<'py> = Int1DBuffer<'py, isize>;

/// Contiguous 1D `i8` (`int8`) buffer coerced from any NumPy array or Python sequence.
pub(crate) type I81DBuffer<'py> = Int1DBuffer<'py, i8>;

/// Validate `(N, 2)` or `(2,)` point array shapes and return the point count `N`.
pub(crate) fn validate_points_shape(shape: &[usize]) -> PyResult<usize> {
    if shape.len() == 1 {
        if shape[0] != 2 {
            return Err(PyValueError::new_err("1D points must have length 2"));
        }
        Ok(1)
    } else if shape.len() == 2 && shape[1] == 2 {
        Ok(shape[0])
    } else {
        Err(PyValueError::new_err(
            "points must have shape (N, 2) or (2,)",
        ))
    }
}

/// Validate a 2D two-column array shape and return the row count, using a custom error message.
#[inline]
pub(crate) fn require_n2_shape(shape: &[usize], err_msg: &str) -> PyResult<usize> {
    if shape.len() != 2 || shape[1] != 2 {
        return Err(PyValueError::new_err(err_msg.to_string()));
    }
    Ok(shape[0])
}

/// Validate an `(N, 2)` array shape and return the row count `N`.
#[inline]
pub(crate) fn validate_n2_shape(shape: &[usize], name: &str) -> PyResult<usize> {
    if shape.len() != 2 || shape[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 2)"
        )));
    }
    Ok(shape[0])
}

/// Extract a 1D `usize` offset buffer coerced via NumPy `intp`, rejecting negative values.
pub(crate) fn extract_1d_usize_offsets<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ndim_err: &str,
    negative_err: &str,
) -> PyResult<Vec<usize>> {
    let buf = Isize1DBuffer::extract(py, obj, ndim_err)?;
    let slice = buf.as_slice();
    let mut out = Vec::with_capacity(slice.len());
    for &val in slice {
        if val < 0 {
            return Err(PyValueError::new_err(negative_err.to_string()));
        }
        out.push(val as usize);
    }
    Ok(out)
}

/// Reject Python `bool` and `numpy.bool_` values passed to numeric parameters.
pub(crate) fn reject_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{name} must be numeric, not bool"
        )));
    }
    if obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyFloat>() {
        return Ok(());
    }
    let np_bool = NUMPY_BOOL_TYPE.import(obj.py(), "numpy", "bool_")?;
    if obj.is_instance(np_bool.as_any())? {
        return Err(PyValueError::new_err(format!(
            "{name} must be numeric, not bool"
        )));
    }
    Ok(())
}

pub(crate) fn extract_f64_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    reject_bool(obj, name)?;
    obj.extract::<f64>()
}

pub(crate) fn parse_nonneg_usize(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    reject_bool(obj, name)?;
    let value = obj.extract::<isize>()?;
    if value < 0 {
        return Err(PyValueError::new_err(format!("{name} must be >= 0")));
    }
    Ok(value as usize)
}

pub(crate) fn parse_positive_usize(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    reject_bool(obj, name)?;
    let value = obj.extract::<isize>()?;
    if value < 1 {
        return Err(PyValueError::new_err(format!("{name} must be >= 1")));
    }
    Ok(value as usize)
}

pub(crate) fn extract_opt_f64_no_bool(
    obj: Option<&Bound<'_, PyAny>>,
    default: f64,
    name: &str,
) -> PyResult<f64> {
    match obj {
        Some(v) if !v.is_none() => extract_f64_no_bool(v, name),
        _ => Ok(default),
    }
}

pub(crate) fn extract_u64_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<u64> {
    reject_bool(obj, name)?;
    obj.extract::<u64>()
}

pub(crate) fn extract_opt_u64_no_bool(
    obj: Option<&Bound<'_, PyAny>>,
    default: u64,
    name: &str,
) -> PyResult<u64> {
    match obj {
        Some(v) if !v.is_none() => extract_u64_no_bool(v, name),
        _ => Ok(default),
    }
}

pub(crate) fn parse_opt_nonneg_usize(
    obj: Option<&Bound<'_, PyAny>>,
    default: usize,
    name: &str,
) -> PyResult<usize> {
    match obj {
        Some(v) if !v.is_none() => parse_nonneg_usize(v, name),
        _ => Ok(default),
    }
}

pub(crate) fn parse_opt_positive_usize(
    obj: Option<&Bound<'_, PyAny>>,
    default: usize,
    name: &str,
) -> PyResult<usize> {
    match obj {
        Some(v) if !v.is_none() => parse_positive_usize(v, name),
        _ => Ok(default),
    }
}

#[pymodule]
fn _plot_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    nclcurly_py::register(m)?;
    nclstream_py::register(m)?;
    contour_arrows_py::register(m)?;
    contour_py::register(m)?;
    lic_py::register(m)?;
    raster_py::register(m)?;
    repel_py::register(m)?;

    // Register submodules in `sys.modules` so `from skybornplot._plot_rs.<sub> import ...` works.
    let modules = m.py().import("sys")?.getattr("modules")?;
    for name in [
        "nclcurly",
        "nclstream",
        "contour_arrows",
        "contour",
        "lic",
        "raster",
        "repel",
    ] {
        let sub = m.getattr(name)?;
        modules.set_item(format!("skybornplot._plot_rs.{name}"), sub)?;
    }
    Ok(())
}
