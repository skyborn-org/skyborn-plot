//! Unified PyO3 extension module `_plot_rs` for `skybornplot`.

mod contour_arrows_py;
mod contour_py;
mod nclcurly_py;
mod nclstream_py;

use numpy::{PyArray1, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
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
            Self::Borrowed(arr, _) => arr.as_slice().expect("validated contiguous f64 array"),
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
            Self::Borrowed(arr, _) => arr.as_slice().expect("validated contiguous bool array"),
            Self::Owned(vec, _) => vec.as_slice(),
        }
    }
}

/// Contiguous 1D `isize` (`intp`) buffer coerced from any NumPy array or Python sequence.
pub(crate) enum Isize1DBuffer<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, isize>),
    Owned(Vec<isize>),
}

impl<'py> Isize1DBuffer<'py> {
    pub(crate) fn extract(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        ndim_err: &str,
    ) -> PyResult<Self> {
        if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, isize>>() {
            if arr.ndim() != 1 {
                return Err(PyValueError::new_err(ndim_err.to_string()));
            }
            if arr.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr));
            }
            let contig = arr.as_array().as_standard_layout().into_owned();
            let (vec, _offset) = contig.into_raw_vec_and_offset();
            return Ok(Self::Owned(vec));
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
        if arr.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr));
        }
        let contig = arr.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        Ok(Self::Owned(vec))
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[isize] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("validated contiguous isize array"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

/// Contiguous 1D `i8` (`int8`) buffer coerced from any NumPy array or Python sequence.
pub(crate) enum I81DBuffer<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, i8>),
    Owned(Vec<i8>),
}

impl<'py> I81DBuffer<'py> {
    pub(crate) fn extract(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        ndim_err: &str,
    ) -> PyResult<Self> {
        if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, i8>>() {
            if arr.ndim() != 1 {
                return Err(PyValueError::new_err(ndim_err.to_string()));
            }
            if arr.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr));
            }
            let contig = arr.as_array().as_standard_layout().into_owned();
            let (vec, _offset) = contig.into_raw_vec_and_offset();
            return Ok(Self::Owned(vec));
        }
        if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
            if untyped.ndim() != 1 {
                return Err(PyValueError::new_err(ndim_err.to_string()));
            }
        }
        let np = py.import("numpy")?;
        let arr_obj = np.call_method1("asarray", (obj, np.getattr("int8")?))?;
        let arr = arr_obj
            .extract::<PyReadonlyArrayDyn<'py, i8>>()
            .map_err(|_| PyValueError::new_err(ndim_err.to_string()))?;
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        if arr.as_slice().is_ok() {
            return Ok(Self::Borrowed(arr));
        }
        let contig = arr.as_array().as_standard_layout().into_owned();
        let (vec, _offset) = contig.into_raw_vec_and_offset();
        Ok(Self::Owned(vec))
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[i8] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("validated contiguous i8 array"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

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

#[pymodule]
fn _plot_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    nclcurly_py::register(m)?;
    nclstream_py::register(m)?;
    contour_arrows_py::register(m)?;
    contour_py::register(m)?;

    // Register submodules in `sys.modules` so `from skybornplot._plot_rs.<sub> import ...` works.
    let modules = m.py().import("sys")?.getattr("modules")?;
    for name in ["nclcurly", "nclstream", "contour_arrows", "contour"] {
        let sub = m.getattr(name)?;
        modules.set_item(format!("skybornplot._plot_rs.{name}"), sub)?;
    }
    Ok(())
}
