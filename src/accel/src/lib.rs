//! Rust kernels for brkraw-fmri: Gaussian smoothing of an (x, y, z, t) series in C order, and distortion
//! correction.
//!
//! `smooth` repeats the numpy code of `brkraw_fmri.preprocess.smooth` bit for bit: the same order of
//! additions (kernel index rising, axes x, y, z), edges replicated. Blocks of volumes run on threads
//! with two scratch blocks per thread.
//!
//! The distortion correction of a reversed blip pair is in `distortion`.
mod clean;
mod distortion;
mod held;
mod motion;
#[path = "smooth.rs"]
mod file_smoothing;

use std::mem::align_of;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::{Element, PyArray1, PyArray4, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// Volumes per block.
const BLOCK: usize = 16;

const DATA: &str = "data: expected a C-ordered 4D array of float32 or float64";

/// The output, written by all threads: each volume by one thread only.
struct Shared(*mut f64);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    /// # Safety
    /// `at + from.len()` is within the array and no other thread touches that part.
    unsafe fn write(&self, at: usize, from: &[f64]) {
        std::ptr::copy_nonoverlapping(from.as_ptr(), self.0.add(at), from.len());
    }
}

/// The voxel that kernel entry `k` reads for voxel `i` of an axis of length `n`, edges replicated.
#[inline]
fn clamp(i: usize, k: usize, r: usize, n: usize) -> usize {
    (i + k).saturating_sub(r).min(n - 1)
}

#[inline]
fn add(acc: &mut [f64], src: &[f64], w: f64) {
    for (a, s) in acc.iter_mut().zip(src) {
        *a += *s * w;
    }
}

/// Convolve `src` (x, y, z, b volumes) with `kernel` along `axis` into `dst`.
fn along(src: &[f64], dst: &mut [f64], n: [usize; 3], b: usize, axis: usize, kernel: &[f64]) {
    let [nx, ny, nz] = n;
    let (r, row) = (kernel.len() / 2, nz * b);
    for x in 0..nx {
        for y in 0..ny {
            let at = (x * ny + y) * row;
            let out = &mut dst[at..at + row];
            out.fill(0.0);
            if axis == 2 {
                for z in 0..nz {
                    let acc = &mut out[z * b..(z + 1) * b];
                    for (k, &w) in kernel.iter().enumerate() {
                        let from = at + clamp(z, k, r, nz) * b;
                        add(acc, &src[from..from + b], w);
                    }
                }
            } else {
                for (k, &w) in kernel.iter().enumerate() {
                    let (u, v) = if axis == 0 { (clamp(x, k, r, nx), y) } else { (x, clamp(y, k, r, ny)) };
                    let from = (u * ny + v) * row;
                    add(out, &src[from..from + row], w);
                }
            }
        }
    }
}

/// A block of zeros, None without the memory for it.
fn scratch(len: usize) -> Option<Vec<f64>> {
    let mut block = Vec::new();
    block.try_reserve_exact(len).ok()?;
    block.resize(len, 0.0);
    Some(block)
}

/// Smooth `data` into `out`; false when no thread had the memory for its scratch blocks.
/// The lengths agree with `n` and `nt`, and none of them is 0.
fn run<T: Copy + Into<f64> + Sync>(
    data: &[T], n: [usize; 3], nt: usize, out: &mut [f64], kernels: &[Vec<f64>], threads: usize,
) -> bool {
    let voxels = n[0] * n[1] * n[2];
    assert!(data.len() == voxels * nt && out.len() == data.len());
    let output = Shared(out.as_mut_ptr());
    let next = AtomicUsize::new(0);
    let blocks = (nt - 1) / BLOCK + 1;
    // A thread takes a block only once it has its scratch, so one thread that has it does them all.
    let work = || -> bool {
        let most = voxels * BLOCK.min(nt);
        let (mut a, mut c) = match (scratch(most), scratch(most)) {
            (Some(a), Some(c)) => (a, c),
            _ => return false,
        };
        loop {
            let block = next.fetch_add(1, Ordering::Relaxed);
            if block >= blocks {
                return true;
            }
            let first = block * BLOCK;
            let b = BLOCK.min(nt - first);
            let size = voxels * b;
            let (a, c) = (&mut a[..size], &mut c[..size]);
            for (to, series) in a.chunks_exact_mut(b).zip(data.chunks_exact(nt)) {
                for (t, &value) in to.iter_mut().zip(&series[first..first + b]) {
                    *t = value.into();
                }
            }
            along(a, c, n, b, 0, &kernels[0]);
            along(c, a, n, b, 1, &kernels[1]);
            along(a, c, n, b, 2, &kernels[2]);
            for (v, series) in c.chunks_exact(b).enumerate() {
                // SAFETY: v < voxels and first + b <= nt; `next` gave this block to this thread only.
                unsafe { output.write(v * nt + first, series) };
            }
        }
    };
    std::thread::scope(|scope| {
        let mut helpers = Vec::new();
        for _ in 1..threads.min(blocks) {
            match std::thread::Builder::new().spawn_scoped(scope, &work) {
                Ok(helper) => helpers.push(helper),
                Err(_) => break, // the system gives no more threads: those that run do the work
            }
        }
        let mut done = work();
        for helper in helpers {
            match helper.join() {
                Ok(one) => done |= one,
                Err(panic) => resume_unwind(panic),
            }
        }
        done
    })
}

fn smooth_typed<'py, T: Element + Copy + Into<f64> + Sync>(
    py: Python<'py>, data: &Bound<'py, PyArrayDyn<T>>, kernels: &[Vec<f64>], threads: usize,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let (n, nt) = match *data.shape() {
        [x, y, z, t] => ([x, y, z], t),
        _ => return Err(PyValueError::new_err(DATA)),
    };
    if !data.is_c_contiguous() || data.data() as usize % align_of::<T>() != 0 {
        return Err(PyValueError::new_err(DATA));
    }
    if n.contains(&0) {
        return Err(PyValueError::new_err("data: an axis of length 0 cannot be smoothed"));
    }
    let input = data.try_readonly().map_err(|e| PyValueError::new_err(e.to_string()))?;
    // numpy makes the output, so too little memory is its MemoryError
    let out = py
        .import_bound("numpy")?
        .call_method1("zeros", ((n[0], n[1], n[2], nt),))?
        .downcast_into::<PyArray4<f64>>()?;
    if nt == 0 {
        return Ok(out);
    }
    let from = input.as_slice()?;
    // SAFETY: the array was made above and nothing else refers to it.
    let to = unsafe { out.as_slice_mut()? };
    let done = py.allow_threads(|| {
        catch_unwind(AssertUnwindSafe(|| run(from, n, nt, to, kernels, threads)))
    });
    match done {
        Ok(true) => Ok(out),
        Ok(false) => Err(PyMemoryError::new_err("no memory for the smoothing")),
        Err(_) => Err(PyRuntimeError::new_err("the smoothing failed")),
    }
}

/// The values of one kernel: a sequence of real numbers with one axis, as numpy reads it.
/// None for anything else (a number, None, text, more axes, uneven rows, complex numbers).
fn kernel(value: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    let np = value.py().import_bound("numpy").ok()?;
    let array = np.call_method1("asarray", (value,)).ok()?;
    let axes: usize = array.getattr("ndim").ok()?.extract().ok()?;
    let kind: String = array.getattr("dtype").ok()?.getattr("kind").ok()?.extract().ok()?;
    if axes != 1 || !["f", "i", "u", "b"].contains(&kind.as_str()) {
        return None;
    }
    // a copy: contiguous, aligned and in the byte order of the machine
    let copy = np.call_method1("array", (array, "float64")).ok()?;
    copy.downcast_into::<PyArray1<f64>>().ok()?.to_vec().ok()
}

/// The three kernels, or the ValueError that says what is wrong with them.
fn three_kernels(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let three = || PyValueError::new_err("kernels: expected three, for x, y and z");
    // the length first: a long sequence is not read
    if value.len().map_err(|_| three())? != 3 {
        return Err(three());
    }
    let items: Vec<Bound<'_, PyAny>> = value.extract().map_err(|_| three())?;
    if items.len() != 3 {
        return Err(three());
    }
    let mut kernels = Vec::with_capacity(3);
    for item in &items {
        let values = kernel(item)
            .ok_or_else(|| PyValueError::new_err("kernels: each is a 1D sequence of real numbers"))?;
        if values.len() % 2 == 0 {
            return Err(PyValueError::new_err("kernels: each needs an odd number of values"));
        }
        kernels.push(values);
    }
    Ok(kernels)
}

/// Smooth a C-ordered 4D array (x, y, z, t) of float32 or float64 with one kernel for each of x, y and z
/// on up to `threads` threads; returns a new float64 array. A wrong value of an argument is a ValueError.
///
/// `data` must be C-contiguous and aligned; any other array is refused with a ValueError, not copied.
/// numpy's floating-point error settings (np.errstate, np.seterr) and its RuntimeWarnings are not
/// followed: infinities of both signs side by side give NaN, the same value as numpy, without a message.
#[pyfunction]
#[pyo3(signature = (data, kernels, threads))]
fn smooth<'py>(
    py: Python<'py>, data: &Bound<'py, PyAny>, kernels: &Bound<'py, PyAny>, threads: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray4<f64>>> {
    let kernels = three_kernels(kernels)?;
    let threads: i64 = threads
        .extract()
        .map_err(|_| PyValueError::new_err("threads: expected a whole number that fits 64 bits"))?;
    if threads < 1 {
        return Err(PyValueError::new_err("threads: expected at least 1"));
    }
    let threads = usize::try_from(threads).unwrap_or(usize::MAX);
    if let Ok(array) = data.downcast::<PyArrayDyn<f32>>() {
        smooth_typed(py, array, &kernels, threads)
    } else if let Ok(array) = data.downcast::<PyArrayDyn<f64>>() {
        smooth_typed(py, array, &kernels, threads)
    } else {
        Err(PyValueError::new_err(DATA))
    }
}

/// The version as Python writes it: "0.2.0-rc.1" is "0.2.0rc1".
fn version() -> String {
    match env!("CARGO_PKG_VERSION").split_once('-') {
        Some((release, pre)) => format!("{}{}", release, pre.replace('.', "")),
        None => env!("CARGO_PKG_VERSION").to_string(),
    }
}

/// One file inside the package, imported as `brkraw_fmri._accel`.
#[pymodule]
fn _accel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(smooth, m)?)?;
    m.add_function(wrap_pyfunction!(file_smoothing::smooth_file, m)?)?;
    m.add_function(wrap_pyfunction!(motion::realign_file, m)?)?;
    m.add_function(wrap_pyfunction!(distortion::estimate_field, m)?)?;
    m.add_function(wrap_pyfunction!(distortion::unwarp, m)?)?;
    m.add_function(wrap_pyfunction!(clean::clean_file, m)?)?;
    m.add_function(wrap_pyfunction!(held::time_stats, m)?)?;
    m.add_function(wrap_pyfunction!(held::signals, m)?)?;
    m.add("__version__", version())?;
    Ok(())
}
