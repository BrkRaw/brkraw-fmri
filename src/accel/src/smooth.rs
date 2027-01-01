//! File smoothing shares the array kernel, with one volume per worker.
use crate::{along, held, three_kernels};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;

#[pyfunction]
#[pyo3(signature = (source, out, kernels, threads, progress=None, first=0, floating=false))]
#[allow(clippy::too_many_arguments)]
pub fn smooth_file(
    py: Python<'_>, source: PathBuf, out: PathBuf, kernels: &Bound<'_, PyAny>,
    threads: usize, progress: Option<PyObject>, first: usize, floating: bool,
) -> PyResult<()> {
    let kernels = three_kernels(kernels)?;
    for k in &kernels {
        if k.iter().any(|&v| !v.is_finite() || v < 0.0) || (k.iter().sum::<f64>() - 1.0).abs() > 1e-10 {
            return Err(PyValueError::new_err("Expected normalized, nonnegative smoothing kernels"));
        }
    }
    held::run(py, source, out, first, floating, threads, progress, |job, output| {
        let scale = if floating { job.float_header()? } else { job.scan(None, None)?.0 };
        output.header(&scale)?;
        job.blocks(1, |t, _| {
            let mut a = job.read(t)?;
            let mut b = held::buffer(job.len(), 0.0)?;
            for (axis, kernel) in kernels.iter().enumerate() {
                job.check()?;
                if kernel.len() > 1 {
                    along(&a, &mut b, job.n, 1, axis, kernel);
                    std::mem::swap(&mut a, &mut b);
                }
            }
            output.write(job, &scale, t, &a)?;
            Ok(Vec::<()>::new())
        })?;
        Ok(())
    })
}
