//! Distortion of an EPI series, corrected from a pair of scans with opposite phase blips.
//!
//! The model of a reversed pair (Andersson, Skare and Ashburner 2003; Holland, Kuperman and Dale 2010;
//! Ruthotto et al. 2012): one field d, in voxels along the phase axis, moves the signal by +d in the first
//! image and by -d in the second, and the intensity changes with (1 + dd/dy) and (1 - dd/dy). The field
//! is the least squares fit of the difference of the two corrected images with a smoothness term, found by
//! Gauss-Newton from strongly to not smoothed images. Written from the model; no code is taken from
//! another program.
//!
//! Inside this file an image is (u, v, y) with y the phase axis, so each phase line is contiguous. All
//! sums over an image are added in the order of fixed slabs: the result does not depend on the threads.
use std::mem::align_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

use numpy::{PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::{along, scratch};

/// The part of the 99th percentile above which a voxel counts as signal.
const SIGNAL: f64 = 0.15;
/// Added to the diagonal of the equations, so that they stay definite where there is no signal.
const DAMPING: f64 = 1e-6;
/// The number of groups of x slabs of a series; the progress is reported after each.
const GROUPS: usize = 20;

enum Fail {
    Memory,
    Signal,
    Python(PyErr),
}

impl From<PyErr> for Fail {
    fn from(error: PyErr) -> Self {
        Fail::Python(error)
    }
}

impl From<Fail> for PyErr {
    fn from(fail: Fail) -> Self {
        match fail {
            Fail::Memory => PyMemoryError::new_err("no memory for the distortion correction"),
            Fail::Signal => PyValueError::new_err("the two images hold no signal"),
            Fail::Python(error) => error,
        }
    }
}

fn zeros(len: usize) -> Result<Vec<f64>, Fail> {
    scratch(len).ok_or(Fail::Memory)
}

/// Run `f` for every item on up to `threads` threads.
fn each<T, I, F>(threads: usize, items: I, f: F)
where
    I: Iterator<Item = T> + Send,
    F: Fn(T) + Sync,
{
    let items = Mutex::new(items);
    let work = || loop {
        let next = items.lock().unwrap().next();
        match next {
            Some(item) => f(item),
            None => break,
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            if std::thread::Builder::new().spawn_scoped(scope, &work).is_err() {
                break; // the system gives no more threads: those that run do the work
            }
        }
        work();
    });
}

/// The sum of `f` over the slabs 0..n, added in the order of the slabs.
fn total<F: Fn(usize) -> f64 + Sync>(threads: usize, n: usize, f: F) -> f64 {
    let mut parts = vec![0.0; n];
    each(threads, parts.iter_mut().enumerate(), |(i, part)| *part = f(i));
    parts.iter().sum()
}

#[derive(Clone, Copy)]
struct Grid {
    nu: usize,
    nv: usize,
    ny: usize,
}

impl Grid {
    fn len(&self) -> usize {
        self.nu * self.nv * self.ny
    }
    /// The voxels of one u slab.
    fn slab(&self) -> usize {
        self.nv * self.ny
    }
}

/// The four neighbors of the position `p` on a line of `n` voxels (edges replicated), their cubic
/// convolution weights (Keys, a = -0.5), the derivatives of the weights by `p`, and whether `p` is
/// inside the line. Outside it the value of the edge is taken.
fn cubic(p: f64, n: usize) -> ([usize; 4], [f64; 4], [f64; 4], bool) {
    let last = (n - 1) as f64;
    let inside = p >= 0.0 && p <= last;
    let p = p.max(0.0).min(last);
    let i = p.floor() as usize;
    let t = p - i as f64;
    let at = [i.saturating_sub(1), i, (i + 1).min(n - 1), (i + 2).min(n - 1)];
    let w = [
        ((-0.5 * t + 1.0) * t - 0.5) * t,
        (1.5 * t - 2.5) * t * t + 1.0,
        ((-1.5 * t + 2.0) * t + 0.5) * t,
        (0.5 * t - 0.5) * t * t,
    ];
    let dw = [
        (-1.5 * t + 2.0) * t - 0.5,
        (4.5 * t - 5.0) * t,
        (-4.5 * t + 4.0) * t + 0.5,
        (1.5 * t - 1.0) * t,
    ];
    (at, w, dw, inside)
}

/// The value of a line at `p` and its derivative.
fn sample(line: &[f64], p: f64) -> (f64, f64) {
    let (at, w, dw, inside) = cubic(p, line.len());
    let (mut value, mut slope) = (0.0, 0.0);
    for k in 0..4 {
        value += w[k] * line[at[k]];
        slope += dw[k] * line[at[k]];
    }
    (value, if inside { slope } else { 0.0 })
}

/// The derivative along a line: central differences, one-sided at the two ends.
#[inline]
fn derivative(d: &[f64], y: usize) -> f64 {
    let n = d.len();
    if y == 0 {
        d[1] - d[0]
    } else if y == n - 1 {
        d[n - 1] - d[n - 2]
    } else {
        0.5 * (d[y + 1] - d[y - 1])
    }
}

/// The transpose of `derivative`, added to `out`.
fn add_transposed(w: &[f64], out: &mut [f64]) {
    let n = w.len();
    out[1] += w[0];
    out[0] -= w[0];
    for k in 1..n - 1 {
        out[k + 1] += 0.5 * w[k];
        out[k - 1] -= 0.5 * w[k];
    }
    out[n - 1] += w[n - 1];
    out[n - 2] -= w[n - 1];
}

/// The difference `r` of the two corrected images at the field `d`, and its linearization
/// r(d + h) = r + a h + b dh/dy.
fn residual(g: Grid, first: &[f64], second: &[f64], d: &[f64], r: &mut [f64], a: &mut [f64], b: &mut [f64], threads: usize) {
    let slab = g.slab();
    let items = r.chunks_mut(slab).zip(a.chunks_mut(slab)).zip(b.chunks_mut(slab)).enumerate();
    each(threads, items, |(u, ((r, a), b))| {
        for v in 0..g.nv {
            let at = u * slab + v * g.ny;
            let (one, two, d) = (&first[at..at + g.ny], &second[at..at + g.ny], &d[at..at + g.ny]);
            for y in 0..g.ny {
                let (v1, g1) = sample(one, y as f64 + d[y]);
                let (v2, g2) = sample(two, y as f64 - d[y]);
                let dd = derivative(d, y);
                let i = v * g.ny + y;
                r[i] = v1 * (1.0 + dd) - v2 * (1.0 - dd);
                a[i] = g1 * (1.0 + dd) + g2 * (1.0 - dd);
                b[i] = v1 + v2;
            }
        }
    });
}

/// The sum of the squared residual and of the weighted squared differences of neighbors.
fn cost(g: Grid, r: &[f64], d: &[f64], weight: f64, threads: usize) -> f64 {
    let slab = g.slab();
    total(threads, g.nu, |u| {
        let (mut data, mut smooth) = (0.0, 0.0);
        for v in 0..g.nv {
            for y in 0..g.ny {
                let i = u * slab + v * g.ny + y;
                data += r[i] * r[i];
                if y + 1 < g.ny {
                    smooth += (d[i + 1] - d[i]) * (d[i + 1] - d[i]);
                }
                if v + 1 < g.nv {
                    smooth += (d[i + g.ny] - d[i]) * (d[i + g.ny] - d[i]);
                }
                if u + 1 < g.nu {
                    smooth += (d[i + slab] - d[i]) * (d[i + slab] - d[i]);
                }
            }
        }
        data + weight * smooth
    })
}

/// The sum over the neighbors of x[i] - x[neighbor], and the number of neighbors.
#[inline]
fn laplace(g: Grid, x: &[f64], u: usize, v: usize, y: usize) -> (f64, f64) {
    let slab = g.slab();
    let i = u * slab + v * g.ny + y;
    let c = x[i];
    let (mut sum, mut count) = (0.0, 0.0);
    // an index out of the image is never read: x[j] only when the neighbor is there
    let mut add = |present: bool, j: usize| {
        if present {
            sum += c - x[j];
            count += 1.0;
        }
    };
    add(u > 0, i.wrapping_sub(slab));
    add(u + 1 < g.nu, i + slab);
    add(v > 0, i.wrapping_sub(g.ny));
    add(v + 1 < g.nv, i + g.ny);
    add(y > 0, i.wrapping_sub(1));
    add(y + 1 < g.ny, i + 1);
    (sum, count)
}

/// The gradient J'r + weight L d and the diagonal of J'J + weight L.
#[allow(clippy::too_many_arguments)]
fn equations(
    g: Grid, r: &[f64], a: &[f64], b: &[f64], d: &[f64], weight: f64, grad: &mut [f64], diag: &mut [f64], threads: usize,
) {
    let slab = g.slab();
    let items = grad.chunks_mut(slab).zip(diag.chunks_mut(slab)).enumerate();
    each(threads, items, |(u, (grad, diag))| {
        let mut br = vec![0.0; g.ny];
        for v in 0..g.nv {
            let at = u * slab + v * g.ny;
            let n = g.ny;
            let grad = &mut grad[v * n..(v + 1) * n];
            let diag = &mut diag[v * n..(v + 1) * n];
            for y in 0..n {
                let (sum, count) = laplace(g, d, u, v, y);
                grad[y] = a[at + y] * r[at + y] + weight * sum;
                diag[y] = weight * count + DAMPING;
                br[y] = b[at + y] * r[at + y];
            }
            add_transposed(&br, grad);
            // one row k of J after the other: its entries, squared, go to their columns
            let (a, b) = (&a[at..at + n], &b[at..at + n]);
            let square = |x: f64| x * x;
            diag[0] += square(a[0] - b[0]);
            diag[1] += square(b[0]);
            for k in 1..n - 1 {
                diag[k] += square(a[k]);
                diag[k - 1] += square(0.5 * b[k]);
                diag[k + 1] += square(0.5 * b[k]);
            }
            diag[n - 1] += square(a[n - 1] + b[n - 1]);
            diag[n - 2] += square(b[n - 1]);
        }
    });
}

/// out = (J'J + weight L + damping) x.
fn apply(g: Grid, a: &[f64], b: &[f64], x: &[f64], weight: f64, out: &mut [f64], threads: usize) {
    let slab = g.slab();
    each(threads, out.chunks_mut(slab).enumerate(), |(u, out)| {
        let mut bw = vec![0.0; g.ny];
        for v in 0..g.nv {
            let at = u * slab + v * g.ny;
            let line = &x[at..at + g.ny];
            let out = &mut out[v * g.ny..(v + 1) * g.ny];
            for y in 0..g.ny {
                let w = a[at + y] * line[y] + b[at + y] * derivative(line, y);
                let (sum, _) = laplace(g, x, u, v, y);
                out[y] = a[at + y] * w + weight * sum + DAMPING * line[y];
                bw[y] = b[at + y] * w;
            }
            add_transposed(&bw, out);
        }
    });
}

fn dot(g: Grid, x: &[f64], y: &[f64], threads: usize) -> f64 {
    let slab = g.slab();
    total(threads, g.nu, |u| {
        let range = u * slab..(u + 1) * slab;
        x[range.clone()].iter().zip(&y[range]).map(|(a, b)| a * b).sum()
    })
}

/// Keep every difference of neighbors on a phase line within `most`, so 1 +/- dd/dy stays above 0.
/// The mean of a forward and a backward pass: it treats d and -d alike.
fn limit(g: Grid, d: &mut [f64], most: f64) {
    let mut forward = vec![0.0; g.ny];
    let mut backward = vec![0.0; g.ny];
    for line in d.chunks_mut(g.ny) {
        if line.windows(2).all(|p| (p[1] - p[0]).abs() <= most) {
            continue;
        }
        forward.copy_from_slice(line);
        backward.copy_from_slice(line);
        for y in 1..g.ny {
            forward[y] = forward[y].max(forward[y - 1] - most).min(forward[y - 1] + most);
        }
        for y in (0..g.ny - 1).rev() {
            backward[y] = backward[y].max(backward[y + 1] - most).min(backward[y + 1] + most);
        }
        for y in 0..g.ny {
            line[y] = 0.5 * (forward[y] + backward[y]);
        }
    }
}

/// `image` smoothed along u, v and y with a Gaussian of `sigma` voxels, edges replicated.
fn smoothed(g: Grid, image: &[f64], sigma: f64) -> Result<Vec<f64>, Fail> {
    let mut out = zeros(g.len())?;
    out.copy_from_slice(image);
    if sigma <= 0.0 {
        return Ok(out);
    }
    let radius = (4.0 * sigma).ceil().max(1.0) as i64;
    let mut kernel: Vec<f64> = (-radius..=radius).map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp()).collect();
    let sum: f64 = kernel.iter().sum();
    kernel.iter_mut().for_each(|k| *k /= sum);
    let mut other = zeros(g.len())?;
    let n = [g.nu, g.nv, g.ny];
    along(&out, &mut other, n, 1, 0, &kernel);
    along(&other, &mut out, n, 1, 1, &kernel);
    along(&out, &mut other, n, 1, 2, &kernel);
    Ok(other)
}

/// The mean of the voxels of signal of the mean of the two images; None without signal.
fn level(first: &[f64], second: &[f64]) -> Option<f64> {
    let both: Vec<f64> = first.iter().zip(second).map(|(a, b)| 0.5 * (a + b)).collect();
    let mut sorted = both.clone();
    sorted.sort_by(f64::total_cmp);
    let threshold = SIGNAL * sorted[(sorted.len() - 1) * 99 / 100];
    let (mut sum, mut count) = (0.0, 0usize);
    for &value in both.iter().filter(|&&value| value > threshold) {
        sum += value;
        count += 1;
    }
    let mean = sum / count as f64;
    (count > 0 && mean.is_finite() && mean > 0.0).then_some(mean)
}

struct Settings {
    sigmas: Vec<f64>,
    weight: f64,
    iterations: usize,
    cg_iterations: usize,
    cg_tolerance: f64,
    largest_slope: f64,
}

fn report(progress: &Option<PyObject>, fraction: f64) -> Result<(), Fail> {
    Python::with_gil(|py| {
        py.check_signals()?;
        if let Some(callback) = progress {
            callback.call1(py, (fraction,))?;
        }
        Ok::<(), PyErr>(())
    })?;
    Ok(())
}

fn solve(
    g: Grid, mut first: Vec<f64>, mut second: Vec<f64>, s: &Settings, threads: usize, progress: &Option<PyObject>,
) -> Result<Vec<f64>, Fail> {
    let mean = level(&first, &second).ok_or(Fail::Signal)?;
    first.iter_mut().for_each(|value| *value /= mean);
    second.iter_mut().for_each(|value| *value /= mean);
    let n = g.len();
    let mut d = zeros(n)?;
    let (mut r, mut a, mut b) = (zeros(n)?, zeros(n)?, zeros(n)?);
    let (mut rt, mut at, mut bt) = (zeros(n)?, zeros(n)?, zeros(n)?);
    let (mut grad, mut diag, mut trial) = (zeros(n)?, zeros(n)?, zeros(n)?);
    let (mut x, mut rest, mut z, mut p, mut hp) = (zeros(n)?, zeros(n)?, zeros(n)?, zeros(n)?, zeros(n)?);
    let steps = (s.sigmas.len() * s.iterations) as f64;
    for (number, &sigma) in s.sigmas.iter().enumerate() {
        let one = smoothed(g, &first, sigma)?;
        let two = smoothed(g, &second, sigma)?;
        residual(g, &one, &two, &d, &mut r, &mut a, &mut b, threads);
        let mut now = cost(g, &r, &d, s.weight, threads);
        for iteration in 0..s.iterations {
            report(progress, (number * s.iterations + iteration) as f64 / steps)?;
            equations(g, &r, &a, &b, &d, s.weight, &mut grad, &mut diag, threads);
            // preconditioned conjugate gradients for (J'J + weight L) x = -grad
            x.fill(0.0);
            for i in 0..n {
                rest[i] = -grad[i];
                z[i] = rest[i] / diag[i];
                p[i] = z[i];
            }
            let mut rz = dot(g, &rest, &z, threads);
            let start = dot(g, &rest, &rest, threads).sqrt();
            for _ in 0..s.cg_iterations {
                if !(rz > 0.0) {
                    break;
                }
                apply(g, &a, &b, &p, s.weight, &mut hp, threads);
                let curve = dot(g, &p, &hp, threads);
                if !(curve > 0.0) {
                    break;
                }
                let step = rz / curve;
                for i in 0..n {
                    x[i] += step * p[i];
                    rest[i] -= step * hp[i];
                }
                if dot(g, &rest, &rest, threads).sqrt() <= s.cg_tolerance * start {
                    break;
                }
                for i in 0..n {
                    z[i] = rest[i] / diag[i];
                }
                let next = dot(g, &rest, &z, threads);
                let keep = next / rz;
                for i in 0..n {
                    p[i] = z[i] + keep * p[i];
                }
                rz = next;
            }
            // the step, halved until the cost falls
            let mut length = 1.0;
            let mut found = None;
            for _ in 0..8 {
                for i in 0..n {
                    trial[i] = d[i] + length * x[i];
                }
                limit(g, &mut trial, s.largest_slope);
                residual(g, &one, &two, &trial, &mut rt, &mut at, &mut bt, threads);
                let next = cost(g, &rt, &trial, s.weight, threads);
                if next < now {
                    found = Some(next);
                    break;
                }
                length *= 0.5;
            }
            let next = match found {
                Some(next) => next,
                None => break,
            };
            let gain = (now - next) / now;
            let change = d.iter().zip(&trial).fold(0.0f64, |most, (a, b)| most.max((a - b).abs()));
            d.copy_from_slice(&trial);
            std::mem::swap(&mut r, &mut rt);
            std::mem::swap(&mut a, &mut at);
            std::mem::swap(&mut b, &mut bt);
            now = next;
            if gain < 1e-3 || change < 0.01 {
                break;
            }
        }
    }
    report(progress, 1.0)?;
    Ok(d)
}

/// The grid with `axis` last, and the steps of u, v and y in the C-ordered array of the shape `n`.
fn layout(n: [usize; 3], axis: usize) -> (Grid, [usize; 3]) {
    let step = [n[1] * n[2], n[2], 1];
    let (u, v) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    (Grid { nu: n[u], nv: n[v], ny: n[axis] }, [step[u], step[v], step[axis]])
}

fn check_axis(n: [usize; 3], axis: usize) -> PyResult<()> {
    if axis > 2 {
        return Err(PyValueError::new_err("axis: expected 0, 1 or 2"));
    }
    if n.contains(&0) || n[axis] < 4 {
        return Err(PyValueError::new_err("the phase axis needs at least 4 voxels, the others at least 1"));
    }
    Ok(())
}

/// The displacement field, in voxels of `first` along `axis`, from the two C-ordered float64 mean images
/// of a reversed pair: `first` holds the signal d voxels toward the higher index, `second` d voxels toward
/// the lower. `progress` is called with a fraction before each iteration; what it raises ends the work.
#[pyfunction]
#[pyo3(signature = (first, second, axis, sigmas, smoothness, iterations, cg_iterations, cg_tolerance, largest_slope, threads, progress=None))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_field<'py>(
    py: Python<'py>, first: PyReadonlyArray3<'py, f64>, second: PyReadonlyArray3<'py, f64>, axis: usize,
    sigmas: Vec<f64>, smoothness: f64, iterations: usize, cg_iterations: usize, cg_tolerance: f64,
    largest_slope: f64, threads: usize, progress: Option<PyObject>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let n = match *first.shape() {
        [x, y, z] => [x, y, z],
        _ => return Err(PyValueError::new_err("first: expected a 3D array")),
    };
    if second.shape() != first.shape() {
        return Err(PyValueError::new_err("the two images differ in shape"));
    }
    if !first.is_c_contiguous() || !second.is_c_contiguous() {
        return Err(PyValueError::new_err("the images must be C-ordered"));
    }
    check_axis(n, axis)?;
    if sigmas.is_empty() || iterations == 0 {
        return Err(PyValueError::new_err("sigmas and iterations must not be empty or 0"));
    }
    let settings = Settings { sigmas, weight: smoothness, iterations, cg_iterations, cg_tolerance, largest_slope };
    let (g, [su, sv, sy]) = layout(n, axis);
    let place = move |i: usize| (i / g.slab()) * su + (i / g.ny % g.nv) * sv + (i % g.ny) * sy;
    let (one, two) = (first.as_slice()?, second.as_slice()?);
    let mut a = zeros(g.len()).map_err(PyErr::from)?;
    let mut b = zeros(g.len()).map_err(PyErr::from)?;
    for i in 0..g.len() {
        a[i] = one[place(i)];
        b[i] = two[place(i)];
    }
    let done = py.allow_threads(|| {
        catch_unwind(AssertUnwindSafe(|| solve(g, a, b, &settings, threads.max(1), &progress)))
    });
    let field = done.map_err(|_| PyRuntimeError::new_err("the estimate of the field failed"))??;
    let out = py
        .import_bound("numpy")?
        .call_method1("zeros", ((n[0], n[1], n[2]),))?
        .downcast_into::<PyArray3<f64>>()?;
    // SAFETY: the array was made above and nothing else refers to it.
    let to = unsafe { out.as_slice_mut()? };
    for (i, &value) in field.iter().enumerate() {
        to[place(i)] = value;
    }
    Ok(out)
}

/// For each voxel of one x slab: where its four samples begin in the series, and their weights, the
/// change of intensity (1 + sign dd/dy) included.
fn plan(n: [usize; 3], nt: usize, field: &[f64], x: usize, axis: usize, sign: f64) -> Vec<([usize; 4], [f64; 4])> {
    let step = [n[1] * n[2], n[2], 1];
    let mut out = Vec::with_capacity(n[1] * n[2]);
    for y in 0..n[1] {
        for z in 0..n[2] {
            let at = x * step[0] + y * step[1] + z;
            let here = [x, y, z][axis];
            let start = at - here * step[axis];
            let d = |k: usize| field[start + k * step[axis]];
            let last = n[axis] - 1;
            let slope = if here == 0 {
                d(1) - d(0)
            } else if here == last {
                d(last) - d(last - 1)
            } else {
                0.5 * (d(here + 1) - d(here - 1))
            };
            let (from, mut w, _, _) = cubic(here as f64 + sign * field[at], n[axis]);
            let gain = 1.0 + sign * slope;
            w.iter_mut().for_each(|w| *w *= gain);
            out.push((from.map(|k| (start + k * step[axis]) * nt), w));
        }
    }
    out
}

/// Correct a C-ordered float32 series (x, y, z, t) with the field (x, y, z) along `axis`: each volume is
/// sampled at y + sign * d with cubic convolution along that axis only and multiplied by 1 + sign * dd/dy.
/// `sign` is 1 for the scan the field is written for and -1 for the reversed one.
#[pyfunction]
#[pyo3(signature = (data, field, axis, sign, threads, progress=None))]
pub fn unwarp<'py>(
    py: Python<'py>, data: PyReadonlyArray4<'py, f32>, field: PyReadonlyArray3<'py, f64>, axis: usize, sign: f64,
    threads: usize, progress: Option<PyObject>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let (n, nt) = match *data.shape() {
        [x, y, z, t] => ([x, y, z], t),
        _ => return Err(PyValueError::new_err("data: expected a 4D array")),
    };
    if field.shape() != &data.shape()[..3] {
        return Err(PyValueError::new_err("the field and the data differ in shape"));
    }
    if !data.is_c_contiguous() || !field.is_c_contiguous() || data.data() as usize % align_of::<f32>() != 0 {
        return Err(PyValueError::new_err("data and field must be C-ordered"));
    }
    check_axis(n, axis)?;
    if nt == 0 {
        return Err(PyValueError::new_err("data: no volume"));
    }
    let out = py
        .import_bound("numpy")?
        .call_method1("zeros", ((n[0], n[1], n[2], nt), "float32"))?
        .downcast_into::<PyArray4<f32>>()?;
    let (from, d) = (data.as_slice()?, field.as_slice()?);
    // SAFETY: the array was made above and nothing else refers to it.
    let to = unsafe { out.as_slice_mut()? };
    let slab = n[1] * n[2] * nt;
    let group = (n[0] - 1) / GROUPS + 1;
    let done = py.allow_threads(|| {
        catch_unwind(AssertUnwindSafe(|| -> Result<(), Fail> {
            for (number, slabs) in to.chunks_mut(group * slab).enumerate() {
                let items = slabs.chunks_mut(slab).enumerate();
                each(threads.max(1), items, |(i, out)| {
                    let x = number * group + i;
                    for (series, (at, w)) in out.chunks_mut(nt).zip(plan(n, nt, d, x, axis, sign)) {
                        let [one, two, three, four] = at.map(|k| &from[k..k + nt]);
                        let values = one.iter().zip(two).zip(three).zip(four);
                        for (value, (((&a, &b), &c), &e)) in series.iter_mut().zip(values) {
                            let sum = w[0] * a as f64 + w[1] * b as f64 + w[2] * c as f64 + w[3] * e as f64;
                            *value = sum as f32;
                        }
                    }
                });
                report(&progress, ((number + 1) * group).min(n[0]) as f64 / n[0] as f64)?;
            }
            Ok(())
        }))
    });
    done.map_err(|_| PyRuntimeError::new_err("the correction failed"))??;
    Ok(out)
}
