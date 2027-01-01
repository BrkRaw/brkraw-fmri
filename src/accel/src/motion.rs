//! Inverse compositional registration. See motion.py for the conventions.
//! Geometry and the solve are double precision. Samples in the fit use f32.
use crate::held::{self, buffer, Job, Output, Point, Shape};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;

type Params = [f64; 6];
type Matrix = [Params; 6];
type Rotation = [Point; 3];
const MIN: usize = 20;
const ZERO: Params = [0.0; 6];

fn rotation(p: Params) -> Rotation {
    let (sx, cx) = p[3].sin_cos();
    let (sy, cy) = p[4].sin_cos();
    let (sz, cz) = p[5].sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn compose_inverse(p: Params, d: Params) -> Params {
    let (r, delta) = (rotation(p), rotation(d));
    let inv: Point = std::array::from_fn(|i| -(delta[0][i] * d[0] + delta[1][i] * d[1] + delta[2][i] * d[2]));
    let result: Rotation = r.map(|row| delta.map(|col| dot(row, col)));
    [
        dot(r[0], inv) + p[0], dot(r[1], inv) + p[1], dot(r[2], inv) + p[2],
        result[2][1].atan2(result[2][2]), (-result[2][0]).clamp(-1.0, 1.0).asin(),
        result[1][0].atan2(result[0][0]),
    ]
}

#[derive(Clone, Copy)]
struct Grid {
    n: Shape,
    vox: Point,
    mid: Point,
    strides: Shape,
}

impl Grid {
    fn new(n: Shape, vox: Point) -> Self {
        let steps = [n[1] * n[2], n[2], 1];
        Self {
            n, vox, mid: n.map(|s| (s - 1) as f64 / 2.0),
            strides: std::array::from_fn(|a| if n[a] == 1 { 0 } else { steps[a] }),
        }
    }

    fn index(self, i: usize) -> Shape {
        [i / (self.n[1] * self.n[2]), i / self.n[2] % self.n[1], i % self.n[2]]
    }

    fn mm(self, index: Shape) -> Point {
        std::array::from_fn(|a| (index[a] as f64 - self.mid[a]) * self.vox[a])
    }

    fn transform(self, p: Params) -> [[f64; 4]; 3] {
        let r = rotation(p);
        std::array::from_fn(|a| {
            let [x, y, z] = r[a].map(|v| v / self.vox[a]);
            [x, y, z, p[a] / self.vox[a] + self.mid[a]]
        })
    }
}

// Use exactly the same nesting and intermediate precision as motion._sample.
macro_rules! sampling {
    ($name:ident, $real:ty) => {
        #[inline]
        fn $name(grid: Grid, vol: &[$real], c: [$real; 3]) -> $real {
            let mut base = 0;
            let mut f = [0.0; 3];
            for a in 0..3 {
                let i = (c[a] as usize).min(grid.n[a].saturating_sub(2));
                base = base * grid.n[a] + i;
                f[a] = c[a] - i as $real;
            }
            let [sx, sy, sz] = grid.strides;
            let line = |offset: usize| {
                let a = vol[base + offset];
                a + (vol[base + offset + sz] - a) * f[2]
            };
            let plane = |offset: usize| {
                let a = line(offset);
                a + (line(offset + sy) - a) * f[1]
            };
            let a = plane(0);
            a + (plane(sx) - a) * f[0]
        }
    };
}
sampling!(sample, f32);
sampling!(resample, f64);

fn downsample<T: Copy>(v: &[f64], n: Shape, f: usize) -> PyResult<Vec<T>>
where T: FromValue {
    let [nx, ny, nz] = n.map(|s| s / f);
    let mut out = buffer(nx * ny * nz, T::value(0.0))?;
    if f == 1 {
        for (a, &b) in out.iter_mut().zip(v) {
            *a = T::value(b);
        }
        return Ok(out);
    }
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let mut sum = 0.0;
                for i in x * f..(x + 1) * f {
                    for j in y * f..(y + 1) * f {
                        let at = (i * n[1] + j) * n[2] + z * f;
                        sum += v[at..at + f].iter().sum::<f64>();
                    }
                }
                out[(x * ny + y) * nz + z] = T::value(sum / (f * f * f) as f64);
            }
        }
    }
    Ok(out)
}

trait FromValue {
    fn value(v: f64) -> Self;
}
impl FromValue for f64 {
    fn value(v: f64) -> Self { v }
}
impl FromValue for f32 {
    fn value(v: f64) -> Self { v as f32 }
}

fn dilate(grid: Grid, mask: &mut [bool], radius: usize) -> PyResult<()> {
    let mut grown = buffer(mask.len(), false)?;
    for _ in 0..radius {
        for a in 0..3 {
            let step = grid.strides[a];
            for i in 0..mask.len() {
                let k = grid.index(i)[a];
                grown[i] = mask[i] || (k > 0 && mask[i - step])
                    || (k + 1 < grid.n[a] && mask[i + step]);
            }
            mask.copy_from_slice(&grown);
        }
    }
    Ok(())
}

fn foreground(grid: Grid, image: &[f64]) -> PyResult<Vec<bool>> {
    let mut values = buffer(image.len(), 0.0)?;
    values.copy_from_slice(image);
    let (lo, hi) = (held::percentile(&mut values, 0.01), held::percentile(&mut values, 0.99));
    let mut sel = buffer(image.len(), false)?;
    for (m, &v) in sel.iter_mut().zip(image) {
        *m = v > lo + 0.1 * (hi - lo);
    }
    dilate(grid, &mut sel, 2)?;
    if sel.iter().filter(|&&m| m).count() < 1000.min(image.len()) {
        sel.fill(true);
    }
    Ok(sel)
}

#[derive(Clone, Copy, Default)]
struct Voxel {
    x: [f32; 3],
    target: f32,
    j: [f32; 6],
}

struct Level {
    factor: usize,
    grid: Grid,
    points: Vec<Voxel>,
    hessian: Matrix,
    usable: bool,
}

fn gram(h: &mut Matrix, j: [f32; 6], weight: f64) {
    for a in 0..6 {
        for b in 0..=a {
            h[a][b] += j[a] as f64 * (weight * j[b] as f64);
        }
    }
}

impl Level {
    fn prepare(job: &Job, vox: Point, reference: &[f64], mask: Option<&[f64]>, f: usize) -> PyResult<Self> {
        let grid = Grid::new(job.n.map(|v| v / f), vox.map(|v| v * f as f64));
        let mut image = downsample::<f64>(reference, job.n, f)?;
        let mut bad = buffer(image.len(), false)?;
        for (v, flag) in image.iter_mut().zip(&mut bad) {
            if !v.is_finite() {
                *flag = true;
                *v = 0.0;
            }
        }
        let mut sel = if let Some(mask) = mask {
            let mut m = buffer(image.len(), false)?;
            for (v, x) in m.iter_mut().zip(downsample::<f64>(mask, job.n, f)?) {
                *v = x > 0.5;
            }
            m
        } else {
            foreground(grid, &image)?
        };
        if bad.contains(&true) {
            dilate(grid, &mut bad, 1)?;
            for (s, b) in sel.iter_mut().zip(bad) {
                *s &= !b;
            }
        }
        let interior = |i| {
            let index = grid.index(i);
            (0..3).all(|a| grid.n[a] <= 4 || (index[a] > 0 && index[a] + 1 < grid.n[a]))
        };
        let inner = (0..sel.len()).filter(|&i| sel[i] && interior(i)).count();
        let size = if inner >= MIN { inner } else { sel.iter().filter(|&&s| s).count() };
        let mut points = buffer(size, Voxel::default())?;
        let mut hessian = [[0.0; 6]; 6];
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut next = 0;
        for (i, selected) in sel.into_iter().enumerate() {
            if !selected || (inner >= MIN && !interior(i)) {
                continue;
            }
            let index = grid.index(i);
            let [x, y, z] = grid.mm(index);
            let [gx, gy, gz]: Point = std::array::from_fn(|a| {
                let left = if index[a] > 0 { grid.strides[a] } else { 0 };
                let right = if index[a] + 1 < grid.n[a] { grid.strides[a] } else { 0 };
                let span = if left > 0 && right > 0 { 2.0 } else { 1.0 };
                (image[i + right] - image[i - left]) / (span * grid.vox[a])
            });
            let j = [gx, gy, gz, gz * y - gy * z, gx * z - gz * x, gy * x - gx * y].map(|v| v as f32);
            let target = image[i] as f32;
            points[next] = Voxel { x: [x as f32, y as f32, z as f32], target, j };
            gram(&mut hessian, j, 1.0);
            lo = lo.min(target);
            hi = hi.max(target);
            next += 1;
        }
        Ok(Self { factor: f, grid, points, hessian, usable: size >= MIN && hi > lo })
    }

    fn evaluate(&self, flat: &[f32], p: Params, residual: &mut [[f32; 2]]) -> f64 {
        let matrix = self.grid.transform(p).map(|row| row.map(|v| v as f32));
        let top = self.grid.n.map(|s| (s - 1) as f32);
        let (mut cost, mut total) = (0.0, 0.0);
        for (point, pair) in self.points.iter().zip(residual) {
            let [x, y, z] = point.x;
            let mut weight = 1.0f32;
            let coords = std::array::from_fn(|a| {
                let [u, v, w, offset] = matrix[a];
                let c = x * u + y * v + z * w + offset;
                if c < 0.0 || c > top[a] {
                    weight *= (1.0 - 2.0 * (-c).max(c - top[a])).max(0.0);
                }
                c.clamp(-0.5, top[a] + 0.5)
            });
            let r = sample(self.grid, flat, coords) - point.target;
            if r.is_finite() {
                *pair = [weight * r, weight];
                cost += (pair[0] * r) as f64;
                total += weight as f64;
            } else {
                *pair = [0.0; 2];
            }
        }
        if total < MIN as f64 { f64::INFINITY } else { cost / total }
    }

    fn equations(&self, residual: &[[f32; 2]]) -> (Matrix, Params) {
        let mut loss = [[0.0; 6]; 6];
        let mut b = ZERO;
        for (point, &[wr, w]) in self.points.iter().zip(residual) {
            for k in 0..6 {
                b[k] += (point.j[k] * wr) as f64;
            }
            if w < 0.999 {
                gram(&mut loss, point.j, (1.0 - w) as f64);
            }
        }
        let mut h = self.hessian;
        for i in 0..6 {
            for j in 0..=i {
                h[i][j] -= loss[i][j];
                h[j][i] = h[i][j];
            }
        }
        (h, b)
    }
}

fn solve(mut a: Matrix, mut b: Params, damping: f64) -> Option<Params> {
    let max = (0..6).map(|i| a[i][i]).fold(0.0, f64::max);
    if max <= 0.0 {
        return None;
    }
    for i in 0..6 {
        a[i][i] += damping * a[i][i] + 1e-9 * max;
    }
    for i in 0..6 {
        let pivot = (i..6).max_by(|&u, &v| a[u][i].abs().total_cmp(&a[v][i].abs()))?;
        if a[pivot][i] == 0.0 {
            return None;
        }
        a.swap(i, pivot);
        b.swap(i, pivot);
        for j in i + 1..6 {
            let factor = a[j][i] / a[i][i];
            for k in i + 1..6 {
                a[j][k] -= factor * a[i][k];
            }
            b[j] -= factor * b[i];
        }
    }
    for i in (0..6).rev() {
        for j in i + 1..6 {
            b[i] -= a[i][j] * b[j];
        }
        b[i] /= a[i][i];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

#[derive(Clone, Copy)]
struct Fit {
    p: Params,
    iterations: usize,
    cost: f64,
    converged: bool,
}

const EMPTY: Fit = Fit { p: ZERO, iterations: 0, cost: f64::NAN, converged: false };

fn register(
    job: &Job, level: &Level, flat: &[f32], p: Params, max_iter: usize, tol: f64,
) -> PyResult<Fit> {
    let mut residual = buffer(level.points.len(), [0.0; 2])?;
    let mut trial = buffer(level.points.len(), [0.0; 2])?;
    let mut fit = Fit { p, cost: level.evaluate(flat, p, &mut residual), ..EMPTY };
    if !level.usable || !fit.cost.is_finite() {
        return Ok(fit);
    }
    let mut damping = 0.0;
    while fit.iterations < max_iter {
        job.check()?;
        let (h, b) = level.equations(&residual);
        if !(0..6).any(|i| h[i][i] > 0.0) {
            break;
        }
        let mut full = None;
        let mut accepted = false;
        for _ in 0..8 {
            job.check()?;
            if let Some(d) = solve(h, b, damping) {
                let size = *full.get_or_insert_with(|| d.iter().map(|v| v.abs()).fold(0.0, f64::max));
                let candidate = compose_inverse(fit.p, d);
                if size < tol {
                    fit.p = candidate;
                    fit.iterations += 1;
                    fit.converged = true;
                    return Ok(fit);
                }
                let cost = level.evaluate(flat, candidate, &mut trial);
                if cost <= fit.cost * 1.1 {
                    fit.p = candidate;
                    fit.cost = cost;
                    fit.iterations += 1;
                    std::mem::swap(&mut residual, &mut trial);
                    damping = if damping > 1e-2 { damping / 10.0 } else { 0.0 };
                    accepted = true;
                    break;
                }
            }
            damping = (damping * 10.0).max(1e-3);
        }
        if !accepted {
            fit.converged = full.is_some_and(|s| s < 20.0 * tol);
            break;
        }
    }
    Ok(fit)
}

fn estimate(
    job: &Job, levels: &[Level], volume: &[f64], start: Option<Params>, max_iter: usize, tol: f64,
) -> PyResult<Fit> {
    let finest = levels.last().unwrap();
    let mut finite = volume.iter().copied().filter(|x| x.is_finite());
    let first = finite.next();
    if !finest.usable || !finite.any(|x| Some(x) != first) {
        return Ok(EMPTY);
    }
    let mut fit = EMPTY;
    for (i, level) in levels.iter().enumerate() {
        job.check()?;
        let f = level.factor;
        let flat = downsample::<f32>(volume, job.n, f)?;
        if i == 0 {
            if let Some(p) = start {
                let mut tmp = buffer(level.points.len(), [0.0; 2])?;
                if level.evaluate(&flat, p, &mut tmp) < level.evaluate(&flat, ZERO, &mut tmp) {
                    fit.p = p;
                }
            }
        }
        let step = if f == finest.factor { tol } else { tol * 10.0 * f as f64 };
        let previous = fit.iterations;
        fit = register(job, level, &flat, fit.p, max_iter, step)?;
        fit.iterations += previous;
    }
    if !fit.cost.is_finite() {
        fit = Fit { iterations: fit.iterations, ..EMPTY };
    }
    Ok(fit)
}

fn coordinates(transform: &[[f64; 4]; 3], [x, y, z]: Point) -> Point {
    transform.map(|[a, b, c, d]| x * a + y * b + z * c + d)
}

fn beyond(grid: Grid, c: Point) -> f64 {
    (0..3).map(|a| (-c[a]).max(c[a] - (grid.n[a] - 1) as f64)).fold(0.0, f64::max)
}

fn correct(grid: Grid, volume: &[f64], p: Params) -> PyResult<(Vec<f64>, usize)> {
    let matrix = grid.transform(p);
    let mut out = buffer(volume.len(), 0.0)?;
    let mut held = 0;
    for (i, value) in out.iter_mut().enumerate() {
        let mut c = coordinates(&matrix, grid.mm(grid.index(i)));
        if beyond(grid, c) > 0.0 {
            held += 1;
            for a in 0..3 {
                c[a] = c[a].clamp(0.0, (grid.n[a] - 1) as f64);
            }
        }
        *value = resample(grid, volume, c);
    }
    Ok((out, held))
}

// Corner displacements bound the reach of every voxel. Build only the
// requested near x time table, after dropping all registration scratch.
fn edges(job: &Job, grid: Grid, fits: &[(Fit, usize)]) -> PyResult<(Vec<usize>, Vec<bool>)> {
    let mut reach = [0.0f64; 3];
    for (fit, _) in fits {
        let r = rotation(fit.p);
        for corner in 0..8 {
            let x = grid.mm(std::array::from_fn(|a| if corner & (1 << a) == 0 { 0 } else { grid.n[a] - 1 }));
            for a in 0..3 {
                let shift = (dot(r[a], x) + fit.p[a] - x[a]).abs();
                reach[a] = reach[a].max(shift / grid.vox[a] + 1e-6);
            }
        }
    }
    let mut near = Vec::new();
    near.try_reserve_exact(job.len()).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("Edge table too large"))?;
    for i in 0..job.len() {
        let idx = grid.index(i);
        if (0..3).any(|a| (idx[a].min(grid.n[a] - 1 - idx[a]) as f64) < reach[a]) {
            near.push(i);
        }
    }
    let mut far = buffer(near.len() * job.nt, false)?;
    let transforms: Vec<_> = fits.iter().map(|(fit, _)| grid.transform(fit.p)).collect();
    for (&i, row) in near.iter().zip(far.chunks_exact_mut(job.nt)) {
        job.check()?;
        let x = grid.mm(grid.index(i));
        for (flag, matrix) in row.iter_mut().zip(&transforms) {
            *flag = beyond(grid, coordinates(matrix, x)) > 0.5;
        }
    }
    Ok((near, far))
}

struct Options {
    reference: Option<usize>,
    factors: Vec<usize>,
    mask: Option<Vec<bool>>,
    max_iter: usize,
    tol: f64,
}

fn realign(job: &Job, output: &Output, options: Options, vox: Point) -> PyResult<PyObject> {
    if options.reference.is_some_and(|t| t >= job.nt) {
        return Err(PyValueError::new_err("Reference outside the series"));
    }
    if options.mask.as_ref().is_some_and(|m| m.len() != job.len()) {
        return Err(PyValueError::new_err("Mask must match one volume"));
    }
    let grid = Grid::new(job.n, vox);
    let (scale, reference) = job.scan(options.reference, options.mask.as_deref())?;
    output.header(&scale)?;
    let mask = match options.mask {
        Some(m) => {
            let mut values = buffer(m.len(), 0.0)?;
            for (x, flag) in values.iter_mut().zip(m) {
                *x = if flag { 1.0 } else { 0.0 };
            }
            Some(values)
        }
        None => None,
    };
    let mut levels = Vec::new();
    for f in options.factors {
        if f == 0 {
            return Err(PyValueError::new_err("Levels must be positive"));
        }
        if job.n.iter().all(|n| n / f >= 4) {
            job.check()?;
            levels.push(Level::prepare(job, vox, &reference, mask.as_deref(), f)?);
        }
    }
    if levels.is_empty() {
        levels.push(Level::prepare(job, vox, &reference, mask.as_deref(), 1)?);
    }
    drop(reference);
    drop(mask);
    let fits = job.blocks(8, |first, end| {
        let mut chain = Vec::with_capacity(end - first);
        let mut start = None;
        for t in first..end {
            let v = job.read(t)?;
            let fit = estimate(job, &levels, &v, start, options.max_iter, options.tol)?;
            start = fit.converged.then_some(fit.p);
            let (result, held) = correct(grid, &v, fit.p)?;
            output.write(job, &scale, t, &result)?;
            chain.push((fit, held));
        }
        Ok(chain)
    })?;
    drop(levels);
    let (near, far) = edges(job, grid, &fits)?;
    Python::with_gil(|py| {
        let params: Vec<_> = fits.iter().flat_map(|(fit, _)| fit.p).collect();
        let iterations: Vec<_> = fits.iter().map(|(fit, _)| fit.iterations as isize).collect();
        let cost: Vec<_> = fits.iter().map(|(fit, _)| fit.cost).collect();
        let converged: Vec<_> = fits.iter().map(|(fit, _)| fit.converged).collect();
        let held: usize = fits.iter().map(|(_, count)| count).sum();
        let far = PyArray1::from_vec_bound(py, far).reshape([near.len(), job.nt])?;
        Ok((
            PyArray1::from_vec_bound(py, params).reshape([job.nt, 6])?,
            PyArray1::from_vec_bound(py, iterations),
            PyArray1::from_vec_bound(py, cost),
            PyArray1::from_vec_bound(py, converged),
            held, PyArray1::from_vec_bound(py, near), far,
        ).into_py(py))
    })
}

#[pyfunction]
#[pyo3(signature = (source, out, voxel_size=None, reference=None, levels=None, max_iter=20, tol=1e-4,
                    mask=None, threads=8, progress=None, first=0, floating=false))]
#[allow(clippy::too_many_arguments)]
pub fn realign_file(
    py: Python<'_>, source: PathBuf, out: PathBuf, voxel_size: Option<Point>,
    reference: Option<&Bound<'_, PyAny>>, levels: Option<Vec<usize>>, max_iter: usize,
    tol: f64, mask: Option<PyReadonlyArray3<'_, bool>>, threads: usize, progress: Option<PyObject>,
    first: usize, floating: bool,
) -> PyResult<PyObject> {
    let reference = match reference {
        Some(value) if value.extract::<String>().as_deref().ok() != Some("mean") => Some(value.extract()?),
        _ => None,
    };
    let mask_shape = mask.as_ref().map(|m| m.shape().to_vec());
    let mask = if let Some(m) = mask {
        let mut copy = buffer(m.len(), false)?;
        for (v, &x) in copy.iter_mut().zip(m.as_array().iter()) {
            *v = x;
        }
        Some(copy)
    } else {
        None
    };
    let options = Options {
        reference, factors: levels.unwrap_or_else(|| vec![4, 2, 1]), mask, max_iter, tol,
    };
    held::run(py, source, out, first, floating, threads, progress, |job, output| {
        if mask_shape.is_some_and(|s| s != job.n) {
            return Err(PyValueError::new_err("Mask must match one volume"));
        }
        let vox = voxel_size.unwrap_or(job.vox);
        if vox.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(PyValueError::new_err("Expected positive voxel sizes"));
        }
        realign(job, output, options, vox)
    })
}
