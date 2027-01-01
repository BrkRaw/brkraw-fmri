//! The filter in time, file to file: small tables made in Python are taken out of every voxel
//! series, and the series are normalized. One operation, `y -> (y A) B^T` (keeps) or
//! `y -> y - (y A) B^T`, applied in turn; nothing here knows of filters, drift or censoring.
//!
//! The scan is handled in slabs: a range of voxels in the order of the disk, normally whole
//! slices. A worker reads its slab from all volumes, fits it and writes it in place.
use crate::held::{self, buffer, disk};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;

/// Voxels worked on side by side.
const LANES: usize = 8;
type Lanes = [f64; LANES];
/// Bytes of the series held at one time by all workers together.
const SERIES_BYTES: usize = 960 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Nothing,
    GrandMean,
    Percent,
    Zscore,
}

struct Op {
    k: usize,
    a: Vec<f64>, // (m, k), column by column
    b: Vec<f64>, // (m, k), row by row
    keeps: bool,
}

struct Plan {
    /// The volumes of the fit; None: no model, the series is only normalized.
    used: Option<Vec<usize>>,
    ops: Vec<Op>,
    keep: Vec<usize>, // volumes of the mean and the SD of the normalization
    method: Method,
    factor: f32,
}

#[inline(always)]
fn project_body(y: &mut [Lanes], op: &Op, c: &mut [Lanes]) {
    let (m, k) = (y.len(), op.k);
    // c = A^T y, two columns at a time
    let mut j = 0;
    while j + 1 < k {
        let (a0, a1) = op.a[j * m..(j + 2) * m].split_at(m);
        let (mut s0, mut s1) = ([0.0; LANES], [0.0; LANES]);
        for ((row, &u), &v) in y.iter().zip(a0).zip(a1) {
            for l in 0..LANES {
                s0[l] += u * row[l];
                s1[l] += v * row[l];
            }
        }
        c[j] = s0;
        c[j + 1] = s1;
        j += 2;
    }
    if j < k {
        let mut s = [0.0; LANES];
        for (row, &u) in y.iter().zip(&op.a[j * m..(j + 1) * m]) {
            for l in 0..LANES {
                s[l] += u * row[l];
            }
        }
        c[j] = s;
    }
    // p = B c, two rows at a time; y is not read again
    let mut i = 0;
    while i < m {
        let two = i + 1 < m;
        let b0 = &op.b[i * k..(i + 1) * k];
        let b1 = if two { &op.b[(i + 1) * k..(i + 2) * k] } else { b0 };
        let (mut p0, mut p1) = ([0.0; LANES], [0.0; LANES]);
        for ((cj, &u), &v) in c.iter().zip(b0).zip(b1) {
            for l in 0..LANES {
                p0[l] += u * cj[l];
                p1[l] += v * cj[l];
            }
        }
        for (row, p) in y[i..].iter_mut().zip([p0, p1]).take(if two { 2 } else { 1 }) {
            for l in 0..LANES {
                row[l] = if op.keeps { p[l] } else { row[l] - p[l] };
            }
        }
        i += 2;
    }
}

/// The same code with wider registers where the processor has them; no fused operations, so the
/// values are the same.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn project_wide(y: &mut [Lanes], op: &Op, c: &mut [Lanes]) {
    project_body(y, op, c)
}

fn project(y: &mut [Lanes], op: &Op, c: &mut [Lanes]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { project_wide(y, op, c) };
    }
    project_body(y, op, c)
}

/// Fit the model to one block of voxels (`data`: volumes of `LANES` voxels), in place. Returns
/// for each lane (constant, not finite).
fn fit(data: &mut [Lanes], used: &[usize], ops: &[Op], y: &mut [Lanes], c: &mut [Lanes]) -> [(bool, bool); LANES] {
    for (row, &t) in y.iter_mut().zip(used) {
        *row = data[t];
    }
    let mut finite = [true; LANES];
    let mut low = [f64::INFINITY; LANES];
    let mut high = [f64::NEG_INFINITY; LANES];
    let mut mean = [0.0; LANES];
    for row in y.iter() {
        for l in 0..LANES {
            finite[l] &= row[l].is_finite();
            low[l] = low[l].min(row[l]);
            high[l] = high[l].max(row[l]);
            mean[l] += row[l];
        }
    }
    for l in 0..LANES {
        mean[l] = if finite[l] { mean[l] / used.len() as f64 } else { 0.0 };
    }
    for row in y.iter_mut() {
        for l in 0..LANES {
            row[l] = if finite[l] { row[l] - mean[l] } else { 0.0 };
        }
    }
    for op in ops {
        project(y, op, &mut c[..op.k]);
    }
    let good: [bool; LANES] = std::array::from_fn(|l| finite[l] && high[l] != low[l]);
    let level: Lanes = std::array::from_fn(|l| if good[l] { mean[l] } else { f64::NAN });
    for row in data.iter_mut() {
        *row = std::array::from_fn(|l| level[l] as f32 as f64);
    }
    for (row, &t) in y.iter().zip(used) {
        data[t] = std::array::from_fn(|l| (row[l] + level[l]) as f32 as f64);
    }
    std::array::from_fn(|l| (finite[l] && !good[l], !finite[l]))
}

/// `steps.normalize` for one block, in place.
fn normalize(data: &mut [Lanes], keep: &[usize], method: Method, factor: f32) {
    if method == Method::Nothing {
        return;
    }
    if method == Method::GrandMean {
        for row in data.iter_mut() {
            for x in row.iter_mut() {
                *x = (*x as f32 * factor) as f64;
            }
        }
        return;
    }
    let count = keep.len() as f64;
    let mut mean = [0.0; LANES];
    for &t in keep {
        for l in 0..LANES {
            mean[l] += data[t][l];
        }
    }
    for m in mean.iter_mut() {
        *m /= count;
    }
    let mut scale: Lanes = std::array::from_fn(|l| mean[l] / 100.0);
    if method == Method::Zscore {
        scale = [0.0; LANES];
        for &t in keep {
            for l in 0..LANES {
                let d = data[t][l] - mean[l];
                scale[l] += d * d;
            }
        }
        for s in scale.iter_mut() {
            *s = (*s / count).sqrt();
        }
    }
    for row in data.iter_mut() {
        for l in 0..LANES {
            let x = row[l];
            let flat = scale[l] == 0.0;
            row[l] = if flat && x.is_finite() {
                0.0
            } else {
                (x - mean[l]) / if flat { 1.0 } else { scale[l] }
            };
        }
    }
}

/// The most chosen voxels of a slab: about two slabs for each thread, but no part of a slice for
/// that (a scan with fewer slices gives a slab for each), and never more than `memory`.
fn share(chosen: &[usize], slice: usize, threads: usize, memory: usize) -> usize {
    let mut full = 0;
    let (mut current, mut count) = (usize::MAX, 0);
    for &i in chosen {
        if i / slice != current {
            (current, count) = (i / slice, 0);
        }
        count += 1;
        full = full.max(count);
    }
    ((chosen.len() + 2 * threads - 1) / (2 * threads)).max(full).min(memory).max(1)
}

/// Ranges of voxels (disk order) that cover the volume, each with at most `most` of the voxels
/// `chosen`: whole slices, and parts of a slice only when one slice holds more.
fn slabs(chosen: &[usize], voxels: usize, slice: usize, most: usize) -> Vec<(usize, usize)> {
    let below = |v: usize| chosen.partition_point(|&i| i < v);
    let mut all = Vec::new();
    let mut start = 0;
    while start < voxels {
        let first = below(start);
        let mut end = start;
        while end < voxels {
            let next = (end / slice + 1) * slice;
            if below(next) - first > most {
                break;
            }
            end = next;
        }
        if end == start {
            end = chosen[first + most - 1] + 1;
        }
        all.push((start, end));
        start = end;
    }
    all
}

fn worker(
    job: &held::Job, out: &Path, header: usize, plan: &Plan, chosen: &[usize], start: usize, end: usize,
) -> PyResult<(usize, usize)> {
    let nt = job.nt;
    let here = &chosen[chosen.partition_point(|&i| i < start)..chosen.partition_point(|&i| i < end)];
    let blocks = (here.len() + LANES - 1) / LANES;
    // block after block, each `nt` rows of LANES voxels
    let mut series = buffer(blocks * nt, [0.0; LANES])?;
    if !here.is_empty() {
        let mut file = File::open(&job.path).map_err(disk)?;
        let mut raw = buffer((end - start) * job.width(), 0u8)?;
        let mut values = buffer(end - start, 0.0)?;
        for t in 0..nt {
            job.fill(&mut file, t, start, &mut raw)?;
            job.decode(&raw, |i, x| values[i] = x);
            for (v, &i) in here.iter().enumerate() {
                series[v / LANES * nt + t][v % LANES] = values[i - start];
            }
            job.advance();
        }
    }
    let (mut constant, mut broken) = (0, 0);
    let m = plan.used.as_ref().map_or(0, Vec::len);
    let mut y = buffer(m, [0.0; LANES])?;
    let mut c = buffer(plan.ops.iter().map(|op| op.k).max().unwrap_or(0), [0.0; LANES])?;
    for (b, data) in series.chunks_exact_mut(nt).enumerate() {
        job.check()?;
        if let Some(used) = &plan.used {
            let flags = fit(data, used, &plan.ops, &mut y, &mut c);
            for &(flat, bad) in flags.iter().take(here.len() - b * LANES) {
                constant += flat as usize;
                broken += bad as usize;
            }
        }
        normalize(data, &plan.keep, plan.method, plan.factor);
    }
    let mut file = OpenOptions::new().write(true).open(out).map_err(disk)?;
    let mut raw = buffer((end - start) * 4, 0u8)?;
    for t in 0..nt {
        job.check()?;
        for b in raw.chunks_exact_mut(4) {
            b.copy_from_slice(&f32::NAN.to_le_bytes());
        }
        for (v, &i) in here.iter().enumerate() {
            let at = (i - start) * 4;
            let x = series[v / LANES * nt + t][v % LANES] as f32;
            raw[at..at + 4].copy_from_slice(&x.to_le_bytes());
        }
        let at = header + (t * job.len() + start) * 4;
        file.seek(SeekFrom::Start(at as u64)).map_err(disk)?;
        file.write_all(&raw).map_err(disk)?;
        job.advance();
    }
    Ok((constant, broken))
}

/// Fit and normalize `source` into the float32 file `out` with the header `header`. `ops` are
/// (A, B, keeps), both (used volumes, k); `used` None: no model. `mask` is flat, x fastest:
/// the other voxels are NaN. Returns the numbers of constant and of non-finite voxels.
#[pyfunction]
#[pyo3(signature = (source, out, header, ops, used, mask, keep, method, factor, threads, progress=None,
                    first=0))]
#[allow(clippy::too_many_arguments)]
pub fn clean_file(
    py: Python<'_>, source: PathBuf, out: PathBuf, header: Vec<u8>,
    ops: Vec<(PyReadonlyArray2<'_, f64>, PyReadonlyArray2<'_, f64>, bool)>,
    used: Option<PyReadonlyArray1<'_, bool>>, mask: PyReadonlyArray1<'_, bool>,
    keep: PyReadonlyArray1<'_, bool>, method: &str, factor: f64, threads: usize,
    progress: Option<PyObject>, first: usize,
) -> PyResult<(usize, usize)> {
    let method = match method {
        "none" => Method::Nothing,
        "grand-mean" => Method::GrandMean,
        "percent" => Method::Percent,
        "zscore" => Method::Zscore,
        _ => return Err(PyValueError::new_err("Unknown normalization")),
    };
    let volumes = |flags: &[bool]| flags.iter().enumerate().filter(|v| *v.1).map(|v| v.0).collect::<Vec<_>>();
    let length = keep.len();
    let keep = volumes(keep.as_slice()?);
    let used = match &used {
        Some(u) if u.len() == length => Some(volumes(u.as_slice()?)),
        Some(_) => return Err(PyValueError::new_err("Expected one flag for each volume")),
        None => None,
    };
    let mut tables = Vec::new();
    for (a, b, keeps) in &ops {
        let (a, b) = (a.as_array(), b.as_array());
        let m = used.as_ref().map_or(0, Vec::len);
        if a.nrows() != m || a.dim() != b.dim() {
            return Err(PyValueError::new_err("Model tables of the wrong shape"));
        }
        tables.push(Op {
            k: a.ncols(),
            a: a.t().iter().copied().collect(),
            b: b.iter().copied().collect(),
            keeps: *keeps,
        });
    }
    let chosen = volumes(mask.as_slice()?);
    let voxels = mask.len();
    let plan = Plan { used, ops: tables, keep, method, factor: factor as f32 };
    held::run(py, source, out, first, true, threads, progress, move |job, output| {
        if voxels != job.len() || length != job.nt {
            return Err(PyValueError::new_err("The mask or the model does not fit the series"));
        }
        let size = header.len() + job.len() * job.nt * 4;
        {
            let mut file = output.file.lock().unwrap();
            file.write_all(&header).map_err(disk)?;
            file.set_len(size as u64).map_err(disk)?;
        }
        let slice = job.n[0] * job.n[1];
        let memory = (SERIES_BYTES / job.threads / (job.nt * 8 * LANES)).max(1) * LANES;
        let parts = slabs(&chosen, voxels, slice, share(&chosen, slice, job.threads, memory));
        // every slab counts each volume when it is read (if it has voxels) and when it is written
        let reads = parts.iter().filter(|&&(a, b)| {
            chosen.partition_point(|&i| i < a) < chosen.partition_point(|&i| i < b)
        });
        job.total.store((parts.len() + reads.count()) * job.nt, Relaxed);
        let counts = job.shared(parts.len(), 1, |p, _| {
            let (start, end) = parts[p];
            Ok(vec![worker(job, output.path(), header.len(), &plan, &chosen, start, end)?])
        })?;
        Ok(counts.iter().fold((0, 0), |sum, c| (sum.0 + c.0, sum.1 + c.1)))
    })
}
