//! The cache format. Nibabel supplies just the header through held.py.
//! Volumes on disk are x-fastest. The numerical kernels use z-fastest.
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyMemoryError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Duration;

pub type Shape = [usize; 3];
pub type Point = [f64; 3];

pub fn percentile(values: &mut [f64], q: f64) -> f64 {
    let position = (values.len() - 1) as f64 * q;
    let (_, pivot, right) = values.select_nth_unstable_by(position as usize, f64::total_cmp);
    if right.is_empty() {
        return *pivot;
    }
    let high = right.iter().copied().fold(f64::INFINITY, f64::min);
    *pivot + (high - *pivot) * position.fract()
}

pub fn buffer<T: Clone>(len: usize, value: T) -> PyResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| PyMemoryError::new_err("Not enough memory for preprocessing."))?;
    v.resize(len, value);
    Ok(v)
}

pub fn disk(error: std::io::Error) -> PyErr {
    if error.kind() == std::io::ErrorKind::OutOfMemory {
        return PyMemoryError::new_err("Not enough memory for preprocessing.");
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    let full = matches!(error.raw_os_error(), Some(28 | 122));
    #[cfg(target_os = "macos")]
    let full = matches!(error.raw_os_error(), Some(28 | 69 | 122));
    #[cfg(windows)]
    let full = matches!(error.raw_os_error(), Some(39 | 112));
    #[cfg(not(any(unix, windows)))]
    let full = false;
    if full || error.kind() == std::io::ErrorKind::WriteZero {
        PyOSError::new_err("The cache disk is full.")
    } else {
        PyOSError::new_err(error.to_string())
    }
}

pub struct Job {
    pub n: Shape,
    pub nt: usize,
    pub vox: Point,
    pub threads: usize,
    pub path: PathBuf,
    file: Mutex<File>,
    offset: u64,
    kind: String,
    slope: f64,
    inter: f64,
    missing: bool,
    /// Volumes of the file before the first one of the series, and whether the output is float32.
    first: usize,
    floating: bool,
    done: AtomicUsize,
    /// The number of `advance` calls of a whole run, for the progress.
    pub total: AtomicUsize,
    stop: AtomicBool,
}

impl Job {
    fn open(py: Python<'_>, path: PathBuf, first: usize, floating: bool, threads: usize) -> PyResult<Self> {
        if threads == 0 {
            return Err(PyValueError::new_err("Expected at least one thread"));
        }
        let limit: usize = py.import_bound("brkraw_fmri.motion")?.call_method0("_default_jobs")?.extract()?;
        let layout = py.import_bound("brkraw_fmri.held")?.call_method1("_layout", (path.as_path(),))?;
        let ([x, y, z, nt], kind, offset, slope, inter, missing, vox):
            ([usize; 4], String, u64, f64, f64, bool, Point) = layout.extract()?;
        if !matches!(kind.get(1..), Some("u1" | "i2" | "u2" | "i4" | "f4" | "f8")) {
            return Err(PyValueError::new_err("Unsupported NIfTI data type"));
        }
        let file = File::open(&path).map_err(disk)?;
        let bytes = kind.as_bytes()[2] - b'0';
        if first >= nt {
            return Err(PyValueError::new_err("No volume at or after the first one asked for"));
        }
        // the volumes before the first one are passed over in the file
        let offset = [x, y, z, first, bytes as usize].iter()
            .try_fold(1u64, |a, &b| a.checked_mul(b as u64))
            .and_then(|skip| offset.checked_add(skip))
            .ok_or_else(|| PyValueError::new_err("Incomplete or oversized NIfTI file"))?;
        let nt = nt - first;
        let size = [x, y, z, nt, bytes as usize].iter().try_fold(1usize, |a, &b| a.checked_mul(b));
        let end = size.and_then(|s| offset.checked_add(s as u64));
        if end.map_or(true, |s| s > file.metadata().map(|m| m.len()).unwrap_or(0)) {
            return Err(PyValueError::new_err("Incomplete or oversized NIfTI file"));
        }
        Ok(Self {
            n: [x, y, z], nt, vox, threads: threads.min(limit).clamp(1, 8),
            path, file: Mutex::new(file), offset, kind, slope, inter, missing, first, floating,
            done: AtomicUsize::new(0), total: AtomicUsize::new(2 * nt), stop: AtomicBool::new(false),
        })
    }

    pub fn len(&self) -> usize {
        self.n.iter().product()
    }

    pub fn check(&self) -> PyResult<()> {
        if self.stop.load(Relaxed) {
            return Err(PyRuntimeError::new_err("Preprocessing stopped."));
        }
        Ok(())
    }

    pub fn advance(&self) {
        self.done.fetch_add(1, Relaxed);
    }

    /// Bytes of one value of the source.
    pub fn width(&self) -> usize {
        (self.kind.as_bytes()[2] - b'0') as usize
    }

    /// The bytes of volume `t` from voxel `start` on, in the order of the disk (x fastest).
    pub fn fill(&self, file: &mut File, t: usize, start: usize, raw: &mut [u8]) -> PyResult<()> {
        self.check()?;
        let at = (t * self.len() + start) * self.width();
        file.seek(SeekFrom::Start(self.offset + at as u64)).map_err(disk)?;
        file.read_exact(raw).map_err(disk)
    }

    /// Give `each` every value of `raw` with its place in `raw`.
    pub fn decode(&self, raw: &[u8], mut each: impl FnMut(usize, f64)) {
        let bytes = self.width();
        let be = self.kind.starts_with('>');
        macro_rules! decode {
            ($b:expr, $ty:ty) => {{
                let a = $b.try_into().unwrap();
                if be { <$ty>::from_be_bytes(a) } else { <$ty>::from_le_bytes(a) }
            }};
        }
        for (i, b) in raw.chunks_exact(bytes).enumerate() {
            let value = match &self.kind[1..] {
                "u1" => b[0] as f64,
                "i2" => {
                    let code = decode!(b, i16);
                    if self.missing && code == i16::MIN { f64::NAN } else { code as f64 }
                }
                "u2" => decode!(b, u16) as f64,
                "i4" => decode!(b, i32) as f64,
                "f4" => decode!(b, f32) as f64,
                _ => decode!(b, f64),
            };
            each(i, value * self.slope + self.inter);
        }
    }

    pub fn read(&self, t: usize) -> PyResult<Vec<f64>> {
        let mut raw = buffer(self.len() * self.width(), 0u8)?;
        self.fill(&mut self.file.lock().unwrap(), t, 0, &mut raw)?;
        let mut volume = buffer(self.len(), 0.0)?;
        self.decode(&raw, |i, value| volume[transpose(i, self.n)] = value);
        Ok(volume)
    }

    /// One sequential pass supplies the bound for both positive kernels and
    /// clamped trilinear interpolation, and optionally the finite time mean.
    pub fn scan(&self, reference: Option<usize>, mask: Option<&[bool]>) -> PyResult<(Scale, Vec<f64>)> {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let mut mean = buffer(self.len(), 0.0)?;
        let mut counts = buffer(self.len(), 0usize)?;
        let mut selected = None;
        for t in 0..self.nt {
            let v = self.read(t)?;
            for (i, &x) in v.iter().enumerate() {
                if x.is_finite() {
                    low = low.min(x);
                    high = high.max(x);
                    mean[i] += x;
                    counts[i] += 1;
                }
            }
            if reference == Some(t) {
                selected = Some(v);
            }
            self.advance();
        }
        for (x, &n) in mean.iter_mut().zip(&counts) {
            *x /= n.max(1) as f64;
        }
        // Same default brain mask as preprocess.intensity_mask on the mean image.
        let threshold = if mask.is_none() {
            let mut values = buffer(self.len(), 0.0)?;
            values.copy_from_slice(&mean);
            0.2 * percentile(&mut values, 0.98)
        } else {
            0.0
        };
        let (mut total, mut count) = (0.0, 0usize);
        let (mut background, mut others) = (0.0, 0usize);
        for (i, (x, n)) in mean.iter_mut().zip(counts).enumerate() {
            if n == 0 {
                *x = f64::NAN;
            } else if mask.map_or(*x > threshold, |m| m[i]) {
                total += *x;
                count += 1;
            } else {
                background += *x;
                others += 1;
            }
        }
        if mask.is_none() && count == 1 && others > 0 {
            (total, count) = (background, others);
        }
        if low > high {
            low = 0.0;
            high = 0.0;
        }
        let scale = self.header(low, high, total / count.max(1) as f64)?;
        Ok((scale, selected.unwrap_or(mean)))
    }

    /// The header and the number form of the output for values from `low` to `high`.
    fn header(&self, low: f64, high: f64, mean: f64) -> PyResult<Scale> {
        let (header, kind, slope, inter): (Vec<u8>, String, f64, f64) = Python::with_gil(|py| {
            py.import_bound("brkraw_fmri.held")?
                .call_method1("_output_header",
                              (self.path.as_path(), low, high, mean, self.first, self.floating))?
                .extract()
        })?;
        Ok(Scale { header, integer: kind == "i", slope, inter })
    }

    /// The same for a float32 output, which needs no range: no pass over the series.
    pub fn float_header(&self) -> PyResult<Scale> {
        self.total.store(self.nt, Relaxed);
        self.header(0.0, 0.0, 0.0)
    }

    /// Each motion chain belongs to one worker. Only complete volumes touch the file lock.
    pub fn blocks<T: Send, F>(&self, block: usize, work: F) -> PyResult<Vec<T>>
    where F: Fn(usize, usize) -> PyResult<Vec<T>> + Sync {
        self.shared(self.nt, block, work)
    }

    /// `work(first, end)` for the pieces of `0..count` on the threads, the results in order.
    pub fn shared<T: Send, F>(&self, count: usize, block: usize, work: F) -> PyResult<Vec<T>>
    where F: Fn(usize, usize) -> PyResult<Vec<T>> + Sync {
        let next = AtomicUsize::new(0);
        // The first real error; the other workers stop at their next volume.
        let failure = Mutex::new(None);
        let blocks = || -> PyResult<Vec<(usize, Vec<T>)>> {
            let mut results = Vec::new();
            loop {
                self.check()?;
                let first = next.fetch_add(block, Relaxed);
                if first >= count {
                    return Ok(results);
                }
                results.push((first, work(first, (first + block).min(count))?));
            }
        };
        let worker = || {
            blocks().map_err(|error| {
                if self.stop.swap(true, Relaxed) {
                    return error;
                }
                *failure.lock().unwrap() = Some(error);
                PyRuntimeError::new_err("Preprocessing stopped.")
            })
        };
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 1..self.threads.min(count.saturating_sub(1) / block + 1) {
                match std::thread::Builder::new().spawn_scoped(scope, &worker) {
                    Ok(h) => handles.push(h),
                    Err(_) => break,
                }
            }
            let mut all = worker();
            for h in handles {
                let part = h.join().map_err(|_| PyRuntimeError::new_err("Worker failed."))?;
                all = all.and_then(|mut rows| {
                    rows.append(&mut part?);
                    Ok(rows)
                });
            }
            let mut all = all.map_err(|error| failure.lock().unwrap().take().unwrap_or(error))?;
            all.sort_unstable_by_key(|v| v.0);
            Ok(all.into_iter().flat_map(|(_, rows)| rows).collect())
        })
    }
}

fn transpose(i: usize, [nx, ny, nz]: Shape) -> usize {
    ((i % nx) * ny + i / nx % ny) * nz + i / (nx * ny)
}

pub struct Scale {
    header: Vec<u8>,
    integer: bool,
    slope: f64,
    inter: f64,
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub struct Output {
    pub file: Mutex<File>,
    temp: Temporary,
}

impl Output {
    /// The temporary file, for a worker that writes through a handle of its own.
    pub fn path(&self) -> &Path {
        &self.temp.0
    }

    fn create(out: &Path) -> PyResult<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let name = format!(".held-{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Relaxed));
            let path = out.with_file_name(name);
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(file) => return Ok(Self { file: Mutex::new(file), temp: Temporary(path) }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(disk(e)),
            }
        }
    }

    pub fn header(&self, scale: &Scale) -> PyResult<()> {
        self.file.lock().unwrap().write_all(&scale.header).map_err(disk)
    }

    pub fn write(&self, job: &Job, scale: &Scale, t: usize, volume: &[f64]) -> PyResult<()> {
        job.check()?;
        let bytes = if scale.integer { 2 } else { 4 };
        let mut raw = buffer(job.len() * bytes, 0u8)?;
        for (i, b) in raw.chunks_exact_mut(bytes).enumerate() {
            let x = volume[transpose(i, job.n)];
            if scale.integer {
                let code = if x.is_finite() {
                    let v = ((x - scale.inter) / scale.slope).round_ties_even();
                    if v.abs() > 32767.0 {
                        return Err(PyValueError::new_err("Value outside cache range"));
                    }
                    v as i16
                } else {
                    i16::MIN
                };
                b.copy_from_slice(&code.to_le_bytes());
            } else {
                b.copy_from_slice(&(x as f32).to_le_bytes());
            }
        }
        let mut file = self.file.lock().unwrap();
        file.seek(SeekFrom::Start(scale.header.len() as u64 + (t * raw.len()) as u64)).map_err(disk)?;
        file.write_all(&raw).map_err(disk)?;
        job.advance();
        Ok(())
    }
}

fn report(py: Python<'_>, progress: &Option<PyObject>, fraction: f64) -> PyResult<()> {
    py.check_signals()?;
    if let Some(callback) = progress {
        callback.call1(py, (fraction,))?;
    }
    Ok(())
}

/// Run `task` on a thread of its own and poll from the caller, even during a long calculation or
/// a blocked disk read.
fn watch<T: Send>(
    py: Python<'_>, job: &Job, progress: &Option<PyObject>, task: impl FnOnce() -> PyResult<T> + Send,
) -> PyResult<T> {
    std::thread::scope(|scope| -> PyResult<T> {
        let (tx, mut rx) = std::sync::mpsc::channel::<()>();
        let task = move || {
            let _signal = tx;
            task()
        };
        let handle = std::thread::Builder::new().spawn_scoped(scope, task).map_err(disk)?;
        let mut status = Ok(());
        loop {
            let receiver = &mut rx;
            let message = py.allow_threads(move || receiver.recv_timeout(Duration::from_millis(150)));
            if message != Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                break;
            }
            let fraction = job.done.load(Relaxed) as f64 / job.total.load(Relaxed).max(1) as f64;
            status = report(py, progress, fraction.min(0.999));
            if status.is_err() {
                job.stop.store(true, Relaxed);
                break;
            }
        }
        let joined = py.allow_threads(|| handle.join());
        status?;
        joined.map_err(|_| PyRuntimeError::new_err("Preprocessing failed."))?
    })
}

/// Drop the temporary on every error, including a callback exception or panic.
#[allow(clippy::too_many_arguments)]
pub fn run<T: Send, F>(
    py: Python<'_>, source: PathBuf, out: PathBuf, first: usize, floating: bool, threads: usize,
    progress: Option<PyObject>, work: F,
) -> PyResult<T>
where F: FnOnce(&Job, &Output) -> PyResult<T> + Send {
    let guarded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.extension().and_then(|s| s.to_str()) != Some("nii") {
            return Err(PyValueError::new_err("Expected an uncompressed .nii output"));
        }
        let job = Job::open(py, source, first, floating, threads)?;
        let output = Output::create(&out)?;
        report(py, &progress, 0.0)?;
        let result = watch(py, &job, &progress, || {
            let value = work(&job, &output)?;
            output.file.lock().unwrap().sync_all().map_err(disk)?;
            Ok(value)
        })?;
        let Output { file, temp } = output;
        drop(file);
        report(py, &progress, 1.0)?;
        fs::rename(&temp.0, out).map_err(disk)?;
        Ok(result)
    }));
    guarded.map_err(|_| PyRuntimeError::new_err("Preprocessing failed."))?
}

/// The same for a pass that only reads.
fn read_only<T: Send, F>(
    py: Python<'_>, source: PathBuf, first: usize, progress: Option<PyObject>, work: F,
) -> PyResult<T>
where F: FnOnce(&Job) -> PyResult<T> + Send {
    let guarded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let job = Job::open(py, source, first, false, 1)?;
        job.total.store(job.nt, Relaxed);
        report(py, &progress, 0.0)?;
        let result = watch(py, &job, &progress, || work(&job))?;
        report(py, &progress, 1.0)?;
        Ok(result)
    }));
    guarded.map_err(|_| PyRuntimeError::new_err("Preprocessing failed."))?
}

type Stats<'py> = (
    Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<i64>>,
);

/// For each voxel, over the volumes `used`: mean and variance (ddof 0) of the finite values,
/// whether all values are finite, whether they are all equal, and the number of finite values.
/// Flat arrays, x fastest. One pass, volume by volume.
#[pyfunction]
#[pyo3(signature = (source, used, progress=None, first=0))]
pub fn time_stats<'py>(
    py: Python<'py>, source: PathBuf, used: PyReadonlyArray1<'py, bool>, progress: Option<PyObject>,
    first: usize,
) -> PyResult<Stats<'py>> {
    let used = used.as_slice()?.to_vec();
    let (mean, var, finite, equal, count) = read_only(py, source, first, progress, move |job| {
        if used.len() != job.nt {
            return Err(PyValueError::new_err("Expected one flag for each volume"));
        }
        let size = job.len();
        let mut sum = buffer(size, 0.0)?;
        let mut running = buffer(size, 0.0)?;
        let mut squares = buffer(size, 0.0)?;
        let mut start = buffer(size, f64::NAN)?;
        let mut finite = buffer(size, true)?;
        let mut equal = buffer(size, true)?;
        let mut count = buffer(size, 0i64)?;
        let mut raw = buffer(size * job.width(), 0u8)?;
        let mut seen = false;
        for (t, &wanted) in used.iter().enumerate() {
            if wanted {
                job.fill(&mut job.file.lock().unwrap(), t, 0, &mut raw)?;
                job.decode(&raw, |i, x| {
                    if !seen {
                        start[i] = x;
                    }
                    equal[i] &= x == start[i];
                    if x.is_finite() {
                        count[i] += 1;
                        sum[i] += x;
                        let delta = x - running[i];
                        running[i] += delta / count[i] as f64;
                        squares[i] += delta * (x - running[i]);
                    } else {
                        finite[i] = false;
                        equal[i] = false;
                    }
                });
                seen = true;
            }
            job.advance();
        }
        for i in 0..size {
            let n = count[i] as f64;
            sum[i] /= n; // no finite value: NaN
            squares[i] /= n;
        }
        Ok((sum, squares, finite, equal, count))
    })?;
    Ok((
        PyArray1::from_vec_bound(py, mean), PyArray1::from_vec_bound(py, var),
        PyArray1::from_vec_bound(py, finite), PyArray1::from_vec_bound(py, equal),
        PyArray1::from_vec_bound(py, count),
    ))
}

/// For each region 1..=`count` of `regions` (flat, x fastest; 0 is none) and each volume: the mean,
/// and the mean squared difference to the volume before (NaN for volume 0). Both flat,
/// region by region.
#[pyfunction]
#[pyo3(signature = (source, regions, count, progress=None, first=0))]
pub fn signals<'py>(
    py: Python<'py>, source: PathBuf, regions: PyReadonlyArray1<'py, i32>, count: usize,
    progress: Option<PyObject>, first: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let regions = regions.as_slice()?.to_vec();
    let (means, changes) = read_only(py, source, first, progress, move |job| {
        if regions.len() != job.len() || regions.iter().any(|&r| r < 0 || r as usize > count) {
            return Err(PyValueError::new_err("Expected one region number for each voxel"));
        }
        let nt = job.nt;
        let all = count.checked_mul(nt).ok_or_else(|| PyMemoryError::new_err("Not enough memory for preprocessing."))?;
        let mut means = buffer(all, 0.0)?;
        let mut changes = buffer(all, 0.0)?;
        let mut members = buffer(count, 0usize)?;
        let mut before = buffer(job.len(), 0.0)?;
        for &r in &regions {
            if r > 0 {
                members[r as usize - 1] += 1;
            }
        }
        let mut raw = buffer(job.len() * job.width(), 0u8)?;
        for t in 0..nt {
            job.fill(&mut job.file.lock().unwrap(), t, 0, &mut raw)?;
            job.decode(&raw, |i, x| {
                let r = regions[i] as usize;
                if r > 0 {
                    let at = (r - 1) * nt + t;
                    means[at] += x;
                    changes[at] += (x - before[i]) * (x - before[i]);
                    before[i] = x;
                }
            });
            job.advance();
        }
        for (r, &n) in members.iter().enumerate() {
            for at in r * nt..(r + 1) * nt {
                means[at] /= n as f64;
                changes[at] /= n as f64;
            }
            changes[r * nt] = f64::NAN;
        }
        Ok((means, changes))
    })?;
    Ok((PyArray1::from_vec_bound(py, means), PyArray1::from_vec_bound(py, changes)))
}
