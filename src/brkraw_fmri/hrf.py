"""Response models of the GLM: built-in HRFs, FIR, boxcar, an own formula and an own curve.

A model is an :class:`HRFSpec` made with :func:`make`; :data:`MODELS` is the registry. Kernels are
functions of ``t`` (s from the event) and are 0 for ``t < 0``.

:data:`PRESETS` are the responses with published parameters, each a :class:`Preset` with its source;
:func:`chosen` finds one, a model or an own one by its name. Own ones are kept in one json file
(:func:`read_own`, :func:`write_own`). What is not known of a source is empty, never guessed.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import shutil
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .timing import SLACK, first_volume, whole_steps

__all__ = ["Param", "HRFModel", "HRFSpec", "MODELS", "SCALINGS", "make", "resolve", "from_record",
           "from_settings", "fir_bins", "compile_formula", "parse_params", "parse_curve",
           "load_curve", "Preset", "PRESETS", "COMMON", "chosen", "shape", "shape_text", "own_preset",
           "name_key", "fields_of", "from_preset_record", "read_own", "write_own", "without"]

SCALINGS = ("sum", "peak", "none")
_SHIFT = 0.1  # s, time derivative
_STEP = 1.01  # dispersion derivative: widened by 1 percent


@dataclass(frozen=True)
class Param:
    name: str
    default: float
    unit: str
    low: float
    high: float


@dataclass(frozen=True)
class HRFModel:
    name: str
    title: str
    params: tuple
    source: str
    kernel: Callable
    length: float = 32.0
    dispersion: Optional[str] = None  # parameter widened for the dispersion derivative; None: it
    # has no such derivative (a report says nothing of it)


# ---------------------------------------------------------------- built-in kernels

def _gamma_pdf(t: np.ndarray, shape: float) -> np.ndarray:
    out = np.zeros_like(t, dtype=float)
    pos = t > 0
    out[pos] = np.exp((shape - 1.0) * np.log(t[pos]) - t[pos] - math.lgamma(shape))
    return out


def _double_gamma(t, peak=6.0, undershoot=16.0, ratio=1.0 / 6.0, dispersion=1.0, u_dispersion=1.0):
    main = _gamma_pdf(t / dispersion, peak / dispersion) / dispersion
    under = _gamma_pdf(t / u_dispersion, undershoot / u_dispersion) / u_dispersion
    return main - ratio * under


def _gamma(t, delay=6.0, dispersion=1.0):
    return _gamma_pdf(t / dispersion, delay / dispersion) / dispersion


def _gaussian(t, peak=6.0, fwhm=5.0):
    sd = fwhm / math.sqrt(8.0 * math.log(2.0))
    out = np.exp(-0.5 * ((t - peak) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
    return np.where(t >= 0, out, 0.0)


def fir_bins(frame_times, onset: float, length: float, step: float, tr: float) -> np.ndarray:
    """One row per bin of ``step`` s up to ``length`` s after ``onset``: 1 at the frames in the bin.

    Bin j holds the frame times in [onset + j x step, onset + (j + 1) x step), by
    :func:`brkraw_fmri.timing.first_volume`. Bins of one ``tr`` are counted in volumes from the
    first one at or after the onset, so that each holds one volume."""
    steps = np.arange(whole_steps(length, step, up=True) + 1)
    if abs(step - tr) <= SLACK and onset > frame_times[0] - tr + SLACK:
        edges = first_volume(onset, frame_times) + steps
    else:
        edges = first_volume(onset + steps * step, frame_times)
    k = np.arange(len(frame_times))
    return ((k >= edges[:-1, None]) & (k < edges[1:, None])).astype(float)


def _fir(t, length=20.0, step=1.0):
    """:func:`fir_bins` of an event at 0 s, for any times: nothing is counted in volumes."""
    return fir_bins(t, 0.0, length, step, math.inf)


def _boxcar(t):
    return (t == 0).astype(float)


def _formula(t, formula="", **params):
    out = compile_formula(formula, params)(np.where(t < 0, 0.0, t))
    return np.where(t < 0, 0.0, out)


def _curve(t, time=(), value=()):
    return np.interp(t, time, value, left=0.0, right=0.0)


MODELS = {m.name: m for m in (
    HRFModel("double-gamma", "double-gamma", (
        Param("peak", 6.0, "s", 0.1, 100.0), Param("undershoot", 16.0, "s", 0.1, 200.0),
        Param("ratio", 1.0 / 6.0, "", -10.0, 10.0), Param("dispersion", 1.0, "s", 0.05, 20.0),
        Param("u_dispersion", 1.0, "s", 0.05, 20.0)),
        "defaults of the SPM canonical HRF (spm_hrf)", _double_gamma, dispersion="dispersion"),
    HRFModel("gamma", "single gamma", (
        Param("delay", 6.0, "s", 0.1, 100.0), Param("dispersion", 1.0, "s", 0.05, 20.0)),
        "gamma density, the response part of the SPM parameterization", _gamma,
        dispersion="dispersion"),
    HRFModel("gaussian", "Gaussian", (
        Param("peak", 6.0, "s", 0.0, 100.0), Param("fwhm", 5.0, "s", 0.1, 100.0)),
        "Gaussian density; defaults are starting values, not from a study", _gaussian,
        dispersion="fwhm"),
    # step 0: one TR; parameters_text says "one TR", with its length when the TR is known
    HRFModel("fir", "FIR", (Param("step", 0.0, "s (0 = one TR)", 0.0, 100.0),),
             "finite impulse response; no assumed shape", _fir, length=20.0),
    HRFModel("boxcar", "boxcar", (), "no HRF", _boxcar),
    HRFModel("formula", "own formula", (), "entered by the user", _formula),
    HRFModel("curve", "own curve", (), "given by the user", _curve),
)}
_ALIASES = {"spm": "double-gamma", "none": "boxcar"}
_DOUBLE_GAMMA_KEYS = tuple(p.name for p in MODELS["double-gamma"].params)


# ---------------------------------------------------------------- formula

_MAX_TEXT, _MAX_NODES, _MAX_NUMBER, _MAX_POWER = 500, 300, 1e12, 100.0
_PARAM_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*\Z")
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _gamma_function(x):
    def one(v):
        try:
            return math.gamma(v)
        except OverflowError:
            return math.inf
        except ValueError:
            return math.nan

    return np.vectorize(one, otypes=[float])(x)


_FUNCTIONS = {
    "exp": (np.exp, 1), "log": (np.log, 1), "sqrt": (np.sqrt, 1), "sin": (np.sin, 1),
    "cos": (np.cos, 1), "tan": (np.tan, 1), "abs": (np.abs, 1), "minimum": (np.minimum, 2),
    "maximum": (np.maximum, 2), "gamma": (_gamma_function, 1), "where": (np.where, 3),
}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater,
            ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}
_ALLOWED = ("allowed: numbers, t, the named parameters, + - * / ** ( ), comparisons, pi, e and the "
            "functions " + ", ".join(sorted(_FUNCTIONS)))


def compile_formula(text: str, params: Optional[Mapping[str, float]] = None) -> Callable:
    """Turn a formula in ``t`` into ``f(t)``. The text is parsed, never executed: only the nodes
    and names listed in the error message are accepted."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("formula: empty; " + _ALLOWED)
    text = " ".join(text.split())
    if len(text) > _MAX_TEXT:
        raise ValueError(f"formula: longer than {_MAX_TEXT} characters")
    values = {}
    for name, v in (params or {}).items():
        if not _PARAM_NAME.match(name) or name == "t" or name in _CONSTANTS or name in _FUNCTIONS:
            raise ValueError(f"formula: {name!r} cannot be a parameter name (letters and digits, "
                             "not t, pi, e or a function)")
        values[name] = _number(v, f"parameter {name}")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"formula: syntax error at column {exc.offset}; {_ALLOWED}") from None
    except (ValueError, RecursionError, MemoryError):
        raise ValueError("formula: cannot be read; " + _ALLOWED) from None
    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        raise ValueError("formula: too many terms")

    def refuse(node, what=None):
        col = getattr(node, "col_offset", 0)
        part = text[col:getattr(node, "end_col_offset", None) or len(text)][:40]
        raise ValueError(f"formula: {what or 'not allowed'} at column {col + 1} ({part!r}); {_ALLOWED}")

    def build(node):
        """(function of t, whether it depends on t)."""
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                refuse(node)
            if not abs(node.value) <= _MAX_NUMBER:
                refuse(node, "number too large")
            number = np.float64(node.value)
            return (lambda t: number), False
        if isinstance(node, ast.Name):
            if node.id == "t":
                return (lambda t: t), True
            known = values if node.id in values else _CONSTANTS
            if node.id not in known:
                refuse(node, f"unknown name {node.id!r}")
            named = np.float64(known[node.id])
            return (lambda t: named), False
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            sign = _UNARY[type(node.op)]
            a, dep = build(node.operand)
            return (lambda t: sign(a(t))), dep
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op = _BINARY[type(node.op)]
            a, adep = build(node.left)
            b, bdep = build(node.right)
            if isinstance(node.op, ast.Pow) and not bdep:
                with np.errstate(all="ignore"):
                    if not np.all(np.abs(b(0.0)) <= _MAX_POWER):
                        refuse(node, f"power larger than {_MAX_POWER:g}")
            return (lambda t: op(a(t), b(t))), adep or bdep
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            test = _COMPARE[type(node.ops[0])]
            a, adep = build(node.left)
            b, bdep = build(node.comparators[0])
            return (lambda t: test(a(t), b(t)).astype(float)), adep or bdep
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name not in _FUNCTIONS:
                refuse(node, "call of something else than the listed functions")
            func, arity = _FUNCTIONS[name]
            if node.keywords or len(node.args) != arity:
                refuse(node, f"{name} takes {arity} argument(s)")
            built = [build(a) for a in node.args]
            return (lambda t: func(*[f(t) for f, _ in built])), any(dep for _, dep in built)
        refuse(node)

    root, _ = build(tree.body)

    def evaluate(t):
        t = np.asarray(t, dtype=float)
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(root(t), dtype=float), t.shape).copy()

    return evaluate


def _number(value: Any, what: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: not a number: {value!r}") from None
    if not abs(v) <= _MAX_NUMBER:
        raise ValueError(f"{what}: not a finite number of moderate size: {value!r}")
    return v


def parse_params(items: Any) -> dict:
    """``"a=2, b=1.5"``, a list of ``"k=v"`` strings or a mapping -> dict."""
    if not items:
        return {}
    if isinstance(items, Mapping):
        return dict(items)
    if isinstance(items, str):
        items = [items]
    out = {}
    for item in items:
        for part in str(item).split(","):
            if not part.strip():
                continue
            key, sep, value = part.partition("=")
            if not sep or not key.strip():
                raise ValueError(f"parameter needs k=v, got {part.strip()!r}")
            out[key.strip()] = value.strip()
    return out


# ---------------------------------------------------------------- curve

def parse_curve(text: str) -> tuple:
    """(time, value) from CSV, TSV or pasted pairs: one pair per line or separated by ``;``.
    Every row has exactly two numbers; only a first row without any number is a header. A comma
    or a tab always separates two cells, at the ends of a row too, so a missing value is refused.
    Rows that are empty or hold only spaces are skipped."""
    # the blanks around a row, but not its tabs
    rows = [re.sub(r"^[^\S\t]+|[^\S\t]+$", "", r)
            for r in re.split(r"[\n;]+", str(text).lstrip("\ufeff"))]
    rows = [r for r in rows if r]
    time, value = [], []
    for i, row in enumerate(rows):
        cells = [_cell(c) for c in re.split(r"[^\S\t]*[,\t][^\S\t]*|[^\S\t]+", row)]
        if i == 0 and all(c is None for c in cells):
            continue
        if len(cells) != 2 or None in cells:
            raise ValueError(f"curve row {i + 1}: got {row[:40]!r}, allowed: exactly two numbers, "
                             "time (s) and value; only a first row without any number is a header")
        time.append(cells[0])
        value.append(cells[1])
    return _check_curve(time, value)


def _cell(text: str) -> Optional[float]:
    """The number of one cell of a curve, None when it is none."""
    try:
        return float(text)
    except ValueError:
        return None


def load_curve(path: Any) -> tuple:
    return parse_curve(Path(path).read_text(encoding="utf-8"))


def _check_curve(time: Any, value: Any) -> tuple:
    t = np.asarray(time, dtype=float).ravel()
    v = np.asarray(value, dtype=float).ravel()
    if t.size != v.size or t.size < 2:
        raise ValueError("curve: got %d time(s) and %d value(s), allowed: two or more (time, value) "
                         "pairs" % (t.size, v.size))
    bad = np.flatnonzero(~(np.isfinite(t) & np.isfinite(v)))
    if bad.size:
        raise ValueError("curve: got the pair (%g, %g), allowed: finite numbers"
                         % (t[bad[0]], v[bad[0]]))
    if t[0] < 0:
        raise ValueError("curve: got %g s as the first time, allowed: 0 s or later" % t[0])
    back = np.flatnonzero(np.diff(t) <= 0)
    if back.size:
        raise ValueError("curve: got the time %g s after %g s, allowed: times that rise from row "
                         "to row" % (t[back[0] + 1], t[back[0]]))
    if t[-1] > 600:
        raise ValueError("curve: got %g s as the last time, allowed: up to 600 s (time is in "
                         "seconds)" % t[-1])
    return tuple(float(x) for x in t), tuple(float(x) for x in v)


# ---------------------------------------------------------------- spec

@dataclass(frozen=True)
class HRFSpec:
    """One response model with its values. ``length`` is the kernel window in s; ``oversampling``
    (samples per TR) is None for the automatic choice.

    What a report says of a value with a special meaning: a FIR ``step`` of 0 is one TR
    (:meth:`Preset.parameters_text`). Automatic ``oversampling`` and ``length`` are in no text;
    :meth:`record` with a TR holds the numbers that are applied. No other parameter has a special
    value: a peak of 0 s is a peak at the event."""
    name: str
    params: dict
    length: float
    oversampling: Optional[int] = None
    scaling: str = "sum"
    formula: Optional[str] = None
    curve: Optional[tuple] = None

    @property
    def model(self) -> HRFModel:
        return MODELS[self.name]

    def samples_per_tr(self, tr: float, default: int = 16) -> int:
        if self.oversampling is not None:
            return self.oversampling
        if self.name in ("double-gamma", "boxcar"):
            return default
        return max(default, int(math.ceil(tr / 0.125)))  # fine enough for a long TR

    def fir_step(self, tr: float) -> float:
        step = self.params["step"] or tr
        if self.length / step > 200:
            raise ValueError("FIR: more than 200 bins; use a longer step or a shorter window")
        return step

    def _values(self, t: np.ndarray, **override: float) -> np.ndarray:
        """Unscaled kernel at ``t``."""
        params = dict(self.params, **override)
        if self.name == "formula":
            return _formula(t, self.formula, **params)
        if self.name == "curve":
            return _curve(t, *self.curve)
        return self.model.kernel(t, **params)

    def _times(self, tr: float, default: int) -> tuple:
        dt = tr / self.samples_per_tr(tr, default)
        length = self.length
        if self.name == "curve" and length >= self.curve[0][-1]:
            length += 0.5 * dt  # keep the last point
        return np.arange(0.0, length, dt), dt

    def _raw(self, t: np.ndarray) -> np.ndarray:
        h = self._values(t)
        if not np.isfinite(h).all():
            bad = t[np.argmax(~np.isfinite(h))]
            raise ValueError(f"{self.model.title}: the response is NaN or inf at t = {bad:g} s")
        if not np.any(h):
            raise ValueError(f"{self.model.title}: the response is zero at every sampled time")
        return h

    def regressor_factor(self, tr: float, default: int = 16) -> float:
        """What a convolution with the kernel is multiplied by when the regressor is built: the
        sample step (s) for scaling "peak" and "none", so that the result does not depend on TR or
        oversampling; 1 for "sum" and for the models without a kernel."""
        if self.scaling == "sum" or self.name in ("boxcar", "fir"):
            return 1.0
        return tr / self.samples_per_tr(tr, default)

    def _scaled(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Scale ``x`` by the factor of the kernel ``h``."""
        if self.scaling == "none":
            return x
        if self.scaling == "peak":
            return x / np.abs(h).max()
        total = h.sum()
        own = self.name in ("formula", "curve")
        if total == 0 or (own and total <= 1e-9 * np.abs(h).sum()):
            raise ValueError(f"{self.model.title}: the sum is zero or negative, it cannot be scaled "
                             "to sum 1; use scaling peak or none")
        return x / total

    def kernel(self, tr: float, default: int = 16) -> tuple:
        """(t, h): the kernel (sum 1, peak 1 or unscaled, as chosen) sampled every
        ``tr / oversampling`` s."""
        if self.name == "boxcar":
            return np.zeros(1), np.ones(1)
        if self.name == "fir":
            raise ValueError("FIR has one regressor per bin, not one kernel")
        t, _ = self._times(tr, default)
        h = self._raw(t)
        return t, self._scaled(h, h)

    def derivative(self, kind: str, tr: float, default: int = 16) -> np.ndarray:
        """Time or dispersion derivative of the scaled kernel, on the same times."""
        if kind not in ("time", "dispersion"):
            raise ValueError(f"unknown derivative {kind!r}")
        if self.name == "boxcar":
            raise ValueError("boxcar has no derivatives (derivatives need an HRF)")
        if self.name == "fir":
            raise ValueError("FIR has no derivatives")
        width = self.model.dispersion
        if kind == "dispersion" and width is None:
            raise ValueError(f"{self.model.title} has no dispersion parameter, so there is no "
                             "dispersion derivative; use the time derivative only")
        t, _ = self._times(tr, default)
        h = self._raw(t)
        if kind == "time":
            d = (h - self._values(t - _SHIFT)) / _SHIFT
        else:
            d = (h - self._values(t, **{width: self.params[width] * _STEP})) / 0.01
        return self._scaled(d, h)

    def warnings(self, tr: float, min_gap: Optional[float] = None, default: int = 16) -> list:
        """Messages about a kernel cut at its end or longer than the time between events."""
        if self.name in ("boxcar", "fir"):
            return []
        t, h = self.kernel(tr, default)
        big = np.nonzero(np.abs(h) > 0.01 * np.abs(h).max())[0]
        out = []
        if big[-1] == h.size - 1:
            out.append(f"{self.model.title}: the response is not back near zero at the end of its "
                       f"{self.length:g} s window")
        if min_gap is not None and t[big[-1]] > min_gap:
            out.append(f"{self.model.title}: the response lasts {t[big[-1]]:.3g} s, longer than the "
                       f"shortest time between events ({min_gap:.3g} s)")
        return out

    def record(self, tr: Optional[float] = None) -> dict:
        """JSON-ready description; :func:`from_record` makes the same model from it."""
        samples = self.oversampling if tr is None else self.samples_per_tr(tr)
        source = self.model.source
        if self.name == "double-gamma" and self.params != {
                p.name: p.default for p in self.model.params}:
            source = "the form of the SPM canonical HRF (spm_hrf) with other parameters"
        out = {"Name": self.name, "Title": self.model.title, "Source": source,
               "Parameters": dict(self.params), "Length": self.length, "Oversampling": samples,
               "Scaling": self.scaling}
        if self.name == "fir" and tr is not None:
            out["Parameters"]["step"] = self.fir_step(tr)
        if self.formula is not None:
            out["Formula"] = self.formula
        if self.curve is not None:
            out["Curve"] = {"time": list(self.curve[0]), "value": list(self.curve[1])}
        return out


def make(name: str = "double-gamma", params: Any = None, *, scaling: Optional[str] = None,
         formula: Optional[str] = None, curve: Any = None) -> HRFSpec:
    """Make a model. ``params`` (mapping or ``"k=v"``) may also hold ``length``, ``oversampling``,
    ``scaling``, ``formula`` and ``curve``; ``curve`` is (time, value) or CSV/TSV text."""
    key = _ALIASES.get(name, name)
    if key not in MODELS:
        raise ValueError(f"unknown hrf_model {name!r}; have spm, none, {', '.join(MODELS)}")
    model = MODELS[key]
    kw = parse_params(params)
    given = kw.pop("scaling", None)
    scaling = scaling or given or "sum"
    if scaling not in SCALINGS:
        raise ValueError(f"scaling must be one of {', '.join(SCALINGS)}, not {scaling!r}")
    formula = kw.pop("formula", None) if formula is None else formula
    curve = kw.pop("curve", None) if curve is None else curve
    length = kw.pop("length", None)
    oversampling = kw.pop("oversampling", None)
    if oversampling is not None:
        oversampling = int(_number(oversampling, "oversampling"))
        if not 1 <= oversampling <= 1000:
            raise ValueError("oversampling must be from 1 to 1000")
    if key == "boxcar":
        bad = set(kw) - set(_DOUBLE_GAMMA_KEYS)  # "none" has always ignored them
        kw = {}
    elif key == "formula":
        bad = set()
    else:
        bad = set(kw) - {p.name for p in model.params}
    if bad:
        raise ValueError(f"unknown hrf parameter(s) {sorted(bad)}")
    if (formula is not None) != (key == "formula"):
        raise ValueError("a formula goes with hrf_model 'formula', which needs one")
    if (curve is not None) != (key == "curve"):
        raise ValueError("a curve goes with hrf_model 'curve', which needs one")
    if curve is not None:
        curve = parse_curve(curve) if isinstance(curve, str) else _check_curve(*curve)
    values = {p.name: p.default for p in model.params}
    limits = {p.name: (p.low, p.high) for p in model.params}
    for k, v in kw.items():
        v = _number(v, f"parameter {k}")
        low, high = limits.get(k, (-_MAX_NUMBER, _MAX_NUMBER))
        if not low <= v <= high:
            raise ValueError(f"parameter {k} must be from {low:g} to {high:g}, not {v:g}")
        values[k] = v
    if formula is not None:
        compile_formula(formula, values)
        formula = " ".join(formula.split())
    if length is None:
        length = curve[0][-1] if curve is not None else model.length
    length = _number(length, "length")
    if not 0 < length <= 600:
        raise ValueError("length must be above 0 and at most 600 s")
    return HRFSpec(key, values, length, oversampling, scaling, formula, curve)


def resolve(model: Any = "spm", params: Optional[Mapping] = None) -> HRFSpec:
    """A spec from a name or a spec; ``params`` override the values of a spec."""
    if not isinstance(model, HRFSpec):
        return make(model, params)
    if not params:
        return model
    base = dict(model.params, length=model.length, scaling=model.scaling)
    if model.oversampling is not None:
        base["oversampling"] = model.oversampling
    base.update(params)
    return make(model.name, base, formula=model.formula, curve=model.curve)


#: What :func:`make` takes among the parameters and a record has beside them.
_BESIDE = ("length", "oversampling", "scaling", "formula", "curve")


def _read_number(value: Any, what: str, low: float = -_MAX_NUMBER,
                 high: float = _MAX_NUMBER) -> float:
    """A number that was read from a file: no text, finite and in its range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s: not a number: %.40r" % (what, value))
    if not low <= value <= high:  # NaN too
        raise ValueError("%s: must be from %g to %g, not %.40r" % (what, low, high, value))
    return float(value)


def from_record(record: Mapping) -> HRFSpec:
    """The model of :meth:`HRFSpec.record` (the sidecar JSON).

    Nothing is filled in: ValueError with the name of the field when one is missing, is no finite
    number or is out of its range."""
    if not isinstance(record, Mapping):
        raise ValueError("Response: not a mapping: %.40r" % (record,))

    def need(*keys: str) -> tuple:
        for key in keys:
            if key not in record:
                raise ValueError("%s: missing" % key)
        return tuple(record[key] for key in keys)

    name, given = need("Name", "Parameters")
    if not isinstance(name, str) or _ALIASES.get(name, name) not in MODELS:
        raise ValueError("Name: not a response model: %.40r" % (name,))
    if not isinstance(given, Mapping):
        raise ValueError("Parameters: not a mapping: %.40r" % (given,))
    known = {p.name: (p.low, p.high) for p in MODELS[_ALIASES.get(name, name)].params}
    for key in known:
        if key not in given:
            raise ValueError("Parameters.%s: missing" % key)
    params: dict = {}
    for key, value in given.items():
        what = "Parameters.%.40s" % " ".join(str(key).split())  # it stays one line
        if key not in known and (name != "formula" or key in _BESIDE):
            raise ValueError("%s: unknown" % what)
        params[key] = _read_number(value, what, *known.get(key, ()))
    length, scaling, samples = need("Length", "Scaling", "Oversampling")
    params["length"] = _read_number(length, "Length", 0.0, 600.0)
    if not isinstance(scaling, str) or scaling not in SCALINGS:
        raise ValueError("Scaling: not one of %s: %.40r" % (", ".join(SCALINGS), scaling))
    if samples is not None:  # None is the automatic choice
        params["oversampling"] = _read_number(samples, "Oversampling", 1, 1000)
        if params["oversampling"] % 1:
            raise ValueError("Oversampling: not a whole number: %.40r" % (samples,))
    curve = record.get("Curve")
    if curve is not None:
        if not isinstance(curve, Mapping) or not all(
                isinstance(curve.get(key), (list, tuple)) for key in ("time", "value")):
            raise ValueError("Curve: needs the lists time and value")
        curve = tuple([_read_number(v, "Curve.%s" % key) for v in curve[key]]
                      for key in ("time", "value"))
    return make(name, params, scaling=scaling, formula=record.get("Formula"), curve=curve)


def from_settings(data: Any) -> HRFSpec:
    """The model of the mapping that the settings of a saved analysis keep (name, params with the
    length, scaling, formula, curve), read as strictly as :func:`from_record`."""
    if not isinstance(data, Mapping):
        raise ValueError("Response: not a mapping: %.40r" % (data,))
    record = {key.capitalize(): data[key] for key in ("name", "scaling", "formula", "curve")
              if key in data}
    if "params" in data:
        record["Parameters"] = params = data["params"]
        if isinstance(params, Mapping):
            record["Parameters"] = {k: v for k, v in params.items()
                                    if k not in ("length", "oversampling")}
            record["Oversampling"] = params.get("oversampling")  # absent when it is automatic
            if "length" in params:
                record["Length"] = params["length"]
    curve = record.get("Curve")
    if isinstance(curve, (list, tuple)) and len(curve) == 2:
        record["Curve"] = {"time": curve[0], "value": curve[1]}
    return from_record(record)


# ---------------------------------------------------------------- presets

def shape(spec: HRFSpec) -> Optional[Tuple[float, Optional[float]]]:
    """(time to the peak, full width at half of it) in s of the kernel that is applied.

    The peak is the largest deflection. The kernel is 0 before the event, so a response that is
    above the half at 0 s begins there; the width is None when it does not come back to the half
    in its window. None for FIR and boxcar, which have no kernel."""
    if spec.name in ("fir", "boxcar"):
        return None
    step = min(0.01, spec.length / 1000.0)
    t = np.arange(0.0, spec.length, step)
    h = np.abs(spec._raw(t))
    top = int(np.argmax(h))
    half = 0.5 * h[top]

    def crossing(at: int) -> float:
        """Where the half is passed between the samples ``at`` and ``at + 1``."""
        return float(t[at] + step * (h[at] - half) / (h[at] - h[at + 1]))

    before = np.flatnonzero(h[:top] < half)
    after = np.flatnonzero(h[top:] < half)
    start = crossing(int(before[-1])) if before.size else 0.0
    width = crossing(top + int(after[0]) - 1) - start if after.size else None
    return float(t[top]), width


def shape_text(spec: HRFSpec) -> str:
    """"Peak 5.0 s, width 5.3 s" of :func:`shape`; "" for FIR and boxcar."""
    found = shape(spec)
    if found is None:
        return ""
    return "Peak %.1f s, width %s" % (
        found[0], "not reached" if found[1] is None else "%.1f s" % found[1])


@dataclass(frozen=True)
class Preset:
    """A response to choose: its name, its model with the parameters and where they come from.

    ``key`` is what a choice keeps; ``printed`` the time to the peak and the width in s as the
    paper prints them. An empty text is not known here."""
    key: str
    name: str
    spec: HRFSpec
    source: str = ""
    doi: str = ""
    species: str = ""
    state: str = ""
    stimulus: str = ""
    field: str = ""
    printed: Optional[Tuple[float, float]] = None
    own: bool = False

    def difference(self) -> str:
        """What is applied beside what the paper prints, "" when both agree within 10 percent."""
        found = None if self.printed is None else shape(self.spec)
        if found is None or all(now is not None and abs(now - was) <= 0.1 * was
                                for now, was in zip(found, self.printed)):
            return ""
        return "applied kernel: %s; paper prints %.4g and %.4g s" % (
            (shape_text(self.spec).lower(),) + tuple(self.printed))

    def parameters_text(self, tr: Optional[float] = None) -> str:
        """The model with the parameters that are applied at the TR ``tr`` (s; None: not known)."""
        units = {p.name: " s" if p.unit.startswith("s") else "" for p in self.spec.model.params}

        def text(name: str, value: float) -> str:
            if self.spec.name == "fir" and name == "step" and not value:  # 0: one TR
                return "step one TR" if tr is None else "step %.4g s (one TR)" % tr
            return "%s %.4g%s" % (name, value, units.get(name, ""))

        texts = [self.spec.model.title] + [text(k, v) for k, v in self.spec.params.items()]
        return ", ".join(texts + [self.spec.formula] * bool(self.spec.formula))

    def source_text(self) -> str:
        return ", ".join(t for t in (self.source, self.doi and "doi " + self.doi) if t)

    def study_text(self) -> str:
        """Species, state, stimulus and field strength; "" when no species belongs to it."""
        if not self.species:
            return ""
        return "; ".join([self.species] + ["%s: %s" % (name, text or "not recorded") for name, text
                                           in (("state", self.state), ("stimulus", self.stimulus),
                                               ("field", self.field))])

    def record(self) -> dict:
        """JSON-ready; :func:`from_preset_record` makes the same response from it."""
        found = shape(self.spec)
        response = self.spec.record()
        del response["Source"]  # that of the form, not of these parameters
        return {"Name": self.name, "Source": self.source, "DOI": self.doi, "Species": self.species,
                "State": self.state, "Stimulus": self.stimulus, "FieldStrength": self.field,
                "PaperPrints": None if self.printed is None else list(self.printed),
                "Applied": None if found is None else {"Peak": found[0], "Width": found[1]},
                "Note": self.difference(), "Response": response}


def _double(peak: float, undershoot: float, dispersion: float, ratio: float) -> HRFSpec:
    return make("double-gamma", {"peak": peak, "undershoot": undershoot, "ratio": ratio,
                                 "dispersion": dispersion, "u_dispersion": dispersion})


_RAT = {"doi": "10.1016/j.neuroimage.2019.116446", "species": "rat"}
#: The responses with published parameters; the first is the default.
PRESETS = (
    Preset("double-gamma", "human (SPM)", make("double-gamma"),
           MODELS["double-gamma"].source, species="human"),
    Preset("mouse", "mouse", _double(4.95, 8.69, 1.1, 1.0 / 1.8), "Chen 2023",
           doi="10.3389/fnins.2023.1187328", species="mouse",
           state="medetomidine with 0.2 % isoflurane", stimulus="hind paw, mechanical",
           field="9.4 T", printed=(3.35, 3.25)),
    Preset("rat", "rat", _double(3.7, 4.45, 0.5, 1.0 / 1.5), "Lambers 2020",
           stimulus="5 s or longer", **_RAT),
    Preset("rat, 1 s stimulus", "rat, 1 s stimulus", _double(4.0, 4.68, 0.4, 1.0 / 1.5),
           "repository of the authors of Lambers 2020", stimulus="1 s", **_RAT),
)
#: The common models with their default parameters.
COMMON = tuple(Preset(key, name, make(key), MODELS[key].source) for key, name in (
    ("gamma", "gamma"), ("gaussian", "gaussian"), ("fir", "FIR"), ("boxcar", "boxcar")))


def name_key(name: str) -> str:
    """Two names with the same key are one name: case and spaces do not count."""
    return " ".join(name.split()).casefold()


#: Names that no own response can have.
_TAKEN = frozenset(name_key(n) for p in PRESETS + COMMON for n in (p.key, p.name)).union(
    MODELS, _ALIASES)


def chosen(name: str, own: Sequence[Preset] = ()) -> Preset:
    """The response of a name: a preset, a model or one of ``own``. Its ``spec`` is what the GLM
    takes."""
    name = _ALIASES.get(name, name)
    for one in PRESETS + COMMON + tuple(own):
        if name in (one.key, one.name):
            return one
    raise ValueError("unknown response %r" % (name,))


def fields_of(spec: HRFSpec) -> Tuple[Param, ...]:
    """The parameters of a response that can be changed, with their limits."""
    known = {p.name: p for p in spec.model.params}
    return tuple(known.get(k, Param(k, v, "", -_MAX_NUMBER, _MAX_NUMBER))
                 for k, v in spec.params.items())


def _own_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Requires: name")
    name = " ".join(name.split())
    if len(name) > 60 or not name.isprintable():
        raise ValueError("Name: up to 60 characters")
    if name_key(name) in _TAKEN:
        raise ValueError("Name taken: %s" % name)
    return name


def own_preset(base: Preset, name: str, values: Optional[Mapping[str, Any]] = None) -> Preset:
    """``base`` under an own name, with other ``values`` of its parameters. Source and state stay
    only with the parameters they belong to."""
    name = _own_name(name)
    spec = resolve(base.spec, values)
    if spec.name not in ("fir", "boxcar"):
        spec.kernel(1.0)  # ValueError when there is no response in the window
    if spec == base.spec:
        return replace(base, key=name, name=name, own=True)
    return Preset(name, name, spec, "own parameters, begun from %s" % base.name, own=True)


def from_preset_record(record: Any, own: bool = True) -> Preset:
    """The response of :meth:`Preset.record`; ValueError when it is none. ``own``: its name must be
    free of those of the presets and models."""
    try:
        name = _own_name(record["Name"]) if own else str(record["Name"])
        spec = from_record(record["Response"])
        texts = [record.get(k, "") for k in ("Source", "DOI", "Species", "State", "Stimulus",
                                             "FieldStrength")]
        if not all(isinstance(t, str) for t in texts):
            raise ValueError("Source, state and the like must be texts")
        printed = record.get("PaperPrints")
        if printed is not None:
            peak, width = (_read_number(v, "PaperPrints", 0.0) for v in printed)
            printed = peak, width
        shape(spec)  # ValueError when there is no response in the window
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("not a response (%s: %s)" % (type(exc).__name__, exc)) from None
    key = name  # the choice of a preset is its key
    if not own:
        key = next((p.key for p in PRESETS + COMMON if p.name == name), name)
        own = key == name and name not in {p.name for p in PRESETS + COMMON}
    return Preset(key, name, spec, *texts, printed=printed, own=own)


_FILE = "brkraw-fmri responses"  # the key that tells such a file, with the version of its form


def read_own(path: Any) -> Tuple[List[Preset], List[str], List[Any]]:
    """(the own responses of a file, why others in it were left out, all entries as they stand).

    Of two entries with one name the first counts. OSError when the file cannot be read, ValueError
    when it is no file of responses."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("not a json file (%s)" % exc) from None
    if not isinstance(data, dict) or data.get(_FILE) != 1 \
            or not isinstance(data.get("responses"), list):
        raise ValueError("not a file of responses")
    good: List[Preset] = []
    bad: List[str] = []
    for number, entry in enumerate(data["responses"], 1):
        try:
            one = from_preset_record(entry)
            if name_key(one.name) in {name_key(p.name) for p in good}:
                raise ValueError("Name taken: %s" % one.name)
            good.append(one)
        except ValueError as exc:
            bad.append("entry %d: %s" % (number, exc))
    return good, bad, data["responses"]


def without(entries: Sequence[Any], name: str) -> List[Any]:
    """The entries of :func:`read_own` without the response ``name``; one of that name that cannot
    be read stays."""
    out: List[Any] = []
    gone = False
    for entry in entries:
        try:
            found = not gone and from_preset_record(entry).name == name
        except ValueError:
            found = False
        gone = gone or found
        if not found:
            out.append(entry)
    return out


def write_own(path: Any, entries: Sequence[Any]) -> None:
    """Write entries (:meth:`Preset.record`, or as :func:`read_own` gave them) to a file, whole or
    not at all."""
    target = os.path.realpath(os.path.expanduser(os.fspath(path)))  # a link stays one
    text = json.dumps({_FILE: 1, "responses": list(entries)}, indent=1) + "\n"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = "%s.%s.tmp" % (target, uuid.uuid4().hex)
    try:
        with open(part, "x", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if os.path.exists(target):
            shutil.copymode(target, part)
        os.replace(part, target)
    except BaseException:
        if os.path.exists(part):
            os.unlink(part)
        raise
