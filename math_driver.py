from __future__ import annotations
import math
import time
import functools
from dataclasses import dataclass, field
from typing import Callable, Any, Iterable
import numpy as np

try:
    import numexpr as ne
    HAS_NUMEXPR = True
except ImportError:
    HAS_NUMEXPR = False
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
try:
    import mpmath as mp
    HAS_MPMATH = True
except ImportError:
    HAS_MPMATH = False

@dataclass
class Backend:
    name: str
    func: Callable[..., Any]

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

class Benchmark:

    def __init__(self, repeats: int = 3, warmup: int = 1):
        self.repeats = repeats
        self.warmup = warmup

    def measure(self, backend: Backend, args: tuple, kwargs: dict) -> float:
        for _ in range(self.warmup):
            try:
                backend(*args, **kwargs)
            except Exception:
                return float("inf")
        best = float("inf")
        for _ in range(self.repeats):
            t0 = time.perf_counter()
            try:
                backend(*args, **kwargs)
            except Exception:
                return float("inf")
            dt = time.perf_counter() - t0
            best = min(best, dt)
        return best

    def pick_best(
        self,
        backends: list[Backend],
        args: tuple,
        kwargs: dict,
    ) -> tuple[Backend, dict[str, float]]:
        timings: dict[str, float] = {}
        best: Backend | None = None
        best_t = float("inf")
        for b in backends:
            t = self.measure(b, args, kwargs)
            timings[b.name] = t
            if t < best_t:
                best_t, best = t, b
        assert best is not None
        return best, timings

@dataclass
class _CacheKey:
    op: str
    kind: str         
    dtype: str


@dataclass
class MathDriver:
    benchmark: Benchmark = field(default_factory=Benchmark)
    _registry: dict[str, list[Backend]] = field(default_factory=dict)
    _cache: dict[_CacheKey, Backend] = field(default_factory=dict)
    verbose: bool = True

    def register(self, op_name: str, backends: list[Backend]) -> None:
        if not backends:
            raise ValueError(f"Нет backend'ов для операции {op_name!r}")
        self._registry[op_name] = backends

    @staticmethod
    def _key(op: str, data: Any) -> _CacheKey:
        if isinstance(data, np.ndarray):
            kind = f"ndarray:{data.size}"
            dtype = str(data.dtype)
        elif isinstance(data, (list, tuple)):
            kind = f"seq:{len(data)}"
            dtype = type(data[0]).__name__ if data else "empty"
        else:
            kind = f"scalar:{type(data).__name__}"
            dtype = type(data).__name__
        return _CacheKey(op=op, kind=kind, dtype=dtype)

    def run(self, op_name: str, data: Any, *extra, force_rebench: bool = False):
        if op_name not in self._registry:
            raise KeyError(f"Операция {op_name!r} не зарегистрирована")
        key = self._key(op_name, data)
        if not force_rebench and key in self._cache:
            backend = self._cache[key]
            return backend(data, *extra)
        backends = self._registry[op_name]
        best, timings = self.benchmark.pick_best(
            backends, args=(data, *extra), kwargs={}
        )
        self._cache[key] = best
        if self.verbose:
            pretty = ", ".join(f"{n}={t*1e6:.1f}µs" for n, t in timings.items())
            print(f"[driver] {op_name} key={key.kind} -> {best.name} ({pretty})")
        return best(data, *extra)

    def clear_cache(self) -> None:
        self._cache.clear()

def _make_math_backends() -> MathDriver:
    driver = MathDriver()

    def sin_math(x):
        if isinstance(x, np.ndarray):
            return np.vectorize(math.sin, otypes=[float])(x)
        return math.sin(x)

    def sin_numpy(x):
        return np.sin(x)

    def sin_numexpr(x):
        arr = np.asarray(x, dtype=np.float64)
        return ne.evaluate("sin(arr)")
    sin_backends = [
        Backend("math", sin_math),
        Backend("numpy", sin_numpy),
    ]
    if HAS_NUMEXPR:
        sin_backends.append(Backend("numexpr", sin_numexpr))
    driver.register("sin", sin_backends)
    driver.register("sqrt", [
        Backend("math", lambda x: np.sqrt(x) if isinstance(x, np.ndarray) else math.sqrt(x)),
        Backend("numpy", np.sqrt),
    ])
  
    def sum_python(x: Iterable) -> float:
        return float(sum(x))
    driver.register("sum", [
        Backend("python", sum_python),
        Backend("numpy", lambda x: float(np.sum(x))),
    ])
    if HAS_NUMBA:
        @njit(cache=True)
      
        def _dot_numba(a, b):
            s = 0.0
            for i in range(a.shape[0]):
                s += a[i] * b[i]
            return s
        driver.register("dot", [
            Backend("numpy", np.dot),
            Backend("numba", _dot_numba),
        ])
    else:
        driver.register("dot", [Backend("numpy", np.dot)])
    if HAS_MPMATH:
        driver.register("log", [
            Backend("math", lambda x: np.log(x) if isinstance(x, np.ndarray) else math.log(x)),
            Backend("mpmath", lambda x: float(mp.log(x))),
        ])
    else:
        driver.register("log", [Backend("math", math.log)])
    return driver

if __name__ == "__main__":
    driver = _make_math_backends()
    print("=== sin по скаляру ===")
    print(driver.run("sin", 0.5))
    print("\n=== sin по массиву из 10 элементов ===")
    small = np.linspace(0, 1, 10)
    print(driver.run("sin", small))
    print("\n=== sin по массиву из 1 000 000 элементов ===")
    big = np.linspace(0, 1, 1_000_000)
    print(driver.run("sin", big)[:5])
    print("\n=== sum (список vs numpy) ===")
    print(driver.run("sum", list(range(100_000))))
    print("\n=== log (высокая точность mpmath) ===")
    print(driver.run("log", 2.0))
    print("\n=== dot (numpy vs numba) ===")
    a = np.random.random(1_000_000)
    b = np.random.random(1_000_000)
    print(driver.run("dot", a, b))
