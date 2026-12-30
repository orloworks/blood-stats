"""Mirror public sklearn modules on demand, without replacing sklearn objects."""

from functools import lru_cache, wraps
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
import inspect
import json
from pathlib import Path
import sys

from sklearn.base import BaseEstimator

from ._backend import fallback

_API = json.loads(Path(__file__).with_name("api.json").read_text())
_MODULES = frozenset(_API["modules"])
_PREFIX = __package__ + "."
_HOST = {
    "",
    "base",
    "compose",
    "datasets",
    "exceptions",
    "experimental",
    "model_selection",
    "pipeline",
    "utils",
}
_NUMERIC_UTILS = {
    "utils.arrayfuncs",
    "utils.class_weight",
    "utils.extmath",
    "utils.graph",
    "utils.random",
    "utils.sparsefuncs",
    "utils.sparsefuncs_fast",
    "utils.stats",
}
_KERNELS = {
    "preprocessing.StandardScaler": "affine",
    "preprocessing.MinMaxScaler": "affine",
    "preprocessing.MaxAbsScaler": "affine",
    "preprocessing.RobustScaler": "affine",
    "preprocessing.Binarizer": "affine",
    "preprocessing.Normalizer": "normalize",
    "linear_model.LinearRegression": "linear",
    "linear_model.Ridge": "linear",
    "linear_model.Lasso": "linear",
    "linear_model.ElasticNet": "linear",
    "linear_model.LogisticRegression": "linear",
    "metrics.mean_absolute_error": "regression",
    "metrics.mean_squared_error": "regression",
    "metrics.root_mean_squared_error": "regression",
    "metrics.r2_score": "regression",
}
_NAMES = frozenset(_API["documented"] + _API["additional_exports"])


def coverage():
    """Map API paths to their eligible Blood kernel or the sklearn implementation."""
    return {name: _KERNELS.get(name, "sklearn") for name in sorted(_NAMES)}


def _guard(fn, path):
    @wraps(fn)
    def delegated(*args, **kwargs):
        fallback(path)
        return fn(*args, **kwargs)

    return delegated


class _Method:
    """Preserve sklearn's conditional method availability and original signature."""

    def __init__(self, descriptor, path):
        self.descriptor = descriptor
        self.path = path

    def __get__(self, instance, owner):
        target = self.descriptor.__get__(instance, owner)
        if inspect.ismethod(target):
            # Keep the instance binding for pickle and joblib, including available_if.
            return _guard(target.__func__, self.path).__get__(target.__self__, owner)
        return _guard(target, self.path)


@lru_cache(maxsize=None)
def _estimator(original, module, name):
    # Inherit the original constructor, tags, metadata routing and fitted state.
    # Install guards after class creation so sklearn doesn't wrap transform twice.
    cls = type(
        name, (original,), {"__module__": _PREFIX + module, "__doc__": original.__doc__}
    )
    for operation in dir(original):
        if operation.startswith(("_", "set_")) or operation in {
            "get_metadata_routing",
            "get_params",
            "get_feature_names_out",
        }:
            continue
        descriptor = inspect.getattr_static(original, operation, None)
        path = f"{module}.{name}.{operation}"
        if inspect.isfunction(descriptor):
            method = _guard(descriptor, path)
            method.__module__ = cls.__module__
            method.__qualname__ = f"{name}.{operation}"
            setattr(cls, operation, method)
        elif hasattr(descriptor, "__get__") and not isinstance(descriptor, property):
            setattr(cls, operation, _Method(descriptor, path))
    return cls


def expose(namespace):
    """Use real, locally implemented methods first, then resolve upstream names."""
    name = namespace["__name__"]
    path = name.removeprefix(_PREFIX) if name != __package__ else ""
    upstream = import_module("sklearn." + path if path else "sklearn")
    namespace["__all__"] = getattr(
        upstream, "__all__", [n for n in vars(upstream) if not n.startswith("_")]
    )
    children = {m.rsplit(".", 1)[-1] for m in _MODULES if m.rpartition(".")[0] == path}

    def resolve(key):
        if key in children:
            return import_module(name + "." + key)
        if (
            key.startswith("_")
            and key != "__version__"
            and f"{path}.{key}" not in _NAMES
        ):
            raise AttributeError(key)
        value = getattr(upstream, key)
        if path.partition(".")[0] not in _HOST or path in _NUMERIC_UTILS:
            if (
                inspect.isclass(value)
                and issubclass(value, BaseEstimator)
                and value is not BaseEstimator
            ):
                value = _estimator(value, path, key)
            elif inspect.isroutine(value) and (
                getattr(value, "__module__", None) or ""
            ).startswith("sklearn."):
                value = _guard(value, path + "." + key)
                # A function sent to a joblib worker must resolve back to this guard.
                value.__module__ = name
                value.__qualname__ = key
        namespace[key] = value
        return value

    namespace["__getattr__"] = resolve
    namespace["__dir__"] = lambda: sorted(
        set(dir(upstream)) | children | set(namespace)
    )


class _PublicModules(MetaPathFinder, Loader):
    """Only handle named blood_sklearn modules that have no local Python file."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        key = fullname[len(_PREFIX) :]
        if key not in _MODULES:
            return None
        package = any(m.startswith(key + ".") for m in _MODULES)
        return ModuleSpec(fullname, self, is_package=package)

    def exec_module(self, module):
        expose(vars(module))


def install():
    # Appending preserves normal resolution, including the real adapter modules.
    if not any(isinstance(finder, _PublicModules) for finder in sys.meta_path):
        sys.meta_path.append(_PublicModules())
