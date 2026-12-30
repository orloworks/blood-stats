"""Keep sklearn's fitted state and parameter semantics for feature transforms."""

import numpy as np
from sklearn import get_config, preprocessing as sk
from sklearn.utils.validation import check_is_fitted, validate_data

from ._backend import Unsupported, dense, run
from ._namespace import expose as _expose


def _transform(model, X, copy, inverse, reference):
    def kernel(lib):
        if not (model.copy if copy is None else copy):
            raise Unsupported("In-place transforms use sklearn")
        dense(X)
        if not isinstance(model, (sk.Normalizer, sk.Binarizer)):
            check_is_fitted(model)
        if hasattr(model, "feature_names_in_"):
            raise Unsupported("Named columns use sklearn")
        if not inverse:
            output = getattr(model, "_sklearn_output_config", {}).get("transform")
            if (output or get_config()["transform_output"]) != "default":
                raise Unsupported("Container conversion uses sklearn")
            validate_data(model, X, reset=False, skip_check_array=True)
        if X.shape[1] != getattr(model, "n_features_in_", X.shape[1]):
            raise Unsupported("Incompatible feature count")
        w = X.shape[1]
        if isinstance(model, sk.Normalizer):
            code = {"l1": 0, "l2": 1, "max": 2}.get(model.norm)
            if code is None:
                raise Unsupported("Unknown norm")
            return lib.normalize(X.ravel(), w, code).reshape(X.shape)
        mode = int(inverse)
        offset, scale = None, None
        if isinstance(model, sk.StandardScaler):
            if model.with_mean:
                offset = model.mean_
            if model.with_std:
                scale = model.scale_
        elif isinstance(model, sk.RobustScaler):
            offset, scale = model.center_, model.scale_
        elif isinstance(model, sk.MaxAbsScaler):
            scale = model.scale_
        elif isinstance(model, sk.MinMaxScaler):
            offset, scale = model.min_, model.scale_
            mode = int(not inverse)
        else:
            mode = 2
            offset = np.full(w, model.threshold, dtype=float)
        if offset is None:
            offset = np.zeros(w)
        if scale is None:
            scale = np.ones(w)
        if not (np.isfinite(offset).all() and np.isfinite(scale).all()):
            raise Unsupported("Undefined fitted feature")
        result = lib.affine(X.ravel(), offset, scale, mode).reshape(X.shape)
        if isinstance(model, sk.MinMaxScaler) and model.clip and not inverse:
            np.clip(result, *model.feature_range, out=result)
        return result

    return run(type(model).__name__, kernel, reference)


class _CopyTransform:
    def transform(self, X, copy=None):
        parent = super().transform
        return _transform(self, X, copy, False, lambda: parent(X, copy=copy))


class StandardScaler(_CopyTransform, sk.StandardScaler):
    def inverse_transform(self, X, copy=None):
        parent = super().inverse_transform
        return _transform(self, X, copy, True, lambda: parent(X, copy=copy))


class Normalizer(_CopyTransform, sk.Normalizer):
    pass


class Binarizer(_CopyTransform, sk.Binarizer):
    pass


class _Scaler:
    def transform(self, X):
        parent = super().transform
        return _transform(self, X, None, False, lambda: parent(X))

    def inverse_transform(self, X):
        parent = super().inverse_transform
        return _transform(self, X, None, True, lambda: parent(X))


class MinMaxScaler(_Scaler, sk.MinMaxScaler):
    pass


class MaxAbsScaler(_Scaler, sk.MaxAbsScaler):
    pass


class RobustScaler(_Scaler, sk.RobustScaler):
    pass


_expose(globals())
