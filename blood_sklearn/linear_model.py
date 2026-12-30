"""scikit-learn solvers and fitted state with optional Blood prediction."""

import numpy as np
from sklearn import linear_model as sk
from sklearn.utils.validation import check_is_fitted, validate_data

from ._backend import Unsupported, dense, run
from ._namespace import expose as _expose


def _scores(model, X, reference, *, classifier=False):
    def kernel(lib):
        check_is_fitted(model)
        dense(X)
        if hasattr(model, "feature_names_in_"):
            raise Unsupported("Named columns use sklearn")
        validate_data(model, X, reset=False, skip_check_array=True)
        coef = model.coef_
        if type(coef) is not np.ndarray or coef.dtype != np.float64:
            raise Unsupported("Expected dense float64 weights")
        targets = 1 if coef.ndim == 1 else coef.shape[0]
        bias = np.broadcast_to(model.intercept_, (targets,))
        length = X.shape[0] * targets
        result = lib.linear(
            X.ravel(), coef.ravel(), bias, dict(capacity=length, length=length)
        )
        if result["status"] != 1:
            raise ValueError(f"Linear prediction failed with status {result['status']}")
        values = result["values"]
        if coef.ndim == 1 or (classifier and targets == 1):
            return values
        return values.reshape(-1, targets)

    return run(type(model).__name__, kernel, lambda: reference(X))


class _Regression:
    def predict(self, X):
        return _scores(self, X, super().predict)


class LinearRegression(_Regression, sk.LinearRegression):
    pass


class Ridge(_Regression, sk.Ridge):
    pass


class Lasso(_Regression, sk.Lasso):
    pass


class ElasticNet(_Regression, sk.ElasticNet):
    pass


class LogisticRegression(sk.LogisticRegression):
    def decision_function(self, X):
        return _scores(self, X, super().decision_function, classifier=True)


_expose(globals())
