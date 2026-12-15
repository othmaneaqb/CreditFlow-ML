"""Load the verified notebook model definitions for the Streamlit demo.

The notebooks remain the source of truth. Only their top-level function and class
definitions are loaded; experiment cells and test-set evaluation are never run here.
"""

import ast
from functools import lru_cache
from itertools import combinations_with_replacement
import itertools
import json

import numpy as np
from threadpoolctl import threadpool_limits

from common import ROOT, R_FEATURES, C_FEATURES, load_task


NOTEBOOKS = {
    "M1": "01_linear.ipynb",
    "M2": "02_polynomial.ipynb",
    "M3": "03_logistic.ipynb",
    "M4": "04_nonlinear_logistic.ipynb",
    "M5": "05_knn.ipynb",
}
CLASS_NAMES = {
    "M1": "M1Linear",
    "M2": "M2PolyRegression",
    "M3": "M3LogisticRegression",
    "M4": "M4NonlinearLogisticRegression",
    "M5": "M5KNN",
}


@lru_cache(maxsize=5)
def model_class(member):
    """Extract a member's own model code, without executing notebook cells."""
    if member not in NOTEBOOKS:
        raise ValueError(f"Unknown model: {member}")
    path = ROOT / "notebooks" / NOTEBOOKS[member]
    notebook = json.loads(path.read_text(encoding="utf-8"))
    definitions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue  # Notebook magic or display-only cell.
        definitions.extend(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
    names = [node.name for node in definitions]
    if CLASS_NAMES[member] not in names:
        raise RuntimeError(f"Model definition missing from {path}")
    module = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    scope = {
        "np": np,
        "itertools": itertools,
        "combinations_with_replacement": combinations_with_replacement,
        "threadpool_limits": threadpool_limits,
        "m2_R_FEATURES": R_FEATURES,
    }
    exec(compile(module, str(path), "exec"), scope)
    return scope[CLASS_NAMES[member]]


@lru_cache(maxsize=5)
def fitted_model(member):
    """Fit the frozen validation choice on the shared training split only."""
    params = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["params"][member]
    task = "R" if member in ("M1", "M2") else "C"
    data = load_task(task)
    cls = model_class(member)
    if member == "M1":
        model = cls(lr=params["lr"], epochs=params["epochs"], scale=params["scale"])
    elif member == "M2":
        model = cls(features=params["features"], degree=params["degree"], lam=params["lam"], lr=params["lr"], n_iters=4000)
    elif member == "M3":
        model = cls(learning_rate=params["learning_rate"], n_iterations=params["n_iterations"])
    elif member == "M4":
        model = cls(degree=params["degree"], learning_rate=params["learning_rate"], n_iterations=params["n_iterations"])
    else:
        model = cls(k=params["k"], scale=params["scale"])
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(data["X_train"], data["y_train"])
    if getattr(model, "diverged", False):
        raise RuntimeError(f"{member} diverged while fitting")
    return model


def predict_row(member, row, model=None):
    """Return one raw prediction (and score for classification)."""
    features = R_FEATURES if member in ("M1", "M2") else C_FEATURES
    values = np.array([[row[name] for name in features]], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All feature values must be finite")
    model = fitted_model(member) if model is None else model
    prediction = model.predict(values)
    result = {"prediction": float(prediction[0])}
    if member in ("M3", "M4", "M5"):
        result["score"] = float(model.predict_score(values)[0])
    return result


@lru_cache(maxsize=1)
def fitted_models():
    """Build all five models once, before handling page or customer changes."""
    return {member: fitted_model(member) for member in NOTEBOOKS}


def next_action(score):
    if score < 0.30:
        return "Routine follow-up"
    if score < 0.70:
        return "Repayment reminder"
    return "Offer repayment-support contact"
