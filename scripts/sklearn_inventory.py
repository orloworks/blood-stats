"""Regenerate the pinned public name inventory from the 1.8 API index and wheel."""

from argparse import ArgumentParser
from html.parser import HTMLParser
from importlib import import_module
import json
from pathlib import Path
import pkgutil
from urllib.request import urlopen

import sklearn
from sklearn.experimental import enable_halving_search_cv, enable_iterative_imputer  # noqa: F401

INDEX = "https://scikit-learn.org/1.8/api/index.html"
DEST = Path(__file__).resolve().parents[1] / "blood_sklearn" / "api.json"


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href", "")
        if tag == "a" and "/generated/sklearn." in href and href.endswith(".html"):
            self.names.add(href.rsplit("/generated/sklearn.", 1)[1][:-5])


def public_children(module):
    return {
        m.name
        for m in pkgutil.iter_modules(module.__path__)
        if not m.name.startswith("_") and m.name not in ("tests", "conftest")
    }


def generate(documented):
    if sklearn.__version__ != "1.8.0":
        raise RuntimeError("Regenerate with scikit-learn 1.8.0")
    modules = {p.rpartition(".")[0] for p in documented}
    modules.update(public_children(sklearn))
    modules.update("utils." + m for m in public_children(sklearn.utils))
    modules.update("experimental." + m for m in public_children(sklearn.experimental))
    exported = set()
    for path in sorted(modules):
        if path.startswith("experimental."):
            continue
        module = import_module("sklearn." + path) if path else sklearn
        for name in getattr(module, "__all__", ()):
            exported.add(f"{path}.{name}" if path else name)
    return {
        "version": sklearn.__version__,
        "source": INDEX,
        "modules": sorted(modules - {""}),
        "documented": sorted(documented),
        "additional_exports": sorted(exported - documented),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--html", type=Path, help="Use a local copy of the official API index"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    index = Index()
    index.feed(
        args.html.read_text()
        if args.html
        else urlopen(INDEX, timeout=30).read().decode()
    )
    if (
        not {"base.BaseEstimator", "metrics.r2_score", "preprocessing.StandardScaler"}
        <= index.names
    ):
        raise RuntimeError("Unrecognized sklearn index")
    text = json.dumps(generate(index.names), indent=2) + "\n"
    if args.check:
        if DEST.read_text() != text:
            raise SystemExit("The public API inventory changed")
    else:
        DEST.write_text(text)
    print(len(index.names), "documented sklearn API paths")
