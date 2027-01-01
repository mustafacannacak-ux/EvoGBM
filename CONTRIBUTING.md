# Contributing

Thanks for taking the time to look at EvoGBM. Bug reports, small fixes and
benchmark results on new datasets are all useful.

## Reporting a bug

Open an issue with:

- the EvoGBM, Python, NumPy, Numba and scikit-learn versions
  (`python -c "import evogbm, numpy, numba, sklearn; print(evogbm.__version__, numpy.__version__, numba.__version__, sklearn.__version__)"`),
- a short script that reproduces the problem, ideally on a scikit-learn toy
  dataset or synthetic data,
- what you expected and what happened instead (full traceback if there is one).

If the problem only shows up with a fixed `random_state`, please include it.

## Setting up

```bash
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

The first test run is slow because Numba compiles the kernels; later runs use
the cache.

## Before opening a pull request

```bash
ruff check .
python -m pytest
```

To work on the documentation:

```bash
pip install -e ".[docs]"
mkdocs serve
```

The figures of the docs and the README are drawn by
`python benchmarks/make_docs_figures.py`, which needs the `benchmarks` extra.

A few conventions:

- Keep pull requests focused. A bug fix and a refactor are easier to review
  as two PRs.
- Add a test for every bug fix, and for new parameters.
- Public classes use NumPy-style docstrings; the API reference is generated
  from them.
- Anything that changes results for a fixed `random_state` should be called
  out in the PR description.
- Add a line under `## [Unreleased]` in `CHANGELOG.md`.

The Numba kernels in `evogbm/core/` run with `fastmath` disabled on purpose
(it breaks `NaN` routing). Please keep it that way.

## Releases

Maintainers bump `__version__` in `evogbm/__init__.py`, move the changelog
entries under a new version heading, and publish a GitHub release. The
`Publish to PyPI` workflow builds and uploads the package; it fails if the tag
does not match `__version__`.
