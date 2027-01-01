# Installation

EvoGBM requires **Python 3.10+** and installs cleanly via `pip`.

## Core Dependencies

- `numpy>=1.24`
- `pandas>=2.0`
- `numba>=0.58`
- `scikit-learn>=1.6`

## Install from PyPI

```bash
pip install evogbm
```

To upgrade to the latest release:

```bash
pip install --upgrade evogbm
```

## Optional Dependency Groups

=== "Benchmarks & Visualization"

    Installs XGBoost, LightGBM, CatBoost, SciPy, Matplotlib, Pillow and PyArrow for reproducing the benchmarks and figures:

    ```bash
    pip install "evogbm[benchmarks]"
    ```

=== "Development & Packaging"

    Installs `pytest`, `ruff`, `build` and `twine`:

    ```bash
    pip install "evogbm[dev]"
    ```

=== "Documentation"

    Installs MkDocs Material and `mkdocstrings` for building these docs locally:

    ```bash
    pip install "evogbm[docs]"
    mkdocs serve
    ```

## Install from Source (GitHub)

```bash
# Latest main branch
pip install git+https://github.com/mustafacannacak-ux/EvoGBM.git

# Editable developer install
git clone https://github.com/mustafacannacak-ux/EvoGBM.git
cd EvoGBM
pip install -e ".[dev]"
```

## Verify Installation

```bash
python -c "import evogbm; from evogbm import EvoGBMClassifier, EvoGBMRegressor; print(evogbm.__version__)"
```

!!! note "First-run Numba JIT warm-up"
    The very first `.fit()` after installation compiles the Numba kernels, which takes several seconds. The result is cached on disk, so later calls and new Python sessions skip this step and finish in roughly `0.03–0.12 s` on the binary and regression benchmarks.
