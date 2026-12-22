# Citation & Versioning

## Citing EvoGBM

If you use **EvoGBM** in academic research, please cite:

```bibtex
@article{nacak2026evogbm,
  author  = {Nacak, Mustafa Can and {\.I}{\c{c}}en, Duygu},
  title   = {EvoGBM: Evolutionary Oblique Gradient Boosting Machine with Second-Order Analytic Leaf Optimization},
  year    = {2026},
  note    = {Department of Statistics / Data Science Graduate Program, Hacettepe University}
}
```

GitHub also exposes a **Cite this repository** button powered by [`CITATION.cff`](https://github.com/mustafacannacak-ux/EvoGBM/blob/main/CITATION.cff).

## Single-Source Versioning & Release Flow

The package version lives in a single place: `evogbm/__init__.py` (`__version__`). `pyproject.toml` reads it dynamically via `setuptools`.

To publish a new version (for example `0.1.1`):

1. Update `__version__` in `evogbm/__init__.py` and record notes in `CHANGELOG.md`.
2. Commit and push to `main`.
3. Tag and create a GitHub Release (`v0.1.1`):
   ```bash
   git tag -a v0.1.1 -m "Release v0.1.1"
   git push origin v0.1.1
   ```
4. Publishing the GitHub Release triggers `.github/workflows/publish.yml`, which validates the tag matches `__version__`, builds wheel and sdist, and publishes to PyPI via **Trusted Publishing (OIDC)**. Read the Docs automatically rebuilds `stable/` for the new tag.
