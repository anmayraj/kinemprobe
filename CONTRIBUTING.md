# Contributing to kinemprobe

Thank you for your interest in contributing to `kinemprobe`!

## Reporting Issues

- Use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) template for unexpected behavior, numerical discrepancies, or crashes.
- Use the [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md) template to propose new clustering methods, null models, reference catalogs, or diagnostics.
- Include your Python version and the versions of `numpy`, `scipy`, `scikit-learn`, and `astropy`.

## Development Workflow

1. Fork the repository and create a feature branch from `main`.
2. Install in editable mode with test dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
3. Keep scientific transformations exact and deterministic (accept explicit `seed` / `np.random.Generator` arguments; avoid global random state).
4. Add unit tests under `tests/` covering every new function or edge case.
5. Run the test suite before opening a pull request:
   ```bash
   pytest -v
   ```

## Scientific Integrity Standards

- Never silently alter coordinate conventions: `kinemprobe` uses right-handed heliocentric Galactic Cartesian `(X, Y, Z)` [pc] and `(U, V, W)` [km/s] with `+X/+U` toward the Galactic Centre, `+Y/+V` toward Galactic rotation, and `+Z/+W` toward the North Galactic Pole.
- Verify any new kinematic transformation against `astropy.coordinates.SkyCoord` in tests.
- Document primary literature citations and licenses for any added reference catalog.
