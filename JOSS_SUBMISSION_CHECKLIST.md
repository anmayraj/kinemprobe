# JOSS Submission Checklist & Strategy (`kinemprobe`)

> **Important JOSS Desk-Rejection Guardrail:**  
> JOSS (*Journal of Open Source Software*, `$0` Diamond OA, indexed, permanent DOI) explicitly requires **sustained open-source development history** (typically **~6 months** of real commits, issues, releases, and documentation) rather than a single bulk code dump right before submission.

## Ready Now (`v0.1.0`)
- [x] OSI-approved **MIT License** (`LICENSE`)
- [x] Installable Python package (`pyproject.toml`, `src/kinemprobe/`) with CLI (`kinemprobe`)
- [x] Automated `pytest` suite (`20/20` passing locally in ~5 s)
- [x] GitHub Actions CI matrix (`.github/workflows/ci.yml`, Python 3.11–3.13)
- [x] Community health files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue templates)
- [x] Documentation (`README.md`, `docs/quickstart.md`, `examples/gaia_50pc_quickstart.py`)
- [x] Verified real-data parity on Gaia DR3 50 pc (`N = 27,723`, `max |dv| = 1.14e-13 km/s` vs Astropy)
- [x] Draft JOSS paper (`paper/paper.md` + `paper/paper.bib`, verified DOIs, plain-text title, ORCID)

## Before Submitting to JOSS (Next Steps)
1. **Create public GitHub repo:** `https://github.com/anmayraj/kinemprobe`, push `v0.1.0`, confirm GitHub Actions CI passes green.
2. **Grow real development history honestly (3–6 months of meaningful updates):**
   - `v0.2.0`: Add **6D scaled / Mahalanobis clustering adapters** and **Gaia TAP query helper** (`astroquery` / GAVO TAP mirror).
   - `v0.3.0`: Add **CMD plotting helper**, **HTML/Markdown diagnostic report generator**, and **100 pc / custom-distance benchmark tutorial**.
   - `v0.4.0`: Publish to **PyPI** (`pip install kinemprobe`), add **Sphinx/MkDocs** hosted docs (GitHub Pages / Read the Docs).
   - Use real GitHub Issues/PRs/releases with honest timestamps — never backdate commits.
3. **Link to Zenodo** when ready for `v1.0.0` (separate repo & fresh Zenodo DOI from the JoAA paper).
4. **Update `paper/paper.md`** with exact software release, PyPI install instructions, any added features, and JoAA DOI once accepted/published.
5. **Submit at** https://joss.theoj.org/papers/new (free, `$0`, open GitHub-issue peer review).
