"""Command-line interface for kinemprobe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from .benchmark import detect_percolation_onset, sweep_dbscan
from .cmd_validation import evaluate_cmd_residuals, fit_empirical_ms_ridge
from .nulls import run_null_benchmark
from .phase_space import add_phase_space_columns


def _load_with_phase_space(csv_path: str, verify_astropy: bool = True):
    df = pd.read_csv(csv_path)
    return add_phase_space_columns(df, verify_astropy=verify_astropy)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kinemprobe",
        description="Percolation mapping, null testing, and CMD validation for Galactic velocity-space clustering.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Verify 6D ICRS->Galactic transform and summarize catalog quality.")
    p_audit.add_argument("csv", help="Input Gaia-like CSV with ra, dec, parallax, pmra, pmdec, radial_velocity.")
    p_audit.add_argument("--no-verify", action="store_true", help="Skip Astropy SkyCoord cross-check.")
    p_audit.add_argument("--out", help="Optional JSON output path.")

    p_sweep = sub.add_parser("sweep", help="Run DBSCAN (eps, MinPts) percolation sweep.")
    p_sweep.add_argument("csv", help="Input Gaia-like CSV.")
    p_sweep.add_argument("--out", required=True, help="Output CSV path for sweep results.")
    p_sweep.add_argument("--eps", nargs="+", type=float, default=None, help="Custom epsilon values (km/s).")
    p_sweep.add_argument("--minpts", nargs="+", type=int, default=None, help="Custom MinPts values.")

    p_nulls = sub.add_parser("nulls", help="Run featureless null-model false-positive suite.")
    p_nulls.add_argument("csv", help="Input Gaia-like CSV.")
    p_nulls.add_argument("--trials", type=int, default=20, help="Realizations per null model.")
    p_nulls.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_nulls.add_argument("--models", nargs="+", default=["gaussian", "gmm3", "shuffled"])
    p_nulls.add_argument("--out", required=True, help="Output JSON summary path.")

    p_cmd = sub.add_parser("cmd", help="Evaluate empirical main-sequence ridge residuals for cluster labels.")
    p_cmd.add_argument("csv", help="Input Gaia-like CSV containing photometry.")
    p_cmd.add_argument("--labels", required=True, help="CSV with a 'label' column aligned row-for-row with input.")
    p_cmd.add_argument("--exclude-clustered", action="store_true", help="Exclude label>=0 stars from ridge & field.")
    p_cmd.add_argument("--draws", type=int, default=1000, help="Colour-matched field bootstrap draws.")
    p_cmd.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_cmd.add_argument("--out", required=True, help="Output JSON path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        _, _, _, audit = _load_with_phase_space(args.csv, verify_astropy=not args.no_verify)
        text = json.dumps(audit, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.command == "sweep":
        _, xyz, uvw, _ = _load_with_phase_space(args.csv, verify_astropy=True)
        kwargs = {"xyz": xyz}
        if args.eps is not None:
            kwargs["eps_grid"] = args.eps
        if args.minpts is not None:
            kwargs["minpts_grid"] = args.minpts
        df_sweep = sweep_dbscan(uvw, **kwargs)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df_sweep.to_csv(args.out, index=False)
        minpts_check = 10 if 10 in set(df_sweep["minpts"]) else int(df_sweep["minpts"].iloc[0])
        onset = detect_percolation_onset(df_sweep, minpts=minpts_check)
        print(json.dumps({"rows": int(len(df_sweep)), "percolation": onset, "out": args.out}, indent=2))
        return 0

    if args.command == "nulls":
        _, _, uvw, _ = _load_with_phase_space(args.csv, verify_astropy=True)
        summary, _ = run_null_benchmark(
            uvw,
            null_models=tuple(args.models),
            n_realizations=args.trials,
            seed=args.seed,
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved null-model benchmark summary to {args.out}")
        return 0

    if args.command == "cmd":
        df_ps, _, _, _ = _load_with_phase_space(args.csv, verify_astropy=False)
        lbl_df = pd.read_csv(args.labels)
        if "label" not in lbl_df.columns or len(lbl_df) != len(df_ps):
            raise ValueError("Labels CSV must contain a 'label' column matching input row count.")
        labels = lbl_df["label"].to_numpy()
        excl = (labels >= 0) if args.exclude_clustered else None
        ridge = fit_empirical_ms_ridge(df_ps["bp_rp"].to_numpy(), df_ps["M_G"].to_numpy(), exclude_mask=excl)
        group_masks = {f"cluster_{int(k)}": (labels == k) for k in sorted(set(labels)) if k >= 0}
        res = evaluate_cmd_residuals(
            df_ps["bp_rp"].to_numpy(),
            df_ps["M_G"].to_numpy(),
            group_masks=group_masks,
            ridge=ridge,
            field_exclude_mask=excl,
            n_draws=args.draws,
            seed=args.seed,
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved CMD residual evaluation for {len(res)} clusters to {args.out}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
