"""kinemprobe: Diagnostic benchmarking and validation for Galactic velocity-space clustering."""

from .phase_space import (
    K_PM_FACTOR,
    T_ICRS_TO_GAL,
    add_phase_space_columns,
    icrs_to_galactic_6d,
    icrs_to_galactic_astropy,
    propagate_measurement_errors,
)
from .references import (
    CANONICAL_BANYAN_2018,
    best_jaccard_overlap,
    load_reference_catalog,
    match_clusters_to_references,
)
from .metrics import (
    cluster_summary,
    k_distance_curves,
    partition_agreement,
)
from .benchmark import (
    benchmark_algorithms,
    detect_percolation_onset,
    run_error_stability,
    run_quality_cut_sensitivity,
    run_subsample_stability,
    sweep_dbscan,
)
from .nulls import (
    FittedGMMNull,
    fit_gmm_null,
    run_null_benchmark,
    sample_gaussian_null,
    sample_gmm_null,
    sample_shuffled_null,
)
from .cmd_validation import (
    EmpiricalMSRidge,
    evaluate_cmd_residuals,
    fit_empirical_ms_ridge,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "T_ICRS_TO_GAL",
    "K_PM_FACTOR",
    "icrs_to_galactic_6d",
    "icrs_to_galactic_astropy",
    "add_phase_space_columns",
    "propagate_measurement_errors",
    "CANONICAL_BANYAN_2018",
    "load_reference_catalog",
    "match_clusters_to_references",
    "best_jaccard_overlap",
    "cluster_summary",
    "partition_agreement",
    "k_distance_curves",
    "sweep_dbscan",
    "detect_percolation_onset",
    "benchmark_algorithms",
    "run_error_stability",
    "run_subsample_stability",
    "run_quality_cut_sensitivity",
    "FittedGMMNull",
    "fit_gmm_null",
    "sample_gaussian_null",
    "sample_gmm_null",
    "sample_shuffled_null",
    "run_null_benchmark",
    "EmpiricalMSRidge",
    "fit_empirical_ms_ridge",
    "evaluate_cmd_residuals",
]
