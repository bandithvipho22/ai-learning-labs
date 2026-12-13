"""Planning tools for the deep learning workflow (handbook Module 3).

The package turns the handbook's paperwork into checked artefacts:

* :mod:`blueprint.canvas` validates and renders the five-box problem canvas.
* :mod:`blueprint.agreement` measures how often two annotators agree.
* :mod:`blueprint.splits` plans train/validation/test splits and finds leakage.
* :mod:`blueprint.pipeline` runs the seven lifecycle stages on a tiny task.
* :mod:`blueprint.manifest` hashes every artefact so a run can be reproduced.
"""

from blueprint.agreement import (
    AgreementResult,
    cohen_kappa,
    compare_annotators,
    interpret_kappa,
    percent_agreement,
)
from blueprint.canvas import CanvasValidation, load_canvas, smart_checklist, validate_canvas
from blueprint.manifest import build_manifest, verify_manifest, write_manifest
from blueprint.pipeline import (
    STAGE_NAMES,
    Pipeline,
    PipelineResult,
    recommend_next_step,
    run_pipeline,
)
from blueprint.splits import (
    LeakageError,
    apply_split,
    check_leakage,
    load_metadata,
    plan_split,
    validate_checklist,
    write_split_csvs,
)

__all__ = [
    "STAGE_NAMES",
    "AgreementResult",
    "CanvasValidation",
    "LeakageError",
    "Pipeline",
    "PipelineResult",
    "apply_split",
    "build_manifest",
    "check_leakage",
    "cohen_kappa",
    "compare_annotators",
    "interpret_kappa",
    "load_canvas",
    "load_metadata",
    "percent_agreement",
    "plan_split",
    "recommend_next_step",
    "run_pipeline",
    "smart_checklist",
    "validate_canvas",
    "validate_checklist",
    "verify_manifest",
    "write_manifest",
    "write_split_csvs",
]

__version__ = "1.0.0"
