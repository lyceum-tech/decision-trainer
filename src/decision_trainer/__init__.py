"""decision-trainer: text-level training for System One decision models."""

from .schema import (
    DatasetExample,
    DecisionProgram,
    LinearHead,
    QuestionSpec,
    load_dataset,
    save_dataset,
)
from .fit import evaluate_predictions, fit_head, predict_with_head
from .systemone import SystemOneClient

__version__ = "0.1.0"
__all__ = [
    "DatasetExample",
    "DecisionProgram",
    "LinearHead",
    "QuestionSpec",
    "SystemOneClient",
    "evaluate_predictions",
    "fit_head",
    "load_dataset",
    "predict_with_head",
    "save_dataset",
]
