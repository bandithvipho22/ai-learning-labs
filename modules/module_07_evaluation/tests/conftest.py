import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaltk.predictions import (  # noqa: E402
    degrade_predictions,
    make_synthetic_predictions,
    save_predictions,
)


@pytest.fixture(scope="session")
def synthetic_predictions():
    """Balanced three-class predictions with realistic probabilities."""
    return make_synthetic_predictions(n_per_class=70, classes=("cat", "dog", "bird"), seed=42)


@pytest.fixture(scope="session")
def prediction_file(tmp_path_factory: pytest.TempPathFactory, synthetic_predictions):
    """A saved prediction archive used by the report tests."""
    folder = tmp_path_factory.mktemp("predictions")
    path = folder / "predictions.npz"
    save_predictions(
        path,
        y_true=synthetic_predictions.y_true,
        y_pred=synthetic_predictions.y_pred,
        probs=synthetic_predictions.probs,
        classes=synthetic_predictions.classes,
        files=synthetic_predictions.files,
        meta=synthetic_predictions.meta,
    )
    return path


@pytest.fixture(scope="session")
def weaker_predictions(synthetic_predictions):
    """A second model, clearly weaker, for comparison tests."""
    return degrade_predictions(
        synthetic_predictions, flip_fraction=0.15, seed=3, model_name="Weaker baseline"
    )
