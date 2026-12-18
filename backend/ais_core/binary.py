"""Model 3: Direct Binary Balanced Logistic Regression (CPU only).

Uses the original pickled pipeline ({'classifier': BinaryClassifier, 'features': Features})
and the original answer_features module (regenerated verbatim from the notebook by
scripts/extract_answer_features.py). Nothing is re-fit or approximated.

Inference mirrors evaluate_answer() from the binary notebook (cell 42):
  * empty answer -> 'irrelevant' / not fully correct, without running the classifier
  * otherwise    -> BinaryClassifier.predict on Features.transform
  * the probability is uncalibrated: it is returned for diagnostics only, and every
    prediction carries needs_review=True, as in the notebook.
"""
from __future__ import annotations

import importlib
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CONFIG

log = logging.getLogger(__name__)

BINARY_LABELS = {"correct": "Correct", "not_fully_correct": "Not Fully Correct"}


@dataclass
class BinaryResult:
    label: str               # 'correct' | 'not_fully_correct'  (original model labels)
    display_label: str       # 'Correct' | 'Not Fully Correct'
    is_fully_correct: bool
    prob_correct_uncalibrated: float | None
    rule: str | None         # set when a notebook rule decided instead of the model
    needs_review: bool
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class BinaryClassifierService:
    def __init__(self, model_dir: Path | None = None, model_file: str | None = None):
        self.model_dir = Path(model_dir or CONFIG.binary_classifier_dir)
        self.model_file = model_file or CONFIG.binary_model_file
        self._clf = None
        self._features = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self._clf is not None:
            return
        module_path = self.model_dir / "answer_features.py"
        if not module_path.exists():
            raise FileNotFoundError(
                f"{module_path} is missing. Run: python scripts/extract_answer_features.py")
        if str(self.model_dir) not in sys.path:
            sys.path.insert(0, str(self.model_dir))
        importlib.import_module("answer_features")

        import joblib
        obj = joblib.load(self.model_dir / self.model_file)
        clf, feats = obj["classifier"], obj["features"]
        n_expected = clf.estimator.n_features_in_
        import pandas as pd
        probe = pd.DataFrame([dict(question="q", reference_answer="r", evaluation_criteria=["c"],
                                   candidate_answer="a", conversation_history=[])])
        n_actual = feats.transform(probe).shape[1]
        if n_actual != n_expected:
            raise RuntimeError(f"Feature pipeline mismatch: {n_actual} != {n_expected}")
        self._clf, self._features = clf, feats
        log.info("Binary classifier loaded (%d features, CPU)", n_expected)

    def predict(self, *, question: str, candidate_answer: str, reference_answer: str,
                evaluation_criteria: list[str], conversation_history: list[dict[str, str]] | None) -> BinaryResult:
        self.load()
        start = time.perf_counter()
        from answer_features import txt  # original helper
        if not txt(candidate_answer).strip():
            return BinaryResult("not_fully_correct", BINARY_LABELS["not_fully_correct"], False,
                                None, "empty_answer_irrelevant", False, time.perf_counter() - start)
        import pandas as pd
        d = pd.DataFrame([dict(question=question, reference_answer=reference_answer,
                               evaluation_criteria=evaluation_criteria, candidate_answer=candidate_answer,
                               conversation_history=conversation_history or [])])
        with self._lock:
            x = self._features.transform(d)
            label = str(self._clf.predict(x)[0])
            proba = float(self._clf.predict_proba(x)[0][1])
        return BinaryResult(label, BINARY_LABELS[label], label == "correct", proba, None, True,
                            time.perf_counter() - start)

    def similarities(self, *, question: str, candidate_answer: str, reference_answer: str,
                     evaluation_criteria: list[str], conversation_history: list[dict[str, str]] | None) -> dict[str, float]:
        """The four answer-similarity features of the ORIGINAL pipeline (answer vs question,
        reference, criteria, history), read from Features.transform without changing it.
        Used only to decide whether to run the structured evaluator before the next turn."""
        self.load()
        import pandas as pd
        d = pd.DataFrame([dict(question=question, reference_answer=reference_answer,
                               evaluation_criteria=evaluation_criteria, candidate_answer=candidate_answer,
                               conversation_history=conversation_history or [])])
        with self._lock:
            x = self._features.transform(d).tocsr()
        start = 5 * len(self._features.w.vocabulary_)
        vals = x[0, start:start + 4].toarray().ravel()
        return dict(zip(("question", "reference", "criteria", "history"), (round(float(v), 4) for v in vals)))
