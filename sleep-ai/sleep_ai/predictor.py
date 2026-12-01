"""ML inference, feature engineering, and SHAP explainability for SleepAI."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sleep_ai.advice import generate_message, get_awakenings_label
from sleep_ai.schemas import SleepDataInput

logger = logging.getLogger(__name__)

FEATURE_NAMES_RU: Dict[str, str] = {
    "sleep_duration": "Продолжительность сна",
    "stress_level": "Уровень стресса",
    "heart_rate": "Пульс",
    "physical_activity": "Физ. активность",
    "caffeine": "Кофеин",
    "alcohol": "Алкоголь",
    "exercise_freq": "Тренировки",
    "age": "Возраст",
    "gender": "Пол",
    "bmi": "ИМТ",
    "daily_steps": "Шаги в день",
    "sleep_disorder": "Расстройство сна",
    "bedtime_hour": "Время отхода ко сну",
}

FEATURES_Q: List[str] = [
    "sleep_duration",
    "stress_level",
    "heart_rate",
    "physical_activity",
    "caffeine",
    "alcohol",
    "exercise_freq",
    "age",
    "gender",
    "bmi",
    "daily_steps",
    "sleep_disorder",
    "bedtime_hour",
]

FEATURES_P: List[str] = [
    "sleep_duration",
    "stress_level",
    "heart_rate",
    "physical_activity",
    "caffeine",
    "alcohol",
    "exercise_freq",
    "age",
    "gender",
    "bedtime_sin",
    "bedtime_cos",
    "sleep_sq",
    "age_sq",
]


def _load_artifact(path: Path, label: str) -> Any:
    try:
        artifact = joblib.load(path)
        logger.info("%s loaded from %s", label, path.name)
        return artifact
    except Exception as exc:
        logger.warning("Failed to load %s: %s", label, exc)
        return None


def _init_shap_explainer(model_q: Any, bg_path: Path) -> Any:
    if model_q is None:
        return None
    try:
        import shap

        background = joblib.load(bg_path)
        explainer = shap.TreeExplainer(model_q, background)
        logger.info("SHAP explainer initialized (%d samples)", len(background))
        return explainer
    except Exception as exc:
        logger.warning("SHAP not available: %s", exc)
        return None


def build_quality_frame(data: SleepDataInput) -> pd.DataFrame:
    """Build single-row DataFrame preserving NaN for omitted profile attributes."""
    age = float(data.age) if data.age is not None else np.nan
    gender = float(data.gender) if data.gender is not None else np.nan
    bmi = float(data.bmiCategory) if data.bmiCategory is not None else np.nan
    bedtime = float(data.bedtimeHour)
    row = [
        data.sleepDuration,
        data.stressLevel,
        data.heartRate,
        data.physicalActivity,
        data.caffeineIntake,
        data.alcoholIntake,
        data.exerciseFrequency,
        age,
        gender,
        bmi,
        np.nan,
        np.nan,
        bedtime,
    ]
    return pd.DataFrame([row], columns=FEATURES_Q)


def build_phases_frame(data: SleepDataInput) -> pd.DataFrame:
    """Build engineered cyclical and quadratic feature vector for sleep phases model."""
    age = float(data.age) if data.age is not None else np.nan
    gender = float(data.gender) if data.gender is not None else np.nan
    bedtime = float(data.bedtimeHour)
    bedtime_sin = np.sin(2 * np.pi * bedtime / 24)
    bedtime_cos = np.cos(2 * np.pi * bedtime / 24)
    sleep_sq = data.sleepDuration ** 2
    age_sq = (age ** 2) if not np.isnan(age) else np.nan
    row = [
        data.sleepDuration,
        data.stressLevel,
        data.heartRate,
        data.physicalActivity,
        data.caffeineIntake,
        data.alcoholIntake,
        data.exerciseFrequency,
        age,
        gender,
        bedtime_sin,
        bedtime_cos,
        sleep_sq,
        age_sq,
    ]
    return pd.DataFrame([row], columns=FEATURES_P)


def heuristic_quality_score(data: SleepDataInput) -> float:
    """Deterministic fallback quality estimate when model artifact is unavailable."""
    raw = 100.0 - (data.stressLevel * 4.0) - abs(data.sleepDuration - 8.0) * 5.0
    return round(max(0.0, min(100.0, float(raw))), 1)


class SleepPredictor:
    """Encapsulates ML artifacts with dependency injection for deterministic testing."""

    def __init__(
        self,
        model_q: Any = None,
        model_p: Any = None,
        shap_explainer: Any = None,
    ) -> None:
        self.model_q = model_q
        self.model_p = model_p
        self.shap_explainer = shap_explainer

    @classmethod
    def from_directory(cls, base_dir: Path) -> "SleepPredictor":
        model_q = _load_artifact(base_dir / "model_quality.pkl", "Quality model")
        model_p = _load_artifact(base_dir / "model_phases.pkl", "Phases model")
        explainer = _init_shap_explainer(model_q, base_dir / "shap_background.pkl")
        return cls(model_q=model_q, model_p=model_p, shap_explainer=explainer)

    @property
    def is_loaded(self) -> bool:
        return self.model_q is not None

    def _predict_quality(self, raw_q: pd.DataFrame, data: SleepDataInput) -> float:
        if self.model_q is None:
            return heuristic_quality_score(data)
        pred = float(np.clip(self.model_q.predict(raw_q)[0], 0, 1)) * 100.0
        return round(pred, 1)

    def _predict_phases(self, raw_p: pd.DataFrame) -> Tuple[float, float, int]:
        if not isinstance(self.model_p, dict) or "rem_pct" not in self.model_p:
            return 20.0, 20.0, 0
        rem = round(float(np.clip(self.model_p["rem_pct"].predict(raw_p)[0], 0, 1)) * 100, 1)
        deep = round(float(np.clip(self.model_p["deep_pct"].predict(raw_p)[0], 0, 1)) * 100, 1)
        awk = int(self.model_p["awakenings_clf"].predict(raw_p)[0])
        return rem, deep, awk

    def shap_top_factors(self, raw_q: pd.DataFrame, limit: int = 3) -> List[Dict[str, Any]]:
        """Return top-N non-NaN SHAP feature contributions sorted by absolute impact."""
        if self.shap_explainer is None:
            return []
        try:
            values = self.shap_explainer(raw_q).values[0]
            factors = [
                {
                    "feature": FEATURE_NAMES_RU.get(col, col),
                    "impact": round(float(values[idx]) * 100, 1),
                }
                for idx, col in enumerate(raw_q.columns.tolist())
                if not np.isnan(raw_q.iloc[0][col])
            ]
            factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
            return factors[:limit]
        except Exception as exc:
            logger.warning("SHAP computation failed: %s", exc)
            return []

    def predict(self, data: SleepDataInput) -> Dict[str, Any]:
        """Run full sleep quality, phase distribution, SHAP, and advice pipeline."""
        raw_q = build_quality_frame(data)
        raw_p = build_phases_frame(data)
        quality = self._predict_quality(raw_q, data)
        rem_pct, deep_pct, awk_cat = self._predict_phases(raw_p)
        lang = (data.language or "ru").lower()
        top_factors = self.shap_top_factors(raw_q) if self.model_q is not None else []
        return {
            "predictedQuality": quality,
            "remPercentage": rem_pct,
            "deepSleepPercentage": deep_pct,
            "awakeningsCategory": awk_cat,
            "awakeningsLabel": get_awakenings_label(lang, awk_cat),
            "topFactors": top_factors,
            "message": generate_message(quality, data),
            "modelVersion": "2.2.0",
        }
