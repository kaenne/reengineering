"""Unit tests for SleepAI advice rules, feature engineering, ML inference, and SHAP."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sleep_ai.advice import generate_message, get_awakenings_label
from sleep_ai.predictor import (
    SleepPredictor,
    build_phases_frame,
    build_quality_frame,
    heuristic_quality_score,
)
from sleep_ai.schemas import SleepDataInput


def test_generate_message_localized_and_zero_exercise_bugfix() -> None:
    # Regression test: exerciseFrequency=0.0 previously evaluated falsy and skipped tip!
    sedentary = SleepDataInput(
        sleepDuration=5.5,
        stressLevel=8,
        heartRate=88,
        caffeineIntake=300,
        alcoholIntake=2,
        exerciseFrequency=0.0,
        language="en",
    )
    msg_en = generate_message(52.0, sedentary)
    assert "below normal" in msg_en
    assert "aim for 7-8h" in msg_en
    assert "4-7-8" in msg_en
    assert "Regular workouts" in msg_en

    long_sleep_kz = SleepDataInput(
        sleepDuration=10.5, stressLevel=2, heartRate=60, exerciseFrequency=4, language="kz"
    )
    msg_kz = generate_message(88.0, long_sleep_kz)
    assert "тамаша" in msg_kz
    assert "10.5" in msg_kz

    good_ru = SleepDataInput(sleepDuration=7.5, stressLevel=4, heartRate=65, language="ru")
    assert "Хорошее качество сна" in generate_message(72.0, good_ru)


def test_awakenings_labels_all_languages() -> None:
    assert get_awakenings_label("ru", 0) == "норма (0–2)"
    assert get_awakenings_label("en", 1) == "disturbed (3+)"
    assert get_awakenings_label("kz", 0) == "қалыпты (0–2)"
    assert get_awakenings_label("en", 99) == "неизвестно"


def test_feature_frames_preserve_nan_and_cyclical_bedtime() -> None:
    payload = SleepDataInput(sleepDuration=7.0, stressLevel=5, heartRate=70, bedtimeHour=0.0)
    df_q = build_quality_frame(payload)
    df_p = build_phases_frame(payload)
    assert np.isnan(df_q.loc[0, "age"])
    assert np.isnan(df_p.loc[0, "age_sq"])
    assert df_p.loc[0, "bedtime_sin"] == pytest.approx(0.0, abs=1e-6)
    assert df_p.loc[0, "bedtime_cos"] == pytest.approx(1.0, abs=1e-6)
    assert df_p.loc[0, "sleep_sq"] == pytest.approx(49.0)


def test_predictor_heuristic_fallback_when_models_missing() -> None:
    predictor = SleepPredictor(model_q=None, model_p=None, shap_explainer=None)
    assert predictor.is_loaded is False
    data = SleepDataInput(sleepDuration=7.0, stressLevel=5, heartRate=68, language="en")
    result = predictor.predict(data)
    assert result["predictedQuality"] == heuristic_quality_score(data)
    assert result["remPercentage"] == 20.0
    assert result["deepSleepPercentage"] == 20.0
    assert result["awakeningsCategory"] == 0
    assert result["topFactors"] == []


def test_predictor_with_real_trained_pkl_models() -> None:
    service_dir = Path(__file__).resolve().parent.parent
    predictor = SleepPredictor.from_directory(service_dir)
    assert predictor.is_loaded is True
    data = SleepDataInput(
        sleepDuration=7.5,
        stressLevel=4,
        heartRate=66,
        age=24,
        gender=1,
        bmiCategory=0,
        bedtimeHour=23,
        language="en",
    )
    out = predictor.predict(data)
    assert 0.0 <= out["predictedQuality"] <= 100.0
    assert 0.0 <= out["remPercentage"] <= 100.0
    assert 0.0 <= out["deepSleepPercentage"] <= 100.0
    assert out["awakeningsCategory"] in (0, 1)
    assert out["modelVersion"] == "2.2.0"


def test_shap_top_factors_and_error_resilience() -> None:
    def fake_explainer(df):
        vals = np.zeros((1, len(df.columns)))
        vals[0, 0] = 0.18  # sleep_duration
        vals[0, 1] = -0.25  # stress_level
        return SimpleNamespace(values=vals)

    predictor = SleepPredictor(model_q=None, model_p=None, shap_explainer=fake_explainer)
    df_q = build_quality_frame(SleepDataInput(sleepDuration=7.0, stressLevel=8, heartRate=70))
    factors = predictor.shap_top_factors(df_q, limit=2)
    assert len(factors) == 2
    assert factors[0]["feature"] == "Уровень стресса"
    assert factors[0]["impact"] == -25.0

    broken = SleepPredictor(shap_explainer=lambda _df: 1 / 0)
    assert broken.shap_top_factors(df_q) == []
