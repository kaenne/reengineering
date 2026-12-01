"""Pydantic v2 API contracts preserving 100% backward compatibility with SleepAI clients."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SleepDataInput(BaseModel):
    sleepDuration: float = Field(..., ge=0, le=16)
    stressLevel: float = Field(..., ge=1, le=10)
    heartRate: float = Field(..., ge=20, le=250)
    physicalActivity: Optional[float] = Field(default=30.0, ge=0, le=1440)
    caffeineIntake: Optional[float] = Field(default=0.0, ge=0, le=2000)
    alcoholIntake: Optional[float] = Field(default=0.0, ge=0, le=50)
    exerciseFrequency: Optional[float] = Field(default=3.0, ge=0, le=7)
    age: Optional[float] = Field(default=None, ge=10, le=120)
    gender: Optional[float] = Field(default=None, ge=0, le=1)
    bmiCategory: Optional[float] = Field(default=None, ge=0, le=2)
    bedtimeHour: Optional[float] = Field(default=23.0, ge=0, le=23)
    language: Optional[str] = Field(default="ru", pattern=r"^(ru|en|kz)$")


class SleepFactor(BaseModel):
    feature: str
    impact: float


class SleepPredictionOutput(BaseModel):
    predictedQuality: float
    remPercentage: float
    deepSleepPercentage: float
    awakeningsCategory: int
    awakeningsLabel: str
    topFactors: List[Dict[str, Any]]
    message: str
    modelVersion: str


class SleepPredictionLegacy(BaseModel):
    predictedQuality: float
    message: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    user_context: str = Field(default="", max_length=500)
    history: List[Dict[str, Any]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
