"""Pydantic response schemas for the Explainable Chest X-Ray FastAPI service."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    error: str | None = None


class ModelInfoResponse(BaseModel):
    arch: str
    num_classes: int
    labels: list[str]
    thresholds: dict[str, float]
    image_size: int
    device: str
    checkpoint_path: str
    dataset: str
    val_macro_auc: float | None = None
    training_config: dict[str, Any] = Field(default_factory=dict)


class ClassPrediction(BaseModel):
    disease: str
    confidence: float
    threshold: float
    predicted_positive: bool


class PositiveFinding(BaseModel):
    label: str
    probability: float
    threshold: float


class PredictResponse(BaseModel):
    predictions: list[ClassPrediction]
    probabilities: dict[str, float]
    positive_findings: list[PositiveFinding]
    predicted_labels: list[str]
    no_finding: bool
    disclaimer: str


class ExplanationItem(BaseModel):
    label: str
    probability: float
    threshold: float
    predicted_positive: bool
    heatmap_png_base64: str


class ExplainResponse(PredictResponse):
    explanations: list[ExplanationItem]
