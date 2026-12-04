"""
app/api/routers/experiment_router.py

Endpoints serving cached Evaluation, Ablation, Training, Hyperparameter Tuning
reports and static PNG figures from `results/`.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.api.deps import get_experiment_service
from app.services.experiment_service import ExperimentService

router = APIRouter(prefix="/api/experiments", tags=["Experiments"])


@router.get("/evaluation")
def get_evaluation(
    exp_service: ExperimentService = Depends(get_experiment_service),
) -> Dict[str, Any]:
    return exp_service.load_evaluation_bundle()


@router.get("/training")
def get_training(
    exp_service: ExperimentService = Depends(get_experiment_service),
) -> Dict[str, Any]:
    return exp_service.load_training_bundle()


@router.get("/tuning")
def get_tuning(
    exp_service: ExperimentService = Depends(get_experiment_service),
) -> Dict[str, Any]:
    return exp_service.load_tuning_bundle()


@router.get("/figures/{figure_name}")
def get_experiment_figure(
    figure_name: str,
    exp_service: ExperimentService = Depends(get_experiment_service),
) -> FileResponse:
    fig_path = exp_service.resolve_figure(figure_name)
    if fig_path is None:
        raise HTTPException(status_code=404, detail=f"Figure not found: {figure_name}")
    return FileResponse(fig_path, media_type="image/png")
