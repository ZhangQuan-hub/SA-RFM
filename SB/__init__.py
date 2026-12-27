"""Structure-Aware Riemannian Flow Matching (SA-RFM) package."""

from .sb import (
    ImprovedDiT,
    ResNet18FlowNet,
    RiemannianMetricComputer,
    SAFMTrainer,
    SA_SB_Trainer,
    StructureTensorComputer,
    UNetFlowNet,
    ViTFlowNet,
    approximate_metric_for_transport,
    build_safm_model,
    compute_optimal_transport_direction,
    compute_spatial_gradient,
    ode_solve,
    optimal_transport_direction_loss,
    riemannian_flow_matching_loss,
)

__all__ = [
    'ImprovedDiT',
    'UNetFlowNet',
    'ResNet18FlowNet',
    'ViTFlowNet',
    'StructureTensorComputer',
    'RiemannianMetricComputer',
    'approximate_metric_for_transport',
    'compute_spatial_gradient',
    'riemannian_flow_matching_loss',
    'compute_optimal_transport_direction',
    'optimal_transport_direction_loss',
    'SAFMTrainer',
    'SA_SB_Trainer',
    'build_safm_model',
    'ode_solve',
]
