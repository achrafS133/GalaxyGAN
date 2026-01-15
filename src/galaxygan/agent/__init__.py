"""Agentic workflow tools for GalaxyGAN automation.

Provides Python functions that can be used as "tools" by an AI agent
to manage the complete ML pipeline: data, training, evaluation, deployment.
"""

from galaxygan.agent.tools import (
    # Data tools
    query_galaxy_dataset,
    validate_dataset,
    trigger_data_pipeline,
    
    # Training tools
    launch_training_job,
    get_training_metrics,
    adjust_hyperparameters,
    checkpoint_model,
    
    # Evaluation tools
    compute_fid_score,
    generate_samples,
    compare_models,
    
    # Deployment tools
    register_model,
    deploy_to_staging,
    promote_to_production,
    scale_inference,
    
    # Monitoring tools
    get_system_health,
    analyze_drift,
    create_alert,
)

__all__ = [
    "query_galaxy_dataset",
    "validate_dataset",
    "trigger_data_pipeline",
    "launch_training_job",
    "get_training_metrics",
    "adjust_hyperparameters",
    "checkpoint_model",
    "compute_fid_score",
    "generate_samples",
    "compare_models",
    "register_model",
    "deploy_to_staging",
    "promote_to_production",
    "scale_inference",
    "get_system_health",
    "analyze_drift",
    "create_alert",
]
