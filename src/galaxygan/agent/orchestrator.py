"""Agent orchestrator for autonomous pipeline management.

Implements the orchestrator-workers pattern for managing
the GalaxyGAN ML pipeline through an AI agent.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from galaxygan.agent.tools import (
    query_galaxy_dataset,
    validate_dataset,
    trigger_data_pipeline,
    launch_training_job,
    get_training_metrics,
    compute_fid_score,
    generate_samples,
    register_model,
    deploy_to_staging,
    promote_to_production,
    get_system_health,
)


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_APPROVAL = "waiting_approval"


@dataclass
class Task:
    """Represents a task in the pipeline."""
    name: str
    description: str
    tool: Callable
    args: Dict[str, Any]
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    requires_approval: bool = False


class GalaxyGANOrchestrator:
    """Orchestrator for managing GalaxyGAN pipeline.
    
    Coordinates multi-step workflows like:
    - End-to-end training pipeline
    - Model evaluation and comparison
    - Staged deployment with approval gates
    
    Example:
        orchestrator = GalaxyGANOrchestrator()
        
        # Run full training pipeline
        result = orchestrator.run_training_pipeline(
            config="configs/stylegan3_256.yaml"
        )
        
        # Deploy best model
        orchestrator.run_deployment_pipeline(
            model_path="outputs/best.pt"
        )
    """
    
    # Tool registry for agent access
    TOOLS = {
        "query_galaxy_dataset": query_galaxy_dataset,
        "validate_dataset": validate_dataset,
        "trigger_data_pipeline": trigger_data_pipeline,
        "launch_training_job": launch_training_job,
        "get_training_metrics": get_training_metrics,
        "compute_fid_score": compute_fid_score,
        "generate_samples": generate_samples,
        "register_model": register_model,
        "deploy_to_staging": deploy_to_staging,
        "promote_to_production": promote_to_production,
        "get_system_health": get_system_health,
    }
    
    def __init__(self, require_human_approval: bool = True) -> None:
        """Initialize orchestrator.
        
        Args:
            require_human_approval: Whether to pause for approval at critical steps
        """
        self.require_human_approval = require_human_approval
        self.task_history: List[Task] = []
    
    def execute_tool(self, tool_name: str, **kwargs) -> Dict[str, Any]:
        """Execute a tool by name.
        
        Args:
            tool_name: Name of the tool to execute
            **kwargs: Tool arguments
            
        Returns:
            Tool execution result
        """
        if tool_name not in self.TOOLS:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        tool = self.TOOLS[tool_name]
        result = tool(**kwargs)
        
        # Log execution
        self.task_history.append(Task(
            name=tool_name,
            description=f"Executed {tool_name}",
            tool=tool,
            args=kwargs,
            status=TaskStatus.COMPLETED,
            result=result,
        ))
        
        return result
    
    def run_training_pipeline(
        self,
        config: str = "configs/stylegan3_256.yaml",
        data_path: str = "data/processed/train",
        target_fid: float = 30.0,
    ) -> Dict[str, Any]:
        """Run complete training pipeline.
        
        Steps:
        1. Validate dataset
        2. Launch training
        3. Monitor metrics
        4. Evaluate final model
        5. Register if meets quality threshold
        
        Args:
            config: Training config path
            data_path: Training data path
            target_fid: FID threshold for registration
            
        Returns:
            Pipeline execution summary
        """
        results = {"steps": [], "status": "running"}
        
        # Step 1: Validate dataset
        validation = self.execute_tool("validate_dataset", dataset_path=data_path)
        results["steps"].append({"name": "validate_dataset", "result": validation})
        
        if validation["status"] != "success":
            results["status"] = "failed"
            results["error"] = "Dataset validation failed"
            return results
        
        # Step 2: Launch training
        training = self.execute_tool("launch_training_job", config_path=config)
        results["steps"].append({"name": "launch_training", "result": training})
        
        # Step 3: Monitor (in real system, this would poll metrics)
        metrics = self.execute_tool("get_training_metrics", run_id=training["run_id"])
        results["steps"].append({"name": "get_metrics", "result": metrics})
        
        # Step 4: Evaluate
        model_path = f"{training['output_dir']}/checkpoints/final.pt"
        evaluation = self.execute_tool(
            "compute_fid_score",
            model_path=model_path,
            real_data_path=data_path,
        )
        results["steps"].append({"name": "evaluate", "result": evaluation})
        
        # Step 5: Register if quality threshold met
        fid = evaluation["metrics"]["fid"]
        if fid <= target_fid:
            registration = self.execute_tool(
                "register_model",
                model_path=model_path,
                model_name="galaxygan-generator",
                tags={"fid": str(fid), "config": config},
            )
            results["steps"].append({"name": "register_model", "result": registration})
            results["status"] = "completed"
            results["model_registered"] = True
        else:
            results["status"] = "completed"
            results["model_registered"] = False
            results["message"] = f"FID {fid} exceeds threshold {target_fid}"
        
        return results
    
    def run_deployment_pipeline(
        self,
        model_name: str = "galaxygan-generator",
        version: str = "latest",
        auto_promote: bool = False,
    ) -> Dict[str, Any]:
        """Run staged deployment pipeline.
        
        Steps:
        1. Check system health
        2. Deploy to staging
        3. Run staging tests
        4. (Wait for approval if required)
        5. Promote to production with canary
        
        Args:
            model_name: Registered model name
            version: Version to deploy
            auto_promote: Skip approval for production
            
        Returns:
            Deployment summary
        """
        results = {"steps": [], "status": "running"}
        
        # Step 1: Health check
        health = self.execute_tool("get_system_health")
        results["steps"].append({"name": "health_check", "result": health})
        
        if health["status"] != "healthy":
            results["status"] = "failed"
            results["error"] = "System unhealthy"
            return results
        
        # Step 2: Deploy to staging
        staging = self.execute_tool(
            "deploy_to_staging",
            model_name=model_name,
            version=version,
        )
        results["steps"].append({"name": "deploy_staging", "result": staging})
        
        # Step 3: Generate test samples
        samples = self.execute_tool(
            "generate_samples",
            model_path=f"mlflow://{model_name}/{version}",
            num_images=8,
        )
        results["steps"].append({"name": "staging_test", "result": samples})
        
        # Step 4: Approval gate
        if self.require_human_approval and not auto_promote:
            results["status"] = "waiting_approval"
            results["message"] = "Staging deployment complete. Awaiting approval for production."
            results["approval_required"] = True
            return results
        
        # Step 5: Promote to production
        production = self.execute_tool(
            "promote_to_production",
            model_name=model_name,
            version=version,
            rollout_percentage=10,  # Start with 10% canary
        )
        results["steps"].append({"name": "promote_production", "result": production})
        
        results["status"] = "completed"
        return results
    
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Get tool schemas for AI agent integration.
        
        Returns:
            List of tool definitions in OpenAI function calling format
        """
        schemas = [
            {
                "name": "query_galaxy_dataset",
                "description": "Search Galaxy Zoo or SDSS for images matching criteria",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "morphology_type": {
                            "type": "string",
                            "enum": ["spiral", "elliptical", "irregular"],
                            "description": "Galaxy morphology type",
                        },
                        "min_quality": {
                            "type": "number",
                            "description": "Minimum quality score (0-1)",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results",
                        },
                    },
                },
            },
            {
                "name": "launch_training_job",
                "description": "Start GAN training with specified configuration",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "config_path": {
                            "type": "string",
                            "description": "Path to training config YAML",
                        },
                        "gpu_count": {
                            "type": "integer",
                            "description": "Number of GPUs",
                        },
                    },
                    "required": ["config_path"],
                },
            },
            {
                "name": "compute_fid_score",
                "description": "Calculate FID score for model quality",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_path": {
                            "type": "string",
                            "description": "Path to model checkpoint",
                        },
                        "num_samples": {
                            "type": "integer",
                            "description": "Number of samples for evaluation",
                        },
                    },
                    "required": ["model_path"],
                },
            },
            {
                "name": "deploy_to_staging",
                "description": "Deploy model to staging environment",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_name": {
                            "type": "string",
                            "description": "Registered model name",
                        },
                        "version": {
                            "type": "string",
                            "description": "Model version",
                        },
                    },
                    "required": ["model_name", "version"],
                },
            },
            {
                "name": "promote_to_production",
                "description": "Promote staging model to production with canary",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_name": {
                            "type": "string",
                            "description": "Registered model name",
                        },
                        "version": {
                            "type": "string",
                            "description": "Model version",
                        },
                        "rollout_percentage": {
                            "type": "integer",
                            "description": "Initial traffic percentage (1-100)",
                        },
                    },
                    "required": ["model_name", "version"],
                },
            },
        ]
        
        return schemas
