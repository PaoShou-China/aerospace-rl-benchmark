"""Declarative single-source task and benchmark configuration registry."""
from .tasks import TASK_SPECS, TaskSpec, get_task_spec

__all__ = ["TASK_SPECS", "TaskSpec", "get_task_spec"]
