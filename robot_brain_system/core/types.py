"""
Core types and enums for the robot brain system.
"""

from enum import Enum
import os
import sys
from typing import Any, Dict, Optional, List, Union, Callable
from dataclasses import dataclass, field
import numpy as np
import torch
from PIL import Image

from robot_brain_system.utils.config_utils import load_config
from robot_brain_system.ui.console import global_console

_CACHED_LOG_DIR: str | None = None


class SkillInitError(Exception):
    """Custom exception for skill initialization errors."""

    pass


class SystemStatus(Enum):
    """System status enumeration."""

    IDLE = "idle"
    THINKING = "thinking"
    EXECUTING = "executing"
    MONITORING = "monitoring"
    ERROR = "error"
    SHUTDOWN = "shutdown"


class SkillStatus(Enum):
    """Skill execution status."""

    NOT_STARTED = "not_started"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    IDLE = "idle"  # Skill is not currently executing
    TIMEOUT = "timeout"
    PENDING = "pending"  # Skill is waiting to be executed


class BaseSkill:
    """Base class for all skills."""

    def __init__(self):
        # Use absolute path relative to this file's location
        from pathlib import Path

        config_path = Path(__file__).parent.parent / "conf" / "config.yaml"
        full_cfg = load_config(config_path=str(config_path), return_dict=True)
        global _CACHED_LOG_DIR
        if _CACHED_LOG_DIR is None:
            _CACHED_LOG_DIR = os.environ.get(
                "ROBOT_BRAIN_LOG_DIR",
                full_cfg.get("monitoring", {}).get("log_dir", "./logs"),
            )
        self.full_cfg = full_cfg
        self.log_dir = _CACHED_LOG_DIR
        self.cfg = full_cfg.get("skills", {}).get(self.__class__.__name__.lower(), {})

    def initialize(self, env):
        """
        Initialize the skill by setting up the environment and zero action.
        This method is called before the skill starts executing.
        """
        self.env = env
        return None

    def cleanup(self):
        """Cleanup resources used by the skill."""
        pass

    # NOTE: Unified interface: skills must implement `select_action(obs_dict)`
    # and return an `Action` object. Removed compute_action/get_status shims
    # to enforce a single canonical API.


@dataclass
class SkillStep:
    """Represents a single step in the skill plan."""

    name: str
    params: Dict[str, Any]
    status: SkillStatus = SkillStatus.PENDING

    def __str__(self):
        return f"[{self.status.name.upper()}] {self.name}({self.params})"


class SkillPlan:
    """
    An intelligent, mutable plan for task execution that supports
    operations like inserting, deleting, and modifying skills.
    """

    def __init__(
        self,
        task_id: str,
        skill_list: List[Dict[str, Any]],
        skill_monitoring_interval: float = 1.0,
    ):
        self.task_id = task_id
        self.skill_monitoring_interval = skill_monitoring_interval
        self.steps: List[SkillStep] = self._create_steps(skill_list)

    def _create_steps(self, skill_list: List[Dict[str, Any]]) -> List[SkillStep]:
        """Initializes SkillStep objects from the LLM's initial plan output."""
        # The initial plan is sorted by a 'step' key from the LLM
        sorted_list = sorted(skill_list, key=lambda item: item.get("step", sys.maxsize))
        return [
            SkillStep(name=item["method"], params=item.get("params", {}))
            for item in sorted_list
        ]

    def get_skill(self, index: int) -> Optional[SkillStep]:
        """Retrieves a skill step by its index."""
        if 0 <= index < len(self.steps):
            return self.steps[index]
        return None

    def set_skill(self, index: int, skill: SkillStep):
        """Sets a skill step at a specific index."""
        if not (0 <= index < len(self.steps)):
            raise IndexError("Index is out of bounds.")

        global_console.log(
            "info",
            f"[SkillPlan] Setting skill at index {index}: {skill.name}, {skill.params}, {skill.status.name}",
        )
        self.steps[index] = skill

    def insert_skill(self, index: int, name: str, params: Dict[str, Any]):
        """Inserts a new skill at a specific index."""
        if not (0 <= index <= len(self.steps)):
            raise IndexError("Insertion index is out of bounds.")

        new_step = SkillStep(name=name, params=params)
        self.steps.insert(index + 1, new_step)
        global_console.log(
            "info", f"[SkillPlan] Inserted after index {index}: {new_step.name}"
        )

    def delete_skill(self, index: int):
        """Deletes a skill at a specific index."""
        if not (0 <= index < len(self.steps)):
            raise IndexError("Deletion index is out of bounds.")

        removed_step = self.steps.pop(index)
        global_console.log(
            "info", f"[SkillPlan] Deleted skill at index {index}: {removed_step.name}"
        )

    def modify_skill(
        self,
        index: int,
        new_name: Optional[str] = None,
        new_params: Optional[Dict[str, Any]] = None,
    ):
        """Modifies the name and/or parameters of an existing skill."""
        skill = self.get_skill(index)
        if not skill:
            raise IndexError("Modification index is out of bounds.")

        if new_name:
            global_console.log(
                "info",
                f"[SkillPlan] Modified skill {index}: name changed from '{skill.name}' to '{new_name}'",
            )
            skill.name = new_name
        if new_params is not None:  # Allow empty dict to be set
            global_console.log(
                "info",
                f"[SkillPlan] Modified skill {index}: params changed from '{skill.params}' to '{new_params}'",
            )
            skill.params = new_params
        skill.status = SkillStatus.PENDING  # Reset status after modification
        self.set_skill(index, skill)

    def mark_status(self, index: int, status: SkillStatus):
        """Marks a skill as completed, failed, etc."""
        skill = self.get_skill(index)
        if skill:
            global_console.log(
                "info",
                f"[SkillPlan] Set status for skill {index} ({skill.name}) to {status.name}",
            )
            skill.status = status
            self.set_skill(index, skill)

    def get_next_pending_skill_with_index(self) -> Optional[tuple[int, SkillStep]]:
        """Finds the next skill that is not yet completed."""
        for i, step in enumerate(self.steps):
            if step.status == SkillStatus.PENDING or step.status == SkillStatus.FAILED:
                # 找到第一个PENDING技能后，确保后续步骤也是PENDING状态
                for j in range(i + 1, len(self.steps)):
                    if self.steps[j].status != SkillStatus.PENDING:
                        self.mark_status(j, SkillStatus.PENDING)

                # global_console.log("info",f"[SkillPlan] Next pending skill found: step {i}: {step.name}")
                return (i, step)

        global_console.log("info", "[SkillPlan] No pending skills found.")
        return None

    def is_complete(self) -> bool:
        """Checks if all steps in the plan are completed."""
        return all(step.status == SkillStatus.COMPLETED for step in self.steps)

    def pretty_print(self) -> str:
        """Returns a nicely formatted string representation of the plan."""
        header = "--- Skill Plan for Current Task ---\n"
        plan_str = "\n".join(f"  Step {i}: {step}" for i, step in enumerate(self.steps))
        plan_str += "\n-------Skill Plan End-------"
        return header + plan_str


@dataclass
class Action:
    """Action representation for the environment."""

    data: torch.tensor
    metadata: Dict[str, Any] = field(default_factory=lambda: {})

    def to_numpy(self) -> np.ndarray:
        """Convert action to numpy array format."""
        if isinstance(self.data, np.ndarray):
            return self.data
        elif isinstance(self.data, dict):
            # Flatten dict to array based on some convention
            return np.concatenate([np.array(v).flatten() for v in self.data.values()])
        else:
            return np.array(self.data)


@dataclass
class Observation:
    """Observation representation from the environment."""

    data: Union[np.ndarray, Dict[str, Any]]
    metadata: Optional[Dict[str, Any]] = None
    timestamp: Optional[float] = None

    def get(self, key: str, default: Any = None) -> Any:
        """Get observation data by key."""
        if isinstance(self.data, dict):
            return self.data.get(key, default)
        return default


@dataclass
class Task:
    """Task representation for the brain to process."""

    id: str
    description: str
    image: Optional[Image.Image] = None  # base64 encoded image
    priority: int = 1
    timeout: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


class SkillType(Enum):
    """Types of skills."""

    FUNCTION = "function"  # Simple Python function (fixed logic)
    POLICY = "policy"  # Trained RL policy
    OBSERVATION = "observation"


class ExecutionMode(Enum):
    """Execution modes for skills."""

    DIRECT = "direct"  # Execute immediately without yielding
    STEPACTION = "stepaction"
    PREACTION = "preaction"


# Type aliases for better readability
PolicyFunction = object  # TODO
DirectFunction = Callable[[Dict[str, Any]], bool]


@dataclass
class SkillDefinition:
    """Definition of a skill."""

    name: str
    skill_type: SkillType
    execution_mode: ExecutionMode
    function: Callable  # TODO
    description: str = ""
    timeout: Optional[float] = None
    requires_env: bool = False
    criterion: Dict[str, str] | None = None  # 新增字段，用于描述技能状态判定条件
    enable_monitoring: bool = True  # 是否启用监控

    def __post_init__(self):
        if self.criterion is None:
            self.criterion = {
                "successed": "Skill completed successfully",
                "failed": "Skill failed to complete",
            }


@dataclass
class SystemState:
    """Current state of the entire system."""

    status: SystemStatus = SystemStatus.IDLE
    is_running: bool = False

    # NOTE: current_task, current_plan, current_skill_index 由 Brain 统一管理
    # 通过 brain.get_current_task(), brain.get_current_plan() 等 API 访问

    last_observation: Optional[Observation] = None
    error_message: Optional[str] = None
    # New state for tracking skill execution in subprocess
    sub_skill_status: Dict[str, Any] = field(default_factory=dict)
    # DEPRECATED: obs_history now managed by EnvProxy buffer (use env_proxy.get_and_clear_observation_buffer())
    obs_history: list[Observation] = field(default_factory=list)
    plan_history: list[SkillPlan] = field(default_factory=list)
    skill_history: list[dict] = field(default_factory=list)
