"""
Robot Brain System - A simple and efficient robot control architecture.

Core Philosophy:
- Qwen VL as the brain for task parsing and skill orchestration
- Gym-based simulator running in subprocess
- Generator-based skill execution for non-blocking operation
- Real-time monitoring and intervention capabilities
- Simple, extensible, and fast iteration-friendly design
"""

__version__ = "1.0.0"
__author__ = "Robot Brain System Team"

def __getattr__(name):
    """Keep the public API lazy so actor tools do not initialize Brain or Isaac."""
    from importlib import import_module

    modules = {
        "QwenVLBrain": ".core.brain", "IsaacSimulator": ".core.isaac_simulator",
        "SkillRegistry": ".core.skill_manager", "SkillExecutor": ".core.skill_manager",
        "RobotBrainSystem": ".core.system",
    }
    if name not in __all__:
        raise AttributeError(name)
    value = getattr(import_module(modules.get(name, ".core.types"), __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "QwenVLBrain",
    "IsaacSimulator",
    "SkillRegistry",
    "SkillExecutor",
    "RobotBrainSystem",
    "Action",
    "Observation",
    "Task",
    "SkillPlan",
    "SystemStatus",
    "SkillType",
    "ExecutionMode",
]
