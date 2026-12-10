# ui_run_robot_brain_system.py

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_brain_system.bootstrap import activate_local_extensions

activate_local_extensions()

import time
import traceback
import multiprocessing
import matplotlib
from omegaconf import DictConfig
import hydra
from hydra.core.global_hydra import GlobalHydra

# 导入全局控制台
from robot_brain_system.ui.console import global_console

# 导入状态枚举用于比较
from robot_brain_system.core.types import SystemStatus


def backend_worker(cfg: DictConfig):
    """
    后台业务逻辑线程。
    """
    # 延迟导入，避免在主线程导入过重资源
    from robot_brain_system.core.system import RobotBrainSystem
    from robot_brain_system.utils.logging_utils import setup_logging

    # 1. 设置文件日志
    logger = setup_logging(
        log_level="INFO",
        log_file=cfg["monitoring"]["log_file"],
        redirect_print=False,
    )

    global_console.log("system", "--- ROBOT BRAIN SYSTEM STARTED ---")
    global_console.log("info", f"Log file: {cfg['monitoring']['log_file']}")

    # 2. 创建系统实例
    try:
        system = RobotBrainSystem(cfg)
    except Exception as e:
        global_console.log("error", f"System instantiation failed: {e}")
        traceback.print_exc()
        return

    # Ensure UI exit triggers system shutdown
    def _on_ui_exit():
        try:
            if system.state.is_running:
                global_console.log("system", "UI exit: interrupting running task...")
                try:
                    system.interrupt_task("UI exit")
                except Exception as e_int:
                    global_console.log("error", f"Interrupt on UI exit failed: {e_int}")
            global_console.log("system", "UI exit: shutting down system...")
            system.shutdown()
        except Exception as e:
            global_console.log("error", f"UI exit shutdown failed: {e}")

    global_console.set_shutdown_callback(_on_ui_exit)

    # 3. 初始化系统
    global_console.log("system", "Initializing System Components...")
    if not system.initialize():
        global_console.log("error", "FATAL: System initialization failed. Exiting.")
        return

    # 4. 启动系统主循环
    global_console.log("system", "Starting System Main Loop...")
    if not system.start():
        global_console.log("error", "FATAL: System failed to start. Exiting.")
        system.shutdown()
        return

    # 5. 设置测试场景模式
    test_mode = cfg.get("task", {}).get("test_mode", "full_task")
    if test_mode != "full_task":
        global_console.log("system", f"Setting test scene mode to: {test_mode}")
        try:
            system.env_proxy.set_test_scene_mode(test_mode)
            system.current_test_scene = test_mode
            if not system.reset():
                global_console.log("error", "Failed to reset with test scene mode.")
        except Exception as e:
            global_console.log("error", f"Failed to set test scene mode: {e}")

    # 6. 执行任务（根据配置决定是否自动开始）
    auto_start = cfg.get("task", {}).get("auto_start", False)

    if auto_start:
        task_instruction = cfg.get("task", {}).get(
            "default_instruction",
            "请将桌面的红色工具箱旋转至按钮朝向机械臂，然后按下黄色按钮打开工具箱，从工具箱中取出黄色扳手并递到手掌上。",
        )
        global_console.log("brain", f"[AUTO-START] Executing Task: {task_instruction}")
        if not system.execute_task(task_instruction):
            global_console.log("error", f"Failed to start task: {task_instruction}")
    else:
        global_console.log(
            "system",
            "System ready. Waiting for user commands.\n"
            "  - Type your task instruction to start\n"
            "  - Use /scene <mode> to switch test scenarios\n"
            "  - Use /scenes to list available scenarios\n"
            "  - Use /help for more commands",
        )
        task_instruction = None

    # 7. 监控循环
    global_console.log(
        "info", "Monitoring task execution... (Press Ctrl+C or type /exit to quit)"
    )

    try:
        running_times = int(cfg.get("task", {}).get("run_count", 10))
        success_times = 0
        failed_times = 0

        while system.state.is_running:
            time.sleep(2)

            system_status = system.state.status
            status_dict = system.get_status()
            brain_has_task = status_dict.get("brain", {}).get("has_task", False)

            # === 成功完成判断 ===
            if system_status == SystemStatus.IDLE and not brain_has_task:
                if not auto_start:
                    continue

                global_console.log(
                    "success", "Task completed: System is IDLE and Brain has no task."
                )
                success_times += 1

                if success_times + failed_times >= running_times:
                    global_console.log("system", "Target run count reached.")
                    break

                global_console.log(
                    "brain",
                    f"Restarting Task (Run {success_times + failed_times}/{running_times})...",
                )
                if not system.reset():
                    global_console.log("error", "System reset failed.")
                    failed_times += 1
                    continue

                if not system.execute_task(task_instruction):
                    global_console.log("error", "Failed to restart task.")
                    failed_times += 1

            # === 错误处理 ===
            elif system_status == SystemStatus.ERROR:
                error_msg = system.state.error_message or "Unknown error"
                global_console.log("error", f"System entered ERROR state: {error_msg}")

                if not auto_start:
                    continue

                failed_times += 1

                if success_times + failed_times >= running_times:
                    global_console.log(
                        "system", "Target run count reached (with errors)."
                    )
                    break

                global_console.log(
                    "brain",
                    f"Resetting after error (Attempt {success_times + failed_times}/{running_times})...",
                )
                if not system.reset():
                    global_console.log("error", "System reset failed after error.")
                    continue

                if not system.execute_task(task_instruction):
                    global_console.log("error", "Failed to retry task after error.")

    except Exception as e:
        global_console.log("error", f"Unexpected error in backend loop: {e}")
        traceback.print_exc()
    finally:
        global_console.log("system", "Initiating graceful shutdown...")
        try:
            if system.state.is_running:
                system.interrupt_task("Test run finished.")
        except Exception as e:
            global_console.log("error", f"Interrupt during shutdown failed: {e}")
        finally:
            try:
                system.shutdown()
            except Exception as e:
                global_console.log("error", f"System shutdown failed: {e}")
        global_console.log("system", "Backend worker finished.")


@hydra.main(
    version_base=None, config_path="../robot_brain_system/conf", config_name="config"
)
def main(cfg: DictConfig):
    """
    Main entry point.
    """
    try:
        global_console.run(lambda: backend_worker(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    matplotlib.use("Agg")

    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    GlobalHydra.instance().clear()

    main()
