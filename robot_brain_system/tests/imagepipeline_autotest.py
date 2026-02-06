#!/usr/bin/env python3
"""ImagePipeline AutoTest 框架"""

import os
import time
import json
import random
from datetime import datetime
import numpy as np
from robot_brain_system.ui.console import global_console


class ImagePipelineAutoTest:
    """ImagePipeline 自动化测试"""

    # VLM 指令随机库
    INSTRUCTIONS = {
        "red_box": [
            "红色箱子",
            "红色的箱子",
            "红工具箱",
            "红箱子",
            "红色的工具箱",
            "红色工具箱",
            "红色 box",
            "红色的 box",
        ],
        "spanner": [
            "扳手",
            "板手",
            "工具扳手",
            "扳手工具",
            "spanner",
            "wrench",
            "板手工具",
            "铁制扳手工具",
        ],
        "hand": [
            "手",
            "人手",
            "手掌",
            "手掌心",
            "human hand",
            "hand",
            "palm",
            "人的手掌",
        ],
    }

    SCENE_ALIASES = {
        "scene1": "red_box",
        "1": "red_box",
        "red_box": "red_box",
        "box": "red_box",
        "scene2": "spanner",
        "2": "spanner",
        "spanner": "spanner",
        "tool": "spanner",
        "scene3": "hand",
        "3": "hand",
        "hand": "hand",
        "alice": "hand",
    }

    def __init__(self, tester, output_base_dir: str = "outputs/imagepipeline_autotest"):
        self.tester = tester
        self.output_base_dir = output_base_dir

    def run_scene_autotest(self, scene_name: str, num_tests: int = 10) -> dict:
        """单场景批量测试"""
        scene_key = self._normalize_scene(scene_name)
        if not scene_key:
            global_console.log("error", f"[AutoTest] Unknown scene: {scene_name}")
            return {}

        global_console.log(
            "system", f"[AutoTest] Starting {scene_key} test: {num_tests} iterations"
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(
            self.output_base_dir, f"{scene_key}_autotest_{timestamp}"
        )
        os.makedirs(output_dir, exist_ok=True)

        self.tester.enable_test_scene(scene_key)
        time.sleep(1.5)  # 增加等待时间以确保场景初始化完成

        results = {
            "scene": scene_key,
            "num_tests": num_tests,
            "timestamp": timestamp,
            "output_dir": output_dir,
            "tests": [],
            "statistics": {"success": 0, "error": 0},
        }

        for test_idx in range(num_tests):
            result = self._run_single_test(test_idx, scene_key, output_dir)
            results["tests"].append(result)
            results["statistics"][result["status"]] += 1

            if test_idx < num_tests - 1:
                try:
                    self.tester.reset_test_scene()
                    time.sleep(0.2)
                except Exception as e:
                    global_console.log("warn", f"[AutoTest] Reset warning: {e}")

            if (test_idx + 1) % max(1, num_tests // 10) == 0:
                global_console.log(
                    "info", f"[AutoTest] {test_idx + 1}/{num_tests} done"
                )

        self._save_summary(output_dir, results)
        global_console.log(
            "system",
            f"[AutoTest] Complete: {results['statistics']['success']}/{num_tests} success",
        )
        return results

    def run_all_scenes(self, num_tests_per_scene: int = 10) -> dict:
        """全场景批量测试"""
        all_results = {
            "timestamp": datetime.now().isoformat(),
            "num_tests_per_scene": num_tests_per_scene,
            "scenes": {},
        }

        for scene in ["scene1", "scene2", "scene3"]:
            all_results["scenes"][scene] = self.run_scene_autotest(
                scene, num_tests_per_scene
            )
            time.sleep(1)

        return all_results

    def _run_single_test(self, test_idx: int, scene_key: str, output_dir: str) -> dict:
        """执行单次测试"""
        test_output_dir = os.path.join(output_dir, f"test_{test_idx}")
        os.makedirs(test_output_dir, exist_ok=True)

        result = {
            "test_idx": test_idx,
            "status": "unknown",
            "error": None,
            "timestamp": time.time(),
        }

        try:
            # 获取当前相机图像
            obs = self.tester.env_proxy.update(return_obs=True)
            if obs is None:
                result["status"] = "error"
                result["error"] = "Failed to get observation"
                return result

            obs_dict = obs.data.get("policy", {})
            frame_tensor = obs_dict.get(self.tester.current_camera)
            if frame_tensor is None:
                result["status"] = "error"
                result["error"] = f"No data for camera: {self.tester.current_camera}"
                return result

            instruction = random.choice(self.INSTRUCTIONS[scene_key])
            self.tester.pipeline = None

            try:
                mask, bboxes = self.tester.test_initialize_with_instruction(
                    instruction, visualize=False
                )

                if mask is None:
                    result["status"] = "error"
                    result["error"] = "initialize_with_instruction returned None"
                    return result

                # 获取初始化后的帧用于可视化
                obs_init = self.tester.env_proxy.update(return_obs=True)
                if obs_init is not None:
                    obs_dict_init = obs_init.data.get("policy", {})
                    frame_tensor_init = obs_dict_init.get(self.tester.current_camera)
                    if frame_tensor_init is not None:
                        frame_init = frame_tensor_init[0].cpu().numpy()
                        self._save_visualization(
                            frame_init, bboxes, mask, test_output_dir
                        )

                result["status"] = "success"

            except ValueError as e:
                result["status"] = "error"
                result["error"] = f"Target not found: {str(e)}"
            except Exception as e:
                result["status"] = "error"
                result["error"] = str(e)

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)

        return result

    def _save_visualization(
        self,
        frame: np.ndarray,
        bboxes: list | None,
        mask: np.ndarray | None,
        output_dir: str,
    ) -> None:
        """保存可视化结果"""
        from robot_brain_system.utils.visualization_utils import visualize_all

        os.makedirs(output_dir, exist_ok=True)
        visualize_all(
            frame,
            bboxes=bboxes,
            mask=mask,
            save_path=None,
            save_subplots=True,
            output_dir=output_dir,
            dpi=80,
        )

    def _save_summary(self, output_dir: str, results: dict) -> None:
        """保存统计结果"""
        summary_file = os.path.join(output_dir, "summary.json")
        stats_file = os.path.join(output_dir, "summary.txt")

        # JSON 格式
        with open(summary_file, "w") as f:
            json.dump(
                {
                    "scene": results["scene"],
                    "num_tests": results["num_tests"],
                    "timestamp": results["timestamp"],
                    "statistics": results["statistics"],
                    "test_details": [
                        {
                            "test_idx": t["test_idx"],
                            "status": t["status"],
                            "error": t["error"],
                        }
                        for t in results["tests"]
                    ],
                },
                f,
                indent=2,
            )

        # 文本格式
        with open(stats_file, "w", encoding="utf-8") as f:
            stats = results["statistics"]
            total = results["num_tests"]
            f.write(f"Scene: {results['scene']}\n")
            f.write(
                f"Total: {total}, Success: {stats['success']}, Error: {stats['error']}\n"
            )
            f.write(f"Success Rate: {stats['success'] / total * 100:.1f}%\n\n")
            for test in results["tests"]:
                marker = "✓" if test["status"] == "success" else "✗"
                f.write(f"{marker} Test {test['test_idx']}: {test['status']}")
                if test["error"]:
                    f.write(f" - {test['error']}")
                f.write("\n")

    def _normalize_scene(self, name: str) -> str | None:
        """规范化场景名称"""
        return self.SCENE_ALIASES.get(name.lower())
