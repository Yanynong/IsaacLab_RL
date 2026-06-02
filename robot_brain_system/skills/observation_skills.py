# from thirdparty.ImagePipeline.imagepipeline import imagepipeline
from typing import Any
import os
import torch
import numpy as np
import cv2
import time
import open3d as o3d
from PIL import Image

from robot_brain_system.core.skill_manager import skill_register
from robot_brain_system.core.types import (
    SkillType,
    ExecutionMode,
    BaseSkill,
    SkillInitError,
)
from robot_brain_system.core.model_adapters_v2 import OpenAIAdapter
from robot_brain_system.skills.imagepipleline import ImagePipeline
from robot_brain_system.utils.visualization_utils import visualize_all
from robot_brain_system.utils.config_utils import hydra_context_base
from cutie.utils.get_default_model import get_default_model
from robot_brain_system.ui.console import global_console


@skill_register(
    name="object_tracking",
    skill_type=SkillType.OBSERVATION,
    execution_mode=ExecutionMode.PREACTION,
    enable_monitoring=False,  # Disable monitoring for this skill
    requires_env=True,
    enable=False,  # Temporarily enabled for testing with EnvProxy
)
class ObjectTracking(BaseSkill):
    """Adding a a tracker for the specific object in the environment, so that other skill can retrieve the pose information of the object from the observation.
    Especially useful for the skills that need to interact with the object and useful for solving object not found problem.
    Args:
        target_object (str): The target object name.
    """

    def __init__(
        self,
        policy_device: str = "cuda",
        env: Any = None,
        **running_params,
    ) -> None:
        super().__init__()
        global_console.log("skill", f"[ObjectTracking] Loaded skill config: {self.cfg}")
        global_console.log("skill", f"[SKILL: ObjectTracking: {running_params}")
        self.target_object = running_params.get("target_object", None)
        if self.target_object is None:
            raise ValueError("target_object must be specified.")
        self.pipeline_instance: dict[str, ImagePipeline] = {}
        self.banned_cameras = self.cfg.get("banned_cameras", [])
        self.output_dir = os.path.join(self.log_dir, "objecttracking")
        os.makedirs(self.output_dir, exist_ok=True)
        global_console.log(
            "skill", f"[ObjectTracking] Banned cameras: {self.banned_cameras}"
        )
        # handle alice
        self.policy_device = policy_device

    def initialize(self, env):
        super().initialize(env)
        obs = env.update(return_obs=True)
        obs_dict = obs.data
        frame = (
            obs_dict["policy"]["camera_left"][0].cpu().numpy()
        )  # Ensure the observation is processed
        Image.fromarray(frame).save(
            os.path.join(self.output_dir, "obs_tracking_initialization.png")
        )
        cameras_data = {
            camera_name: data[0].cpu().numpy()
            for camera_name, data in obs_dict["policy"].items()
            if camera_name.startswith("camera_")
            and camera_name not in self.banned_cameras
        }
        self.vlm = OpenAIAdapter(
            model_name=self.cfg.get("model_name", "custom_model"),
            api_key=self.cfg.get("api_key", "123"),
            base_url=self.cfg.get("base_url", "http://127.0.0.1:8000/v1"),
        )
        sam_checkpoint = "thirdparty/sam2/checkpoints/sam2.1_hiera_large.pt"
        sam_model_config = "configs/sam2.1/sam2.1_hiera_l.yaml"
        with hydra_context_base():
            cutie_default_model = get_default_model()
        _init_success = []
        for key in cameras_data:
            self.pipeline_instance[key] = ImagePipeline(
                self.policy_device,
                sam_checkpoint,
                sam_model_config,
                cutie_default_model,
                self.vlm,
                output_dir=self.output_dir,
            )
            try:
                frame_image = Image.fromarray(cameras_data[key])
                frame_image.save(
                    os.path.join(
                        self.output_dir,
                        f"frame_image_{key}_{int(time.time() * 1000)}.png",
                    )
                )
                self.pipeline_instance[key].initialize_with_instruction(
                    cameras_data[key], self.target_object, visualize=True
                )
                _init_success.append(key)
            except ValueError as e:
                # NO OBJECT IS DETECTED
                # TODO 如果所有视角都没看到就要抛出错误进行处理
                global_console.log(
                    "skill",
                    f"[ObjectTracking] No object detected in {key}, as {e}, please check the camera data.",
                )
                pass
        if len(_init_success) == 0:
            global_console.log(
                "skill",
                f"[ObjectTracking] No camera initialized successfully for {self.target_object}. Please check the camera data.",
            )
            raise SkillInitError(
                f"Target {self.target_object} not found in any camera view currently, you can try to call this skill later when just before the interaction with the object."
            )
        return obs_dict

    def cleanup(self):
        for instance in self.pipeline_instance.values():
            instance.cleanup()

    def execute(self, obs_dict: dict) -> Any:
        """Execute method for PREACTION skills - wraps __call__."""
        return self.__call__(obs_dict)

    def __call__(
        self,
        obs_dict: dict,
    ) -> Any:
        points_list = []
        for instance_key in self.pipeline_instance:
            if not self.pipeline_instance[instance_key].is_initialized:
                global_console.log(
                    "skill",
                    f"[ObjectTracking] {instance_key} is not initialized, skipping.",
                )
                continue
            # 更新掩码
            all_mask, mask_list = self.pipeline_instance[instance_key].update_masks(
                obs_dict["policy"][instance_key][0],
                visualize=self.cfg.get("visualize", False),
            )
            assert len(mask_list) == 1, "Only one mask is expected."
            if not all_mask.any():
                global_console.log(
                    "skill",
                    f"[ObjectTracking] No mask found for {self.target_object} in {instance_key}, skipping.",
                )
                continue

            # === Mask 优化：腐蚀 + 面积检查 ===
            # 将 label map 转为二值 mask
            binary_mask = (all_mask > 0).astype(np.uint8)
            original_area = binary_mask.sum()

            # 腐蚀掉边缘像素，消除 mask 边缘不准确导致的背景点混入
            erode_kernel_size = self.cfg.get("mask_erode_kernel", 5)
            if erode_kernel_size > 0 and original_area > 100:  # mask 太小就不腐蚀
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (erode_kernel_size, erode_kernel_size)
                )
                eroded_mask = cv2.erode(binary_mask, kernel, iterations=1)
                eroded_area = eroded_mask.sum()
                # 如果腐蚀后面积保留超过 30%，则使用腐蚀后的 mask；否则保留原始
                min_area_ratio = self.cfg.get("mask_erode_min_ratio", 0.3)
                if eroded_area > original_area * min_area_ratio:
                    # 用腐蚀后的二值 mask 更新 all_mask（保持 label ID）
                    all_mask = all_mask * eroded_mask
                    if self.cfg.get("visualize", False):
                        global_console.log(
                            "skill",
                            f"[ObjectTracking] Mask eroded: {original_area} -> {eroded_area} pixels "
                            f"({eroded_area / original_area * 100:.1f}% retained, kernel={erode_kernel_size})",
                        )
                else:
                    if self.cfg.get("visualize", False):
                        global_console.log(
                            "skill",
                            f"[ObjectTracking] Mask erosion skipped: would reduce to {eroded_area / original_area * 100:.1f}% < {min_area_ratio * 100:.0f}%",
                        )

            # 面积异常检查
            image_area = all_mask.shape[0] * all_mask.shape[1]
            mask_ratio = original_area / image_area
            max_mask_ratio = self.cfg.get(
                "max_mask_ratio", 0.5
            )  # mask 不应超过图像 50%
            if mask_ratio > max_mask_ratio:
                global_console.log(
                    "skill",
                    f"[ObjectTracking] WARNING: mask ratio {mask_ratio:.2%} > {max_mask_ratio:.0%} in {instance_key}, "
                    f"mask may be incorrect, skipping this camera.",
                )
                continue

            pointcloud: torch.tensor = obs_dict["policy"][f"pointcloud_{instance_key}"][
                0
            ]
            mask_flattened = (
                all_mask.transpose().flatten()
            )  # 转置后再展平，匹配列优先顺序
            masked_pointcloud = pointcloud[mask_flattened]

            # === 点云预过滤：去除无效点（NaN, Inf, 零值）===
            valid_mask = torch.isfinite(masked_pointcloud).all(dim=-1)
            valid_mask &= masked_pointcloud.abs().sum(dim=-1) > 1e-6  # 去除全零点
            masked_pointcloud = masked_pointcloud[valid_mask]
            points_list.append(masked_pointcloud)
            if self.cfg.get("debug_save", False):
                np.savetxt(
                    os.path.join(
                        self.output_dir,
                        f"masked_pointcloud_{instance_key}_{int(time.time() * 10)}.txt",
                    ),
                    masked_pointcloud.cpu().numpy(),
                )
                np.savetxt(
                    os.path.join(
                        self.output_dir,
                        f"masked_pointcloud_unmasked_{instance_key}_{int(time.time() * 10)}.txt",
                    ),
                    pointcloud.cpu().numpy(),
                )
                np.savetxt(
                    os.path.join(
                        self.output_dir,
                        f"masked_pointcloud_mask_{instance_key}_{int(time.time() * 10)}.txt",
                    ),
                    all_mask,
                )
            if self.cfg.get("visualize", False):
                visualize_all(
                    obs_dict["policy"][instance_key][0].cpu().numpy(),
                    None,
                    all_mask,
                    save_path=os.path.join(
                        self.output_dir,
                        f"masked_pointcloud_vis_{instance_key}_{int(time.time() * 1000)}.png",
                    ),
                )
                global_console.log(
                    "skill",
                    f"[ObjectTracking] {instance_key}: mask_pixels={int((all_mask > 0).sum())}, "
                    f"valid_points={len(masked_pointcloud)}",
                )

        # 合并点云并转换为 numpy 数组
        if len(points_list) == 0:
            global_console.log(
                "skill",
                f"[ObjectTracking] No points found for {self.target_object}, returning empty observation.",
            )
            # TODO 删除当前观测技能，并进行反馈！一种可能是随着技能的执行，所有视角中已经都看不到 target object 了导致所有视角的 mask 更新结果都为空
            return obs_dict
        points_tensor = torch.cat(points_list, dim=0)  # 保持在 GPU

        # === GPU 预过滤：百分位距离剔除飞点 ===
        if points_tensor.shape[0] > 20:
            center = points_tensor.median(dim=0).values
            dists = torch.linalg.norm(points_tensor - center, dim=1)
            dist_thresh = torch.quantile(dists, 0.95)
            points_tensor = points_tensor[dists <= dist_thresh]

        points_np = points_tensor.cpu().numpy()

        # 创建 Open3D 点云对象
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_np)

        # === 点云过滤（先下采样减少点数，再做昂贵的过滤）===
        # 第 1 步：体素下采样（大幅减少点数，后续操作更快）
        pcd_downsampled = pcd.voxel_down_sample(voxel_size=0.01)

        # 第 2 步：统计离群值去除（在下采样后的少量点上运行，快很多）
        if len(pcd_downsampled.points) > 10:
            pcd_downsampled, _ = pcd_downsampled.remove_statistical_outlier(
                nb_neighbors=30, std_ratio=1.0
            )

        # 第 3 步：DBSCAN 聚类取最大簇（在下采样后只有几百个点，很快）
        if len(pcd_downsampled.points) > 10:
            labels = np.array(
                pcd_downsampled.cluster_dbscan(
                    eps=0.03, min_points=5, print_progress=False
                )
            )
            if labels.max() >= 0:
                unique_labels, counts = np.unique(
                    labels[labels >= 0], return_counts=True
                )
                largest_cluster_label = unique_labels[np.argmax(counts)]
                pcd_downsampled = pcd_downsampled.select_by_index(
                    np.where(labels == largest_cluster_label)[0]
                )
                if self.cfg.get("visualize", False):
                    global_console.log(
                        "skill",
                        f"[ObjectTracking] DBSCAN: {len(unique_labels)} clusters, "
                        f"largest={counts.max()} pts (total={len(labels)}, noise={(labels == -1).sum()})",
                    )

        # 第 4 步：AABB 合理性检查 + MAD 二次过滤
        aabb = pcd_downsampled.get_axis_aligned_bounding_box()
        aabb_extent = aabb.get_extent()
        max_reasonable_extent = self.cfg.get("max_aabb_extent", 0.35)
        if (
            max(aabb_extent) > max_reasonable_extent
            and len(pcd_downsampled.points) > 20
        ):
            if self.cfg.get("visualize", False):
                global_console.log(
                    "skill",
                    f"[ObjectTracking] WARNING: AABB extent too large ({aabb_extent[0]:.3f}, {aabb_extent[1]:.3f}, {aabb_extent[2]:.3f}), "
                    f"applying MAD filter (max={max_reasonable_extent})",
                )
            pts = np.asarray(pcd_downsampled.points)
            median = np.median(pts, axis=0)
            mad = np.maximum(np.median(np.abs(pts - median), axis=0), 1e-6)
            mask = np.all(np.abs(pts - median) < 3.0 * mad, axis=1)
            if mask.sum() > 5:
                pcd_downsampled = pcd_downsampled.select_by_index(np.where(mask)[0])
                aabb = pcd_downsampled.get_axis_aligned_bounding_box()
                if self.cfg.get("visualize", False):
                    new_extent = aabb.get_extent()
                    global_console.log(
                        "skill",
                        f"[ObjectTracking] After MAD filter: extent=({new_extent[0]:.3f}, {new_extent[1]:.3f}, {new_extent[2]:.3f}), "
                        f"points={len(pcd_downsampled.points)}",
                    )

        obs_dict["policy"][f"{self.target_object}_aabb"] = aabb

        if self.cfg.get("visualize", False):
            aabb_center = aabb.get_center()
            aabb_extent = aabb.get_extent()
            global_console.log(
                "skill",
                f"[ObjectTracking] {self.target_object} AABB: "
                f"center=({aabb_center[0]:.4f}, {aabb_center[1]:.4f}, {aabb_center[2]:.4f}), "
                f"extent=({aabb_extent[0]:.4f}, {aabb_extent[1]:.4f}, {aabb_extent[2]:.4f}), "
                f"points={len(pcd_downsampled.points)}",
            )

        if self.cfg.get("debug_save", False):
            o3d.io.write_point_cloud(
                f"masked_pointcloud_pcd_downsampled_{self.target_object}_{int(time.time() * 1000)}.ply",
                pcd_downsampled,
            )
        return obs_dict
