from typing import List, Optional
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def visualize_all(
    image: np.ndarray,
    bboxes: Optional[List[List[int]]] = None,
    mask: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    dpi: int = 100,
    return_result: bool = False,
    save_subplots: bool = False,
    output_dir: Optional[str] = None,
):
    """
    可视化图像、边界框和mask

    参数:
    image: RGB格式的输入图像 [H, W, 3]
    bboxes: 边界框列表 [[x1, y1, x2, y2], ...]
    mask: 多目标mask数组，每个像素值为对象ID (0表示背景)
    save_path: 图片保存路径 (None则显示)
    dpi: 输出图像分辨率
    save_subplots: 是否单独保存每个子图
    output_dir: 子图输出目录 (仅当 save_subplots=True 时使用)
    """

    # 创建画布
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Visualization Results", fontsize=16)
    axes = axs.flatten()

    # 子图1: 原始图像
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # 子图2: 带边界框的图像
    axes[1].imshow(image)
    if bboxes:
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            rect = Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="r",
                facecolor="none",
            )
            axes[1].add_patch(rect)
    axes[1].set_title("With Bounding Boxes")
    axes[1].axis("off")

    # 子图3: 单独mask
    if mask is not None:
        # 生成彩色mask (忽略0背景)
        colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        unique_ids = np.unique(mask)
        for obj_id in unique_ids:
            if obj_id == 0:
                continue
            color = plt.cm.get_cmap("tab10")(obj_id % 10)[:3]
            colored_mask[mask == obj_id] = np.array(color) * 255
        axes[2].imshow(colored_mask)
        axes[2].set_title("Segmentation Mask")
    else:
        axes[2].imshow(np.zeros_like(image))
        axes[2].set_title("No Mask Available")
    axes[2].axis("off")

    # 子图4: 叠加mask的图像
    axes[3].imshow(image)
    overlay = None
    if mask is not None:
        # 创建半透明覆盖层
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        unique_ids = np.unique(mask)
        for obj_id in unique_ids:
            if obj_id == 0:
                continue
            color = plt.cm.get_cmap("tab10")(obj_id % 10)
            overlay[mask == obj_id] = [*color[:3], 0.5]  # RGBA格式

        axes[3].imshow(overlay)
    axes[3].set_title("Image with Mask Overlay")
    axes[3].axis("off")

    # 调整布局
    plt.tight_layout()

    # 保存或显示
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()

    # 如果需要，单独保存每个子图
    if save_subplots and output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 保存各个子图
        # 1. 原始图像
        fig_orig = plt.figure(figsize=(6, 5))
        ax_orig = fig_orig.add_subplot(111)
        ax_orig.imshow(image)
        ax_orig.axis("off")
        orig_path = os.path.join(output_dir, "original.png")
        fig_orig.savefig(orig_path, bbox_inches="tight", dpi=dpi)
        print(f"Subplot saved to {orig_path}")
        plt.close(fig_orig)

        # 2. 带边界框的图像
        fig_bbox = plt.figure(figsize=(6, 5))
        ax_bbox = fig_bbox.add_subplot(111)
        ax_bbox.imshow(image)
        if bboxes:
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                rect = Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=2,
                    edgecolor="r",
                    facecolor="none",
                )
                ax_bbox.add_patch(rect)
        ax_bbox.axis("off")
        bbox_path = os.path.join(output_dir, "bbox.png")
        fig_bbox.savefig(bbox_path, bbox_inches="tight", dpi=dpi)
        print(f"Subplot saved to {bbox_path}")
        plt.close(fig_bbox)

        # 3. Mask
        fig_mask = plt.figure(figsize=(6, 5))
        ax_mask = fig_mask.add_subplot(111)
        if mask is not None:
            colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
            unique_ids = np.unique(mask)
            for obj_id in unique_ids:
                if obj_id == 0:
                    continue
                color = plt.cm.get_cmap("tab10")(obj_id % 10)[:3]
                colored_mask[mask == obj_id] = np.array(color) * 255
            ax_mask.imshow(colored_mask)
        else:
            ax_mask.imshow(np.zeros_like(image))
        ax_mask.axis("off")
        mask_path = os.path.join(output_dir, "mask.png")
        fig_mask.savefig(mask_path, bbox_inches="tight", dpi=dpi)
        print(f"Subplot saved to {mask_path}")
        plt.close(fig_mask)

        # 4. Overlay
        fig_overlay = plt.figure(figsize=(6, 5))
        ax_overlay = fig_overlay.add_subplot(111)
        ax_overlay.imshow(image)
        if overlay is not None:
            ax_overlay.imshow(overlay)
        ax_overlay.axis("off")
        overlay_path = os.path.join(output_dir, "overlay.png")
        fig_overlay.savefig(overlay_path, bbox_inches="tight", dpi=dpi)
        print(f"Subplot saved to {overlay_path}")
        plt.close(fig_overlay)

    plt.close()
    if return_result:
        return overlay
