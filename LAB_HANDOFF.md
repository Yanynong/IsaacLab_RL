# Robot Brain System 实验室交接文档

更新时间：2026-06-02  

## 1. 当前项目做什么

本仓库是在 Isaac Lab/Isaac Sim 上搭建的 Robot Brain System。核心任务是让机械臂和场景中的红色工具箱、黄色按钮、扳手、人手等对象形成闭环交互：

- 先调整工具箱，使按钮朝向机械臂。
- 按下黄色按钮打开工具箱。
- 从工具箱里取出黄色扳手。
- 将扳手递到手掌上。

系统架构是 Server/Client 分离：

- Server：`robot_brain_system/launcher/isaac_lab_server_shm.py`，只负责 Isaac Sim 仿真、观测共享内存、动作执行和 success 判断。
- Client：`scripts/run_robot_brain_system.py`，负责 Brain、大模型规划、技能注册、技能执行、UI 交互和重规划。
- 视觉链路：`scripts/run_imagepipeline.py` 可单独验证 ImagePipeline、SAM2/Cutie 分割和追踪。

## 2. 接手先看哪些文件

| 目的                           | 文件或目录                                                                       |
| ------------------------------ | -------------------------------------------------------------------------------- |
| 系统总说明和交互命令           | `README.md`                                                                      |
| 本交接文档                     | `LAB_HANDOFF.md`                                                                 |
| 主启动脚本                     | `scripts/run_robot_brain_system.py`                                              |
| 视觉链路测试脚本               | `scripts/run_imagepipeline.py`                                                   |
| 机器人 Brain 和任务规划        | `robot_brain_system/core/brain.py`                                               |
| 系统状态机、任务生命周期       | `robot_brain_system/core/system.py`                                              |
| 场景切换和测试场景逻辑         | `robot_brain_system/core/system_scene.py`                                        |
| 自动测试场景逻辑               | `robot_brain_system/core/system_autotest.py`                                     |
| EnvProxy 和共享观测读取        | `robot_brain_system/core/env_proxy.py`                                           |
| 技能注册和调度                 | `robot_brain_system/core/skill_manager.py`                                       |
| 技能实现                       | `robot_brain_system/skills/`                                                     |
| Isaac Lab 任务环境             | `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/move_rot_0923/` |
| 主配置                         | `robot_brain_system/conf/config.yaml`                                            |
| 本地覆盖配置模板位置           | `robot_brain_system/conf/override/buaa.yaml`，该目录被 Git 忽略                  |
| 环境资产                       | `env_assets/`                                                                    |
| 技能权重和数据资产             | `assets/`                                                                        |
| 第三方依赖源码                 | `thirdparty/`                                                                    |
| Docker/部署说明                | `docker/install_instruction/README.md`                                           |
| 旧日志、旧输出、备份和过时文档 | `achieved/`                                                                      |

## 3. 环境恢复步骤

### 3.1 基础仓库

```bash
git clone https://github.com/SevenFo/IsaacLab.git
cd IsaacLab
git checkout dev_502_bg_sm_align_demo_v0
git submodule update --init --recursive
```

安装 Isaac Sim 4.5 和 Isaac Lab 依赖。推荐先按 Isaac Lab 官方 pip 安装方式装 Isaac Sim，再执行：

```bash
./isaaclab.sh --install
```

### 3.2 关键 thirdparty

当前运行链路依赖这些本地源码目录：

```bash
pip install -e thirdparty/MocapApi
pip install -e thirdparty/robot-retargeting
pip install -e thirdparty/sam2
pip install -e thirdparty/Cutie
pip install -r thirdparty/ImagePipeline/requirements.txt
```

注意：

- `thirdparty/ImagePipeline` 当前是被 Git 标记为 modified 的子模块或嵌套仓库，接手前不要随手 reset。
- `thirdparty/transformers` 已归档到 `achieved/thirdparty_archive/transformers`，当前代码没有依赖本地 transformers 源码目录。
- `thirdparty/lerobot` 和 LeRobot 训练脚本已归档到 `achieved/training_archive/`，当前项目不再把训练作为主链路。
- SAM2 权重 `sam2.1_hiera_*.pt` 暂时留在仓库根目录，别在未验证 object tracking 前删除。

### 3.3 数字资产

运行时需要 `env_assets/`，里面是 USD、纹理和场景资产。当前本地已经保留了解压后的目录。原始压缩包已经归档：

```text
achieved/assets_archive/env.zip
```

如果换机器：

```bash
mkdir -p env_assets
unzip achieved/assets_archive/env.zip -d env_assets
```

如果没有本地归档包，可按 `docker/install_instruction/README.md` 中的实验室网盘链接重新下载。

重点检查 `configs/ur5_lunar_base.yaml` 和 Isaac Lab 任务环境中的资产路径。里面可能有旧机器的绝对路径，换机器后要替换成当前仓库路径或 `env_assets/` 下的实际路径。

### 3.4 本地 override 配置

`robot_brain_system/conf/override/` 被 `.gitignore` 忽略，需要每台机器自己创建：

```bash
mkdir -p robot_brain_system/conf/override
cat > robot_brain_system/conf/override/buaa.yaml <<'EOF'
# @package _global_
defaults:
  - _self_

simulator:
  headless: false
  num_envs: 1
  device: "cuda"

brain:
  adapter:
    model: "qwen-vl"
    adapter_type: "openai"
    args:
      api_key: "123"
      base_url: "http://127.0.0.1:8000/v1"

monitoring:
  log_level: "DEBUG"
EOF
```

如果 VLM 服务部署在其他机器，修改 `base_url`。

### 3.5 VLM 服务

Brain 默认走 OpenAI-compatible API。一个可用的 vLLM 启动示例：

```bash
CUDA_VISIBLE_DEVICES=0,2 vllm serve /quick_data/models/Qwen/Qwen3-VL-30B-A3B-Instruct-FP8/ \
  --tensor-parallel-size 2 \
  --mm-encoder-tp-mode data \
  --enable-expert-parallel \
  --async-scheduling \
  --limit-mm-per-prompt.video 0 \
  --max-model-len 24000
```

如果用 AgiBot/VLA 低层服务，参考 `docker/install_instruction/README.md`，默认端口是 `2000`。

## 4. 最小可运行流程

先开 VLM 或 VLA 服务，再在仓库根目录运行：

```bash
python scripts/run_imagepipeline.py
```

在视觉测试 UI 中建议先执行：

```text
scenes
scene 1
test red toolbox
track 10
```

视觉链路稳定后运行完整系统：

```bash
python scripts/run_robot_brain_system.py
```

常用 UI 命令：

```text
/scenes
/scene move_box
/execute
/scene open_box
/execute
/scene grasp_spanner
/execute
/scene full_task
/execute
/reset
/exit
```

建议新同学先按 `move_box`、`open_box`、`grasp_spanner`、`full_task` 顺序验收，单项稳定后再跑完整任务。

## 5. achieved 归档说明

本次整理把不应留在代码主路径的日志、输出、旧报告、旧脚本、训练材料和备份移动到了 `achieved/`。该目录已经加入 `.gitignore`，避免大文件进入 Git 状态。

| 归档目录                          | 内容                                                                  | 大小约 |
| --------------------------------- | --------------------------------------------------------------------- | ------ |
| `achieved/outputs/`               | 历史运行输出、Hydra 输出、可视化输出                                  | 20G    |
| `achieved/logs/`                  | Robot Brain System 日志、UI debug log、wandb、docker 构建日志         | 1.1G   |
| `achieved/training_archive/`      | 已拆出的 LeRobot 训练脚本、训练配置、训练说明和 `thirdparty/lerobot`  | 78M    |
| `achieved/thirdparty_archive/`    | `thirdparty_backup`、`thirdparty_back_bak`、未使用的本地 transformers | 3.5G   |
| `achieved/assets_archive/`        | `env.zip`、`env_assets.tar.xz`、旧视频、旧 `grasp_old.pth`            | 2.3G   |
| `achieved/datasets_archive/`      | 旧 `assets/generated_dataset.hdf5`                                    | 267M   |
| `achieved/docker_export_archive/` | 离线 docker 镜像、分卷部署包、导出 workspace                          | 150G   |
| `achieved/docs_archive/`          | 自动测试/重构报告                                                     | 48K    |
| `achieved/research_docs/`         | 验收 PDF、基金测试报告、研究内容补写稿、notes                         | 4.4M   |
| `achieved/legacy_code/`           | 旧 `robot_brain_system/backup` 和 broken backup 脚本                  | 232K   |
| `achieved/legacy_scripts/`        | 旧 LMD/VLM 启动脚本                                                   | 8K     |
| `achieved/diagnostics/`           | 环境采集、代码汇总、Copilot 临时报告、joint index JSON                | 880K   |
| `achieved/scene_zips/`            | `scene_1.zip`、`scene_2.zip`、`scene_3.zip`                           | 30M    |
| `achieved/notebooks/`             | 旧 `nootbooks/` 可视化 notebook                                       | 20K    |
| `achieved/cache/`                 | Python cache、pytest cache、shader cache                              | 7.2M   |

如果需要恢复某个归档文件，直接从 `achieved/` 移回原位置即可。例如：

```bash
mv achieved/legacy_scripts/run_lmd_image.sh .
```

训练相关内容已经集中在 `achieved/training_archive/`，后续如果拆成独立项目，可以从那里恢复。

## 6. 维护时最容易踩坑的点

- 绝对路径：`configs/`、`robot_brain_system/conf/override/buaa.yaml` 和部署说明里会出现 `/home/ps/...`、`/quick_data/...`、`/data/shared_folder/...`。换机器第一件事就是查路径。
- 本地密钥和服务地址：`robot_brain_system/conf/override/` 不进 Git，后续机器必须自己建。
- VLM 模型上下文：完整任务 prompt 和图像输入较长，`--max-model-len` 太小会导致规划失败或输出截断。
- ImagePipeline：文件名 `robot_brain_system/skills/imagepipleline.py` 里 `pipleline` 是历史拼写，改名会牵涉 import，先不要轻易改。
- 低层 VLA 服务：`pressbutton`、`graspspanner`、`liftandmoveBox` 默认端口都是 `2000`，如果技能动作没反应，先查服务是否启动。
- 共享内存和 socket：Client 连接失败时，看 `robot_brain_system/launcher/isaac_lab_server_shm.py`、`robot_brain_system/core/env_proxy.py` 和最新 `logs/robot_brain_system_*`。
- 大文件：`assets/`、`env_assets/`、`env_vllm/`、`achieved/docker_export_archive/export/`、`achieved/` 都不是普通源码目录，提交或迁移前要单独确认。
- Git 子仓库：`thirdparty/ImagePipeline` 当前有 modified 状态，后续同学更新前先保存本地改动。

## 7. 修改功能的入口

新增或调整任务规划：

- 先看 `robot_brain_system/core/brain.py`。
- 再看 `robot_brain_system/core/types.py` 中 plan、skill、system state 的数据结构。
- 如果涉及执行生命周期，看 `robot_brain_system/core/system.py`。

新增技能：

- 在 `robot_brain_system/skills/` 里实现技能。
- 在 `robot_brain_system/core/skill_manager.py` 注册。
- 如果需要 success 判断，在 `robot_brain_system/conf/config.yaml` 的 `skills` 或 `test_scenes.scene_to_skill` 里补配置。
- 如果技能依赖仿真观测，在 `robot_brain_system/core/env_proxy.py` 确认 observation key。

调整仿真场景：

- Isaac Lab 任务环境在 `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/move_rot_0923/`。
- 机器人配置主要在 `config/robots/alice.py` 和 `config/ur5/`。
- success/termination 逻辑看 `mdp/terminations.py`。

调整视觉：

- 独立测试先跑 `scripts/run_imagepipeline.py`。
- 系统技能入口看 `robot_brain_system/skills/imagepipleline.py` 和 `robot_brain_system/skills/observation_skills.py`。
- object tracking 相关依赖主要在 `thirdparty/ImagePipeline`、`thirdparty/sam2`、`thirdparty/Cutie`。
