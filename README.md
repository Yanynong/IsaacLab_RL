# Battery PixelSAC integration

本副本已接入 C108 电池共享噪声策略。启动 VLA、运行主项目、验证及回退步骤见
[接入与运行说明](docs/battery_pixelsac_integration.md)。默认主项目命令仍为
`python scripts/run_robot_brain_system.py`。

# Robot Brain System 技术文档

## 项目定位

本项目是在 Isaac Lab/Isaac Sim 上运行的具身智能闭环系统。当前主任务是让机械臂围绕红色工具箱、黄色按钮、黄色扳手和人手完成一组可测试操作：

- 调整工具箱位置和朝向，使按钮朝向机械臂。
- 按下黄色按钮打开工具箱。
- 从工具箱中取出黄色扳手。
- 在完整任务中将扳手递到手掌上。

系统采用 Server/Client 分离架构：

- Client：`scripts/run_robot_brain_system.py`，启动 UI、Brain、技能注册和技能执行器。
- Server：`robot_brain_system/launcher/isaac_lab_server_shm.py`，作为纯 Isaac Lab 仿真进程运行。
- 通信：观测通过共享内存传输，控制命令通过 Unix Domain Socket 传输。
- EnvProxy：`robot_brain_system/core/env_proxy.py`，让 Client 侧技能以本地接口访问远端仿真环境。

## 核心入口

| 目的               | 文件或目录                                                                                     |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| 主系统入口         | `scripts/run_robot_brain_system.py`                                                            |
| 视觉链路测试入口   | `scripts/run_imagepipeline.py`                                                                 |
| 主配置             | `robot_brain_system/conf/config.yaml`                                                          |
| 本地覆盖配置       | `robot_brain_system/conf/override/buaa.yaml`                                                   |
| Brain              | `robot_brain_system/core/brain.py`                                                             |
| 状态机             | `robot_brain_system/core/system.py`                                                            |
| 命令处理           | `robot_brain_system/core/system_commands.py`                                                   |
| 场景切换           | `robot_brain_system/core/system_scene.py`                                                      |
| 自动测试           | `robot_brain_system/core/system_autotest.py`                                                   |
| 技能注册/执行      | `robot_brain_system/core/skill_manager.py`、`robot_brain_system/core/skill_executor_client.py` |
| 技能实现           | `robot_brain_system/skills/`                                                                   |
| Isaac Lab 任务环境 | `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/move_rot_0923/`               |
| 场景资产配置       | `configs/ur5_lunar_base.yaml`                                                                  |

## 环境准备

### 1. Isaac Lab

```bash
git clone https://github.com/SevenFo/IsaacLab.git
cd IsaacLab
git checkout dev_502_bg_sm_align_demo_v0

# 安装 Isaac Sim 4.5 后安装仓库依赖
./isaaclab.sh --install
```

### 2. thirdparty

当前运行链路只需要视觉、动作服务和重定向相关依赖。

```bash
git submodule update --init --recursive thirdparty/Cutie thirdparty/ImagePipeline thirdparty/sam2

pip install -e thirdparty/MocapApi
pip install -e thirdparty/robot-retargeting
pip install -e thirdparty/sam2
pip install -e thirdparty/Cutie
pip install -r thirdparty/ImagePipeline/requirements.txt
```

如果 Cutie 权重未下载：

```bash
cd thirdparty/Cutie
python cutie/utils/download_models.py
cd ../..
```

SAM2 权重当前放在仓库根目录和 `thirdparty/sam2/checkpoints/` 相关路径下。`object_tracking` 默认使用：

```text
thirdparty/sam2/checkpoints/sam2.1_hiera_large.pt
configs/sam2.1/sam2.1_hiera_l.yaml
```

## 资产准备

运行时需要解压后的 `env_assets/`。原始压缩包已归档在：

```text
achieved/assets_archive/env.zip
```

换机器时可恢复：

```bash
mkdir -p env_assets
unzip achieved/assets_archive/env.zip -d env_assets
```

然后检查 `configs/ur5_lunar_base.yaml` 和 `source/isaaclab_tasks/.../move_rot_0923/` 下的资产路径。如果还有旧机器绝对路径 `/home/ps/Projects/isaac-lab-workspace/IsaacLabLatest/IsaacLab/`，需要替换成本机仓库路径或 `env_assets/` 下的实际路径。

## 本地配置

主配置是 `robot_brain_system/conf/config.yaml`。它会加载：

```yaml
defaults:
  - simulator: config
  - brain: config
  - _self_
  - override: buaa
```

`robot_brain_system/conf/override/` 被 Git 忽略，需要每台机器自己创建。一个常用模板：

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
    adapter_type: "openai"
    model: "qwen-vl"
    args:
      api_key: "123"
      base_url: "http://127.0.0.1:8000/v1"

monitoring:
  log_level: "DEBUG"
EOF
```

默认 `robot_brain_system/conf/brain/config.yaml` 使用 `lmdeploy` 和 `InternVL3-8B` 配置；如果走 OpenAI-compatible VLM 服务，请用 override 明确覆盖 `adapter_type`、`model` 和 `base_url`。

## 启动 Robot Brain System

先启动 VLM 服务和低层动作服务，再运行：

```bash
python scripts/run_robot_brain_system.py
```

Client 会自动通过 `./isaaclab.sh -p robot_brain_system/launcher/isaac_lab_server_shm.py` 启动仿真 Server 子进程。日志默认写入：

```text
logs/robot_brain_system_<timestamp>/robot_brain_system.log
```

### VLM 服务示例

如果使用 OpenAI-compatible vLLM 服务，可参考：

```bash
CUDA_VISIBLE_DEVICES=0,2 vllm serve /quick_data/models/Qwen/Qwen3-VL-30B-A3B-Instruct-FP8/ \
  --tensor-parallel-size 2 \
  --mm-encoder-tp-mode data \
  --enable-expert-parallel \
  --async-scheduling \
  --limit-mm-per-prompt.video 0 \
  --max-model-len 24000
```

### 低层动作服务

`open_box`、`grasp_spanner`、`move_box_to_suitable_position` 通过 `GO1Client` 调用外部低层动作服务。当前配置端口：

```yaml
skills:
  pressbutton:
    port: 2000
  graspspanner:
    port: 2000
  liftandmoveBox:
    port: 2000
```

如果技能没有动作输出，优先检查端口 `2000` 的 VLA/动作服务是否启动。

## UI 命令

### 任务控制

- `/exit`、`/quit`：退出系统。
- `/stop`、`/abort`：中止当前任务。
- `/reset`：完整重置系统。
- `/help`：显示命令帮助。
- `/plan`、`/ls`：显示当前 Brain 计划。
- `/del <idx>`：删除计划中的指定步骤。

### 场景与执行

- `/scenes`：列出测试场景和当前场景。
- `/scene <mode>`：切换场景并重置环境。
- `/rerandom`：重新随机化当前场景。
- `/execute [指令]`、`/exec [指令]`、`/run [指令]`：执行任务。留空时使用当前场景默认指令。

可用场景：

| 场景            | 别名         | 成功条件                                | 超时   |
| --------------- | ------------ | --------------------------------------- | ------ |
| `move_box`      | `move`、`1`  | `lift_eef`，箱子被移动到目标位置        | 300 秒 |
| `open_box`      | `open`、`2`  | `box_open`，箱盖打开                    | 300 秒 |
| `grasp_spanner` | `grasp`、`3` | `leave_spanner`，扳手离开箱子           | 300 秒 |
| `long_sequence` | `long`、`4`  | 连续完成移动箱子、开箱、取扳手前 3 阶段 | 900 秒 |
| `full_task`     | `full`       | 完整任务，由 Brain/执行历史判断         | 900 秒 |

当前配置中 `move_box`、`open_box`、`grasp_spanner`、`long_sequence` 属于基础/长序列测试场景，主要按技能完成状态判断；`full_task` 是完整任务场景。

### 自动测试

- `/autotest <scene> <N>`：指定场景运行 N 次自动测试，例如 `/autotest move_box 10`。
- `/autotest all <N>`：对基础场景各运行 N 次。
- `/stop_autotest`：停止自动测试。

自动测试报告和过程日志会写入当前 `logs/robot_brain_system_<timestamp>/` 下。

### 环境辅助

- `/reset_box [normal|far]`：重置箱子位置，`far` 可用于人为干预场景。
- `/reset_spanner`：重置扳手位置。

### 自然语言输入

- 系统空闲时，直接输入自然语言会作为新任务执行。
- 任务执行中，直接输入自然语言会作为 human feedback，打断当前技能并触发重规划。
- `human_intervention` 技能等待输入时，文本会交给该技能处理。

## 视觉链路测试

独立测试 ImagePipeline：

```bash
python scripts/run_imagepipeline.py
```

该脚本会启动视觉测试环境 `Isaac-Move-Box-UR5-IK-Rel-rot-0923-visual-test`，默认相机优先使用 `inspector_top`。

常用命令：

- `help`、`h`、`?`：显示帮助。
- `test <target> [camera]`：按文字描述检测/分割目标，例如 `test red box`。
- `update`：在已初始化目标后更新 mask。
- `track [N]`：连续追踪 N 帧，默认 10。
- `cameras`、`cams`：列出可用相机。
- `cam <name>`：切换相机。
- `capture [camera]`：保存当前帧。
- `scenes`：列出视觉测试场景。
- `scene <name>`：启用测试场景。
- `rerandom`、`randomize`、`rand`：重新随机化当前视觉测试场景。
- `reset`：重置环境。
- `status`：显示状态。
- `clear`：清理 pipeline 状态。
- `/autotest <scene> <N>`：视觉自动测试。
- `/autotest all <N>`：所有视觉测试场景自动测试。
- `/exit`、`/quit`、`exit`、`quit`：退出。

视觉测试场景：

| 场景     | 别名                   | 内容                              |
| -------- | ---------------------- | --------------------------------- |
| `scene1` | `1`、`red_box`、`box`  | 红色工具箱检测，含 0-3 个干扰箱子 |
| `scene2` | `2`、`spanner`、`tool` | 扳手检测，含 0-2 个干扰工具       |
| `scene3` | `3`、`hand`、`alice`   | 人手检测，使用 Alice 模型         |

输出会写入当前日志目录下的 `imagepipeline/` 和 `imagepipeline_autotest/`。

## 当前技能

| 技能名                          | ExecutionMode | 说明                                                                   |
| ------------------------------- | ------------- | ---------------------------------------------------------------------- |
| `object_tracking`               | PREACTION     | 对目标物体做 VLM+SAM2+Cutie 检测与追踪，把目标观测写入后续技能可读状态 |
| `move_box_to_suitable_position` | STEPACTION    | 调整红色工具箱位置和朝向                                               |
| `open_box`                      | STEPACTION    | 按下黄色按钮打开工具箱                                                 |
| `grasp_spanner`                 | STEPACTION    | 抓取工具箱中的黄色扳手                                                 |
| `move_to_target_pose`           | STEPACTION    | 末端移动到指定 pose                                                    |
| `move_to_target_object`         | STEPACTION    | 末端移动到目标物体上方，依赖目标观测                                   |
| `human_intervention`            | STEPACTION    | 暂停等待人工输入，用于无法自主继续的场景                               |

`simple_test_skills.py` 中的测试技能默认 `enable=False`，主要用于开发验证，不是当前任务主线。

## 调试速查

```python
env_proxy.scene.keys()                    # 当前远端场景物体
env_proxy.peek_observation_buffer(n=10)   # 最近观测缓存
system.state.status                       # 系统状态
skill_executor.status                     # 当前技能执行状态
```

常见排查顺序：

| 现象                         | 优先检查                                                                    |
| ---------------------------- | --------------------------------------------------------------------------- |
| 场景加载失败或物体找不到     | `env_assets/` 是否完整，`configs/ur5_lunar_base.yaml` 是否还有旧绝对路径    |
| Client 连接不到 Server       | Isaac Sim 是否能启动，`isaac_lab_server_shm.py` 子进程日志是否报错          |
| 共享内存/Socket 报错         | 清理残留进程后重启，确认 `/tmp/isaac_sim_*.sock` 没有旧连接干扰             |
| `object_tracking` 找不到目标 | VLM 服务地址、SAM2/Cutie 权重、相机画面和 `banned_cameras` 配置             |
| 技能无动作                   | 端口 `2000` 的低层动作服务是否启动，`skills.*.port` 是否一致                |
| full_task 计划异常           | 看 UI 中 `/plan` 输出、`robot_brain_system/core/brain.py` prompt 和最新日志 |

## 归档说明

旧输出、旧日志、docker 离线包、旧报告等已移入 `achieved/`。该目录默认被 `.gitignore` 忽略。需要查历史材料时看：

```text
achieved/ARCHIVE_INDEX.md
```
