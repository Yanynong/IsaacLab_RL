
# Robot Brain System 技术文档


## 项目定位与核心原理

本系统采用 **Server/Client 分离架构**，实现高性能、低延迟的具身智能闭环：

- **Server**（`isaac_lab_server_shm.py`）：纯 Isaac Sim 仿真进程  
  - 不加载任何大模型、技能或 Brain  
  - 通过 **共享内存**（Shared Memory）写入最新 observation  
  - 通过 **Unix Domain Socket** 接收控制命令  
  - 仅提供环境服务与 success 判断支持

- **Client**（`scripts/run_robot_brain_system.py`）：主控进程  
  - 运行 Qwen-VL 大模型（Brain）进行任务解析与技能规划  
  - 维护 SkillRegistry，所有技能在此注册并执行  
  - 通过 `EnvProxy` 提供本地化 env 接口，屏蔽通信细节  
  - 50Hz 主循环：观测 → 技能推理 → 动作下发 → 监控 → 重规划

**通信机制**  
- 观测：共享内存（~10MB，pickle 序列化）→ 零拷贝、高频率  
- 动作 & 命令：共享内存 + Unix Socket（轻量可靠）

## 环境准备（完整可执行）

```bash
# 1. 克隆仓库并切换分支
git clone https://github.com/SevenFo/IsaacLab.git
cd IsaacLab
git checkout dev_502_bg_sm_align_demo_v0

# 2. 安装 Isaac Sim 4.5（推荐 pip 方式）
参考 https://isaacsim.github.io/IsaacLab/v2.0.0/source/setup/installation/pip_installation.html#installingisaac-sim 
使用 pip 安装 isaacsim 4.5

# 3. 仓库依赖
./isaaclab.sh --install

# 4. thirdparty 子模块同步
git submodule update --init --recursive

# 5. 安装关键 thirdparty（必须）
pip install -e thirdparty/lerobot
pip install -e thirdparty/MocapApi
pip install -e thirdparty/robot-retargeting

# SAM2 + Cutie（object_tracking 技能必需）
cd thirdparty
git clone https://github.com/facebookresearch/sam2.git sam2
cd sam2 && pip install -e . && cd ..

git clone https://github.com/hkchengrex/Cutie.git Cutie
cd Cutie && pip install -e . && python cutie/utils/download_models.py && cd ../..

pip install -r ImagePipeline/requirements.txt
```

## 数字资产准备（必须步骤）

```bash
# 创建资产目录
mkdir -p env_assets

下载并解压环境资产（包含所有 URDF、场景、纹理等）env.zip

unzip env.zip -d env_assets
```

**重要：路径替换**  
编辑 `configs/ur5_lunar_base.yaml`（或其他使用的任务 config），将文件中所有出现的老路径：

```
/home/ps/Projects/isaac-lab-workspace/IsaacLabLatest/IsaacLab/
```

替换为你本地的实际路径，例如：

```
$(pwd)/env_assets/
```

保存后确保无残留旧路径。

## 启动方式与使用说明

### 完整任务测试

```bash
python scripts/run_robot_brain_system.py
```

Client 会自动通过 `./isaaclab.sh -p ...` 启动 Server 子进程并完成连接。  
这是最简单、最稳定的方式，无需手动管理进程。

终端中将会启动一个 UI，其主要部分为日志输出窗口，显示系统运行状态与大模型对话内容，其最下方一行为输入框，可用于发送指令。

#### 终端指令

**系统命令：**
- `/exit` 或 `/quit`：退出系统。
- `/stop` 或 `/abort`：中止当前正在执行的任务。
- `/reset`：重置整个仿真环境及系统状态。
- `/help`：显示帮助信息。

**调试与规划命令：**
- `/plan` 或 `/ls`：显示当前 Brain 生成的任务执行计划与步骤。
- `/del <idx>`：删除计划中指定索引 (`idx`) 的步骤。
- `/reset_box [mode]`：重置箱子及扳手位置。`mode` 可选 `normal`（默认，适合抓取）或 `far`（远距离）。
- `/reset_spanner`：仅重置扳手位置（用于模拟人为干扰）。

**测试场景命令：**
- `/scenes`：列出所有可用测试场景及当前状态。
- `/scene <mode>`：切换测试场景并重置环境。可用模式：
  - `move_box` (或 `1`)：移动箱子测试 - 只需调整箱子位置和朝向
  - `open_box` (或 `2`)：开箱测试 - 重箱子已就位，按钮待按
  - `grasp_spanner` (或 `3`)：抓取扳手测试 - 箱子已开，扳手在内
  - `long_sequence` (或 `4`)：长序列测试 - 从移动箱子开始的完整流程
  - `full_task`：完整任务（默认）
- `/rerandom`：重新随机化当前场景（物体位置/朝向）。
- `/execute [指令]`（别名 `/exec`, `/run`）：执行任务。留空使用当前场景的默认指令。

**自然语言交互：**
- **空闲状态 (IDLE)**：输入任何非指令文本将被视为 **新任务指令**，系统将开始规划并执行。
- **执行状态 (EXECUTING)**：输入文本将被视为 **人类反馈 (Human Feedback)**，系统会立即打断当前动作并根据反馈进行重规划。
- **介入状态 (INTERVENTION)**：当系统主动请求人工介入时，输入文本将作为回答传递给 Agent。

#### 脚本可配置项

- `task_instruction`：任务指令文本，默认为 `"请将桌面的红色工具箱旋转至按钮朝向机械臂，然后按下黄色按钮打开工具箱，从工具箱中取出黄色扳手并递到手掌上。"`，推荐使用默认指令进行测试。

### 视觉感觉能力测试

```bash
python scripts/run_imagepipeline.py
```

该脚本用于独立测试视觉模组（ImagePipeline），支持在仿真环境中通过指令测试目标提取、Mask 生成与 SAM2 追踪能力。

#### 终端指令

**基础测试：**
- `test <description>`: 测试目标检测与分割（例如 `test red box`）。
- `test <description> <cam>`: 在指定相机画面中测试（例如 `test spanner camera_left`）。
- `update`: 更新当前目标的 Mask（需先运行 `test` 成功后）。
- `track [N]`: 连续追踪 N 帧（默认 10 帧），测试时序稳定性。

**场景与环境控制：**
- `scenes`: 列出所有可用的测试场景。
- `scene <name>`: 切换到指定测试场景（例如 `scene 1`）。
- `rerandom`: 重新随机化当前场景（变换物体位置/光照等）。
- `reset`: 重置环境到初始状态。

**相机控制：**
- `cameras`: 列出所有可用相机。
- `cam <name>`: 切换当前视图的相机源。
- `capture [cam]`: 保存当前相机帧截图。

**其他：**
- `status`: 显示当前 Pipeline 状态。
- `clear`: 清除 Pipeline 内部状态。
- `/exit` 或 `/quit`: 退出测试程序。


## 核心组件路径说明

| 组件            | 文件路径                                              |
| --------------- | ----------------------------------------------------- |
| 主入口          | `scripts/run_robot_brain_system.py`                   |
| 纯仿真 Server   | `robot_brain_system/launcher/isaac_lab_server_shm.py` |
| 系统状态机      | `robot_brain_system/core/system.py`                   |
| Brain 实现      | `robot_brain_system/core/brain.py`                    |
| 技能执行器      | `robot_brain_system/core/skill_executor_client.py`    |
| 本地化 Env 接口 | `robot_brain_system/core/env_proxy.py`                |
| 技能注册表      | `robot_brain_system/core/skill_manager.py`            |
| 所有技能实现    | `robot_brain_system/skills/`                          |
| 主配置文件      | `robot_brain_system/conf/config.yaml`                 |

## 已实现技能列表

| 技能名                          | ExecutionMode | 说明                                     |
| ------------------------------- | ------------- | ---------------------------------------- |
| `object_tracking`               | PREACTION     | SAM2+Cutie 实时目标检测，写入 `xxx_aabb` |
| `move_to_target_object`         | STEPACTION    | 移动到目标物体中心                       |
| `move_to_target_pose`           | STEPACTION    | 移动到指定位姿                           |
| `grasp_spanner`                 | STEPACTION    | 专用抓取策略                             |
| `open_box`                      | STEPACTION    | 按按钮打开箱子                           |
| `move_box_to_suitable_position` | STEPACTION    | 调整箱子位置                             |

## 调试常用命令

```python
# 在任意位置（技能、断点）快速查看
env_proxy.scene.keys()                    # 当前场景物体
env_proxy.peek_observation_buffer(n=10)   # 最近 10 帧观测
system.state.status                       # 系统状态
skill_executor.status                     # 当前技能状态
```

## 常见问题

| 问题                      | 原因与解决方案                               |
| ------------------------- | -------------------------------------------- |
| 场景加载失败 / 物体找不到 | 未正确解压 env.zip 或 config 中路径未替换    |
| `object_tracking` 无输出  | 未下载 Cutie 权重或 `target_object` 拼写错误 |
| Client 连接不到 Server    | Server 未启动，或 socket 路径不一致          |
| 动作无响应                | 共享内存名称不匹配，或 Server 已崩溃         |


## QWEN3-VL 模型部署
```bash
CUDA_VISIBLE_DEVICES=0,2 vllm serve /quick_data/models/Qwen/Qwen3-VL-30B-A3B-Instruct-FP8/   --tensor-parallel-size 2   --mm-encoder-tp-mode data   --enable-expert-parallel   --async-schedulin --max-model-len 40000
```