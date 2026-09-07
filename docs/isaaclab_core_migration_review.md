# IsaacLab 核心目录兼容化迁移审阅报告

## 1. 结论

本次迁移已于 2026-07-29 完成。项目实际使用目录
`/home/yyn/IsaacLab/source/isaaclab` 已吸收
`/home/yyn/IsaacLab/source/isaaclab_new` 中可用的官方升级和实验功能，同时保留了原项目的
UR5、Robot Brain、传感器刷新、渲染和本机资产路径行为。

迁移不是整目录覆盖，而是以旧官方快照 `62f3dad7`、新官方快照 `27cec08c` 和两个工作目录
进行三方语义合并。官方层从核心扩展 0.34.1 更新到 0.36.1；仓库根目录 `VERSION` 仍为
2.0.1，其他扩展没有随之升级。因此，这是 IsaacLab 核心扩展的局部兼容回迁，不等价于
整仓升级。

最终真实集成验收已通过：`Isaac-Move-Battery-UR5-IK-Rel` Server 成功 ready、reset，
读取观察/场景/机器人状态，执行 3 个零动作步进，并经 `shutdown_ack` 正常退出，Server
进程返回码为 0。

## 2. 范围与差异盘点

排除 `__pycache__`、`.pyc`、`*.egg-info` 和 `data_show` 后，新旧目录最初有 44 个文件
不同：

| 类别 | 数量 | 文件范围 |
| --- | ---: | --- |
| 运行时代码 | 35 | actuators 4、app 1、assets 6、controllers 2、devices 1、envs 4、recorder 3、sensors 7、sim 3、terrains 3、utils 1 |
| 官方测试 | 6 | Articulation、ContactSensor、TiledCamera、RayCasterCamera、TerrainImporter、数学工具 |
| 配置/文档 | 3 | `config/extension.toml`、`docs/CHANGELOG.rst`、`setup.py` |

运行时代码的完整迁移范围如下：

- `actuators/__init__.py`、`actuator_base.py`、`actuator_cfg.py`、`actuator_pd.py`
- `app/app_launcher.py`
- `assets/articulation/articulation.py`、`articulation_cfg.py`、`articulation_data.py`
- `assets/asset_base.py`
- `assets/rigid_object_collection/rigid_object_collection.py`、
  `rigid_object_collection_data.py`
- `controllers/differential_ik.py`、`differential_ik_cfg.py`
- `devices/spacemouse/se3_spacemouse.py`
- `envs/manager_based_rl_env.py`
- `envs/mdp/actions/task_space_actions.py`、`envs/mdp/events.py`、
  `envs/mdp/observations.py`
- 新增 `recorder/__init__.py`、`efforts_recorder.py`、`ik_data_recorder.py`
- `sensors/camera/camera.py`、`camera_cfg.py`、`tiled_camera.py`
- `sensors/contact_sensor/contact_sensor.py`
- `sensors/ray_caster/patterns/patterns_cfg.py`、`sensors/ray_caster/ray_caster.py`
- `sensors/sensor_base.py`
- `sim/simulation_cfg.py`、`simulation_context.py`
- `sim/spawners/wrappers/wrappers.py`
- `terrains/__init__.py`、`terrain_importer.py`、`terrain_importer_cfg.py`
- `utils/assets.py`

另外新增 `test/test_core_migration_compat.py`，它是本次迁移的兼容回归测试，不属于最初的
44 个差异文件。

`isaaclab_new` 保持只读对照，没有删除或修改。缓存、egg-info、调试输出和测试生成的
相机吞吐数据均未纳入迁移。

## 3. 官方 0.34.1 → 0.36.1 变化

### 3.1 执行器与 Articulation

- 引入执行器的仿真限位与模型限位分离语义：
  `effort_limit_sim`/`velocity_limit_sim` 负责 PhysX solver 限位，
  原 `effort_limit`/`velocity_limit` 保持兼容并给出弃用提示。
- 增加 `ActuatorBase.is_implicit_model`，将隐式执行器的冲突校验和兼容警告集中到
  `ImplicitActuator`。
- Articulation 增加独立写入关节位置和速度的接口，并修正写入状态后相关缓存时间戳。
- 关节位置、速度、摩擦、固定肌腱限位采用 0.35 的统一命名，同时保留旧属性/方法别名和
  弃用警告。
- 写入关节位置限位时同步更新软限位；默认 armature 和 friction 数据来自用户配置；
  移除先创建零张量再覆盖的冗余缓冲初始化。
- RigidObjectCollection 同步采用新的状态缓存和配置复制行为。

Articulation 的实现和官方测试在迁移后与 `27cec08c` 快照逐字一致，没有夹带实验绘图
代码。

### 3.2 配置隔离、碰撞与接触

- `AssetBase` 和 `SensorBase` 保存配置副本，避免实例初始化过程修改调用者持有的配置。
- 仿真默认关闭不需要的全局接触处理；创建 `ContactSensor` 时自动启用所需接触报告。
- `MultiAssetSpawnerCfg.activate_contact_sensors` 正确传递到实际生成的资产。

### 3.3 相机与 RayCaster

- Camera 配置增加 `semantic_segmentation_mapping`，可以显式控制语义标签颜色。
- TiledCamera 修复 motion vector tile 偏移，并针对 Isaac Sim 4.5 的 instanceable
  segmentation 问题自动取消相关资产实例化。
- 修正 TiledCamera 多模态/深度输出和批量相机处理路径。
- RayCasterCamera 的配置、姿态和 USD Camera 对齐逻辑更新，并迁入相应官方测试。

### 3.4 事件、地形和应用启动

- `reset_root_state_from_terrain` 正确按 `env_ids` 写入根速度。
- TerrainImporter 不再保存不必要的 trimesh/warp mesh；旧 `meshes`/`warp_meshes`
  属性返回空字典并告警。plane 的 prim 路径改为 `{prim_path}/{name}`。
- WebRTC 启动支持显式公网 IP 配置。
- 更新官方 changelog 和核心扩展版本到 0.36.1。

## 4. 本地行为保留与兼容合并

### 4.1 资产路径

`ISAAC_NUCLEUS_DIR` 采用以下顺序解析：

1. 环境变量 `ISAAC_NUCLEUS_ROOT_DIR`；
2. 当前机器有效路径
   `/data/shared_folder/IssacAsserts/isaacsim_assets/Assets/Isaac/4.5`；
3. Isaac Sim carb setting；
4. 确定性的本机路径回退。

这避免了直接采用新版动态设置后，当前 UR5 场景已有资产全部失效。

### 4.2 SimulationCfg 与传感器刷新

- 保留 `SimulationCfg.disable_contact_processing: bool | None = None`。
  旧配置显式传值时只发出弃用警告，不再因未知字段导致配置构造失败；实际接触处理仍由
  ContactSensor 自动管理。
- SensorBase 同时保留新版的 `cfg.copy()` 和原项目的 `force_recompute` 行为。
  强制刷新时所有传感器缓冲都标记为过期。

### 4.3 Robot Brain 事件与观察

- `press`、`touch`、`move` 统一使用安全的上升沿处理。
- 三类事件分别维护 `_last_pressed`、`_last_touched`、`_last_lifted`，修复新版将
  `_last_touched` 错写到 `_last_pressed` 的问题。
- 缺少观察组或观察项时跳过事件，不因可选场景项缺失而中断环境步进。
- 合入 `arm_joint_pos_rel`，保持当前任务只输出前六个机械臂关节。
- 保留原项目 `interactive_scene.py` 的 RenderCfg、原数学工具、URDF 配置以及 UR5
  DLS 坐标变换行为。

### 4.4 Differential IK 与重力补偿

- 所有新增重力补偿字段都有安全默认值；旧式
  `DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True,
  ik_method="dls")` 仍能通过 `validate()`。
- 重力补偿默认关闭，Pinocchio 延迟导入；标准运行不安装 Pinocchio 也能导入和创建
  控制器。
- 重力补偿结果作为单独的 `gravity_compensation_effort` 输出，并由 task-space action
  通过 `set_joint_effort_target` 前馈到关节；不再把力矩错误叠加到关节位置增量。
- 提供近似模型和 Pinocchio 模型选择、运行时开关、负载质量和增益配置。
- 原 UR5 DLS 坐标变换保留为可配置矩阵且仍是默认值；传入 `None` 时使用恒等变换。
- DLS 使用 `torch.linalg.solve`；奇异或病态求解失败时回退到伪逆。

### 4.5 执行器补偿

新增 `GravityCompensationPDActuatorCfg` 和 `GravityCompensationPDActuator`：

- 基于 `IdealPDActuator`，而不是复制一套不一致的 PD 实现；
- 补偿系数默认为空元组/零效果；
- 重力力矩在 effort 裁剪前叠加，最终仍服从执行器 effort 限位；
- 配置类和公共 `actuators` 包均导出该类型。

### 4.6 记录器

新增 `IKDataRecorder` 和 `EffortRecorder`，并做了以下安全化处理：

- 默认 `enabled=False`，禁用时不创建目录、不积累数据；
- 移除绝对输出路径；
- 张量在保存前统一 `detach().cpu()`；
- Matplotlib 仅在显式绘图时局部导入，不在控制热路径加载 QtAgg；
- 不再每步重复落盘，仅在显式 `save()` 或配置的一次性自动保存点写文件。

### 4.7 SpaceMouse

- 默认后端仍为项目已有的 `hidapi`。
- 新增显式 `backend="pyspacemouse"`；仅选择该后端时才延迟导入依赖，缺失时给出明确
  错误。
- 两个驱动不会同时打开同一设备。
- 增加 `SpaceMouse Wireless BT` 产品识别，并使用停止事件实现可控退出。

### 4.8 依赖

Starlette 约束设为 `>=0.46,<1.0`，与当前环境的 0.52.1 兼容。本次 editable 安装使用
`pip install -e source/isaaclab --no-deps`，没有为满足核心扩展而降级或升级用户的其他包。

## 5. 明确未迁移的内容

以下新版内容经审阅后没有回迁：

- Articulation 内未启用的实时 Matplotlib 绘图和热路径采样；
- `operational_space.py` 等文件中的调试注释、临时打印和未完成代码；
- 拼写错误、重复保存和硬编码的个人绝对路径；
- `data_show`、相机吞吐输出、`__pycache__`、`.pyc`、`*.egg-info`；
- 会覆盖原 UR5/Robot Brain 定制的整文件替换。

对应的数据记录能力由默认关闭的 `recorder` 包提供。

## 6. 验证结果

### 6.1 环境和安装

- Conda 环境：`env_isaacsim`
- Python：3.10.19
- Isaac Sim：4.5
- GPU：RTX 4090
- editable 导入路径：
  `/home/yyn/IsaacLab/source/isaaclab/isaaclab/__init__.py`
- editable 版本：0.36.1（刷新前为 0.34.1）
- 默认导入后 `matplotlib.pyplot`、`pyspacemouse`、`pinocchio` 均不在
  `sys.modules`；两个记录器均为 disabled。

### 6.2 静态与迁移专用测试

| 检查 | 结果 |
| --- | --- |
| `git diff --check -- source/isaaclab` | 通过 |
| 全目录 AST 解析 | 328/328 文件通过 |
| `.orig`/`.rej`/`data_show` 残留 | 无 |
| `test_core_migration_compat.py` | 9/9 通过 |

9 项兼容测试覆盖六轴观察、三类事件独立上升沿、IK 重力 effort/开关、补偿执行器裁剪、
旧 IK 配置、旧 SimulationCfg、pyspacemouse 延迟导入、记录器默认无副作用和 Sensor
强制刷新。

### 6.3 官方测试

| 测试组 | 结果 | 说明 |
| --- | --- | --- |
| 数学工具 | 16/16 通过 | CPU 与 CUDA |
| TerrainImporter | 6/6 通过 | 有非致命 PhysX cooking/stage 警告 |
| ContactSensor | 5/5 通过 | 包含禁止接触报告用例 |
| RayCasterCamera | 16/16 通过 | 与 USD Camera 的姿态/内参对齐通过 |
| Articulation | 20/24 通过 | 4 个失败均为同一 fixed-base 根四元数断言，在 1/2 环境和 CPU/CUDA 组合重复 |
| TiledCamera | 27/28 通过 | instanceable 场景 RGB 平均亮度 0.264，低于测试固定阈值 0.3 |

Articulation 和 TiledCamera 的失败文件及对应实现均与官方 `27cec08c` 快照逐字一致。
前者的实际根四元数受当前本机 Panda USD/PhysX 组合影响；后者是 RTX 渲染亮度阈值差异，
而非语义映射或 tile 数据错位。没有为“让测试变绿”而修改物理状态或图像输出。

### 6.4 主 UR5 集成冒烟

任务：`Isaac-Move-Battery-UR5-IK-Rel`，`num_envs=1`，CUDA，headless，
启用三路相机，warm-up 10 步。

验收结果：

- Server 创建 Unix socket 和共享内存并发送 ready；
- 动作空间为 `[1, 7]`；
- reset 成功；
- 观察包含 `policy`、`rgb_camera`、`subtask_terms`；
- policy 中包含 side/top/wrist 三路 224×224 RGB、动作和关节状态；
- 场景读取到 robot、battery、box、charger、三路相机、接触传感器和末端坐标系等
  17 个实体；
- 机器人状态包含 joint positions、joint velocities、end-effector position；
- 连续 3 个零动作步进均返回 reward 0.0、`terminated=False`、
  `truncated=False`；
- 收到 `shutdown_ack`，Server 正常退出码 0，客户端
  `is_initialized=False`、`is_running=False`；
- 默认运行未创建 `data_show`，没有要求 Pinocchio 或 pyspacemouse。

验证命令需要等价于已激活 `env_isaacsim`，并提供非 `dumb` 的 `TERM`。这是现有
`isaaclab.sh` 在 `set -e` 后执行 `tabs 4` 的前置条件；缺少 TTY/Conda 激活时会在
进入 Isaac Sim 前退出，与本次核心迁移无关。

### 6.5 环境既有依赖冲突

`pip check` 仍报告以下已有基线，本次未修改：

- NumPy 1.26.4 与 cupy-cuda12x、opencv-python-headless、rerun-sdk 的声明不一致；
- Protobuf 3.20.3 与 grpcio-reflection、opentelemetry-proto 的声明不一致；
- torchvision 0.20.1 与 lerobot 的声明不一致；
- wandb 0.25.0 与 rl-games 的声明不一致；
- robomimic 对 diffusers、huggingface-hub、transformers 的固定版本要求不满足；
- decord 报告当前平台不受支持。

这些冲突在主 UR5 冒烟中没有阻止 Isaac Sim Server、相机、环境 reset 或步进。

## 7. 已知边界与后续建议

- Pinocchio 精确补偿路径保留但未在标准环境运行验证；默认关闭，不影响当前任务。
- 官方 Articulation/Panda 和 TiledCamera 的两个环境相关断言应作为上游/资产基线单独
  跟踪，不应混入 UR5 控制逻辑修复。
- VLM 服务和端口 2000 的外部动作服务不属于本次核心迁移验收。
- 若后续升级根项目版本或其他 IsaacLab 扩展，应再做一次全仓版本一致性检查；当前不要
  将核心 0.36.1 误认为整仓 0.36.1。
