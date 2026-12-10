# 电池 PixelSAC 接入与运行

修改位于 `/home/yyn/IsaacLab_RL`。原 `/home/yyn/IsaacLab`、
`/home/yyn/IsaacLab_C108` 和 `/home/yyn/AgiBot-World` 源码保持原状。
原有未提交的 Robot Brain 电池恢复修改已保留；修改前备份位于
`.integration_backup/20261208-231617/`，其中包含工作区/暂存区 patch 和源码归档。

## 本次验证结果

当前默认配置已更新为 alpha=0.25 和无速度要求的稳定放置，相关 82 项回归测试通过，
记录见 `logs/battery_alpha025_no_velocity_tests.log`。更新后尚未复跑完整三轮业务任务。
下列真实模型/GPU/共享内存验证为首次接入时完成的记录。

- 新增 10 项 CPU 接入测试通过，原有 59 项电池业务/恢复测试通过。
- 与 C108 原始 actor 对同一真实观测比较，最大绝对误差为 0。
- 253 个复制资产的哈希校验通过。
- GPU 无界面仿真加载成功，三路相机有效，实际关节顺序和 `[1,57]` 观测正确。
- 指定 checkpoint-7000 的真实 VLA 测试通过：固定噪声可复现、不同噪声影响动作、
  旧请求兼容、错误形状和 NaN 返回 422。
- 实际 `AssembleBattery` 技能通过共享内存执行 3 步策略动作；服务器返回
  `shutdown_ack` 并以退出码 0 关闭。
- 原 IsaacLab 的 462 个源码/配置文件与修改前备份一致，AgiBot 原推理源码哈希未变。

验证文件：`logs/pixelsac_smoke/summary.json`、`logs/pixelsac_service_test.log`、
`logs/pixelsac_server_smoke.json` 和 `logs/pixelsac_server_smoke.log`。
本次未运行 100 轮性能评估或完整 Brain 业务自动测试；3 步联调只验证接口及执行链路。

无 GUI 事件循环的共享内存联调工具：

```bash
python scripts/evaluation/smoke_robot_brain_pixelsac.py --port 2000 --steps 3
```

`isaaclab.sh` 已将终端制表符设置改为仅在真实终端执行，修复后台子进程因
`TERM=dumb` 提前退出的问题。

## 运行顺序

### 1. 启动支持共享噪声的 VLA

在原来能够运行 AgiBot VLA 的 Python 环境中执行。本机验证环境为
`/home/yyn/miniconda3/envs/agibot_env/bin/python`。

```bash
cd /home/yyn/AgiBot-World
CUDA_VISIBLE_DEVICES=1 python /home/yyn/IsaacLab_RL/scripts/deployment/deploy_battery_vla.py \
  --agibot-root /home/yyn/AgiBot-World \
  --model_path /home/yyn/AgiBot-World/go1_air_0417_battery/checkpoint-6000 \
  --data_stats_path /home/yyn/AgiBot-World/go1_air_0417_battery/dataset_stats.json \
  --port 2000
```

原 `evaluate/deploy.py` 不接收外部噪声。新的启动器使用本仓库
`integrations/agibot/` 内经过修改的部署和模型模块，其他 AgiBot 依赖、权重和统计仍来自原目录。
它不会覆盖原仓库。`shared_noise.patch` 用于审阅相对于原源码的修改，运行上述命令无需应用该补丁。
启动器校验 `upstream_manifest.json` 中原文件的哈希；若上游代码改变，需要先审阅适配兼容性。

`CUDA_VISIBLE_DEVICES=1` 对此进程将物理 GPU 1 映射成内部 `cuda:0`。
不要把模型内部设备改成 `cuda:1`。

### 2. 执行 CPU 和服务检查

在原主项目的 Isaac Sim Python 环境中执行：

```bash
cd /home/yyn/IsaacLab_RL
python scripts/tools/check_battery_pixelsac.py --verify-assets --service
```

检查会加载 actor、重放 checkpoint 中保存的一份真实观测、验证噪声和资产哈希，
并查询 VLA 的 `/capabilities`。服务不支持噪声时技能会在执行前失败，避免静默忽略 actor。

### 3. 启动主项目

```bash
cd /home/yyn/IsaacLab_RL
python scripts/run_robot_brain_system.py
```

默认配置 `deployment=c108_pixelsac`，仿真使用 `cuda:0`，actor 使用 CPU，
服务地址为 `127.0.0.1:2000`，learned 噪声干预系数为 `alpha=0.25`。
沿用原项目的 Brain 服务配置 `override=buaa`；
其原有 Qwen 服务仍需按照原方式准备。

入口与仿真子进程将本目录的扩展放到导入路径前面，不需要重新安装 editable 包，
也不会把原 IsaacLab 环境的安装指向改掉。

如需无界面运行，在命令后增加 `simulator.headless=true`。
先进行少量业务测试：

```text
/autotest open_battery_box 3
/autotest assemble_battery 3
/autotest battery_full_task 3
```

## 配置与回退

同一训练兼容场景下切换零噪声基线：

```bash
python scripts/run_robot_brain_system.py skills.assemble_battery.pixelsac.noise_mode=zero
```

当前默认 learned 模式使用 `z = 0.75 * z_gaussian + 0.25 * z_actor`。
`z_gaussian` 为完整 `[1,30,7]` 上逐元素独立采样的标准高斯噪声；
`z_actor` 为确定性 actor 的 7 维输出重复 30 步。
混合后的噪声不裁剪到 actor 的 `[-1.5,1.5]` 范围，以保留高斯基线分布。
每次预测重新采样高斯分量，所以混合模式的输出含随机性。
`noise_mode=zero` 始终发送全零噪声，忽略混合系数。
设置 `skills.assemble_battery.pixelsac.alpha=1.0` 可恢复完整 actor 噪声；
设置 `alpha=0.0` 使用高斯初始噪声。日志会记录 `noise_alpha` 和混合噪声统计。
CPU preflight 仍以 alpha=1 检查网络与导出参考值的一致性。

恢复原电池环境及原 VLA 技能行为：

```bash
python scripts/run_robot_brain_system.py deployment=legacy
```

覆盖服务地址或端口：

```bash
python scripts/run_robot_brain_system.py \
  skills.open_battery_box.port=2009 skills.assemble_battery.port=2009
```

`SkillExecutorClient` 将解析后的电池技能配置传给构造函数，避免类名
`assemblebattery` 与注册名 `assemble_battery` 不一致或重复读配置丢失命令行覆盖。
显式技能参数优先于解析后的配置，其次为默认值。

## 模型和观测约定

actor 来源：

```text
/home/yyn/IsaacLab_C108/logs/dsrl_pixel_sac/battery_shared_noise/
2026-08-20_10-37-14_seed101/checkpoints/final_000500000.pt
```

推理产物为 `models/battery_pixelsac/actor.pt`，约 4.12 MiB，
只包含 actor 权重和元数据，使用 `weights_only=True` 加载。
`manifest.json` 记录来源及哈希；`reference_observation.npz` 保存真实训练观测与期望输出。
必要时可重新导出：

```bash
python scripts/tools/export_battery_pixelsac_actor.py \
  --checkpoint /home/yyn/IsaacLab_C108/logs/dsrl_pixel_sac/battery_shared_noise/2026-08-20_10-37-14_seed101/checkpoints/final_000500000.pt \
  --output models/battery_pixelsac/actor.pt
```

只应将可信本地训练 checkpoint 交给导出工具，因为其中包含完整的 Python/numpy 训练恢复状态。

新任务为 `Isaac-Move-Battery-UR5-IK-Rel-PixelSAC`。
原 `policy` 保留三路 RGB 和 14 维未包装关节相对位置。
新增 `rl_policy` 顺序固定：

| 切片 | 内容 |
| --- | --- |
| 0:7 | 上一步实际动作 |
| 7:21 | 14 个关节相对默认位置 |
| 21:47 | 电池 COM、charger_3、把手和相对几何 |
| 47:50 | 末端位置 |
| 50:54 | 末端四元数 |
| 54:56 | 夹爪状态，沿用训练时顺序及符号 |
| 56:57 | 把手接触信号，训练阈值 |

actor 独立读取腕部 RGB，按双线性插值、round、uint8 得到 64×64；
网络内部执行 `/255`。VLA 的三路图像保留 224×224，由原服务进行自己的图像预处理。
确定性 actor 输出 `[1,7]`，范围 `[-1.5,1.5]`，逐帧重复成 `[1,30,7]`。
这组数是扩散初始噪声，不能作为机械臂动作直接执行。

VLA 使用原 MsgPack 协议，新增可选字段 `initial_noisy_action`。
噪声不使用动作统计归一化，状态归一化和最终动作反归一化仍由 VLA 服务各执行一次。
返回 30 步实际动作，仅执行前 15 步；IK scale 继续由环境处理。
`dt=0.01`、`decimation=3`，请求中的 `ctrl_freqs=30` 保持训练设置。

actor 在各次重试之间缓存。每次请求记录后端、actor 哈希、噪声统计及 actor/VLA 延迟。
请求异常、非法动作和缺失服务能力进入现有失败流程，不自动切换其他策略。

## 资产与成功判定

训练资产完整复制到 `source/isaaclab_assets/data/c108_battery/`，
其中 `manifest.json` 记录 253 个文件的哈希。资产和权重不纳入普通源码提交。
新环境独立使用这些资产，保持训练场景的电池质量配置、碰撞参数、重置高度及相机配置。
相关配置位于 `c108_scene_cfg.py`；原任务配置不改动。

默认完整任务从闭箱开始，开箱成功及回位后执行抓取。
独立策略评估从开箱状态开始，使用下述当前成功判据。

Robot Brain 默认使用 `battery_placed_stable_no_velocity`：电池 COM 位于训练成功区域，
且两个具名的受控关节 `finger_joint_1`、`finger_joint_2` 均已打开（绝对角度小于 0.15 rad），
连续满足 10 个控制周期，约 0.3 秒仿真时间。
训练区域中心为 `(1.435,-3.257,2.858)` 米，完整尺寸为 `(0.10,0.035,0.03)` 米。
不读取、不约束电池线速度和角速度；闭爪或 COM 离开区域会清零连续计数。
这一业务判据同时用于默认 PixelSAC 后端和命令行切换的 `backend=vla`。
`deployment=legacy` 仍可恢复原项目的 `battery_stacked`。
成功通过 `skill_success` 返回，不在服务器内部自动重置场景。
保留现有掉落、张爪、等待稳定、现场重抓、物理回位和停止处理。

### 正常放置的掉落误判修正

掉落检测现在额外读取实际夹爪动作指令：非负为张爪，负值为闭爪。
已抓起电池后，主动张爪会进入释放阶段，即使物理关节尚未打开，也不会把
电池下降及夹爪撤离判为意外掉落。释放状态跨后续撤离闭爪指令保留；
只有再次靠近、闭爪并抬升达到原抬升阈值，才重新启用该次抓取的掉落计数。

使用 `battery_stacked` 时，电池进入上述原项目的充电器放置区域即暂停掉落计数，
覆盖尚未满足原夹爪关节条件的正常放置过程。
这些保护不直接判定成功，仍由当前配置的成功判据确认。
默认无速度稳定放置判据使用训练的 COM 目标框进行保护。
目标区域外的闭爪滑落继续检测；人为掉落指令保留优先级。

服务端会记录 `Battery placement guard: intentional_release` 或 `placement_region`，
并在动作返回详情中附带原始夹爪指令、目标区域标志和释放阶段标志。
修改后需重启 Robot Brain 主程序，使其重新启动仿真子进程；VLA 服务无需因本次修正重启。
本次增加正常释放、撤离闭爪、目标区下降、真正滑落、重新抓起、手动掉落优先级和
COM 区域保护等回归场景；相关 75 项测试通过，记录见
`logs/battery_placement_guard_tests.log`。完整三轮业务测试仍需在重启后复测。

## 仿真与接口验证

无须 VLA 的短时检查：

```bash
python scripts/evaluation/evaluate_battery_pixelsac.py \
  --mode smoke --steps 3 --device cuda:0 --output-dir logs/pixelsac_smoke
```

它输出实际加载的 isaaclab/tasks 路径、14 个关节名及 `[1,57]` 状态规格，
并保存真实三路观测 `logs/pixelsac_smoke/vla_observation.npz`。

使用该观测验证真实 VLA：

```bash
python scripts/tools/test_battery_vla_service.py \
  --observation logs/pixelsac_smoke/vla_observation.npz --port 2000
```

该测试检查相同噪声的可复现性、不同噪声的影响、旧请求兼容和非法噪声拒绝。
它只请求推理，不执行机器人动作。

CPU 回归：

```bash
python -m unittest robot_brain_system.tests.test_pixelsac_integration -v
python -m unittest \
  robot_brain_system.tests.test_battery_autotest \
  robot_brain_system.tests.test_battery_scene_preparation \
  robot_brain_system.tests.test_battery_drop_release \
  robot_brain_system.tests.test_battery_drop_recovery \
  robot_brain_system.tests.test_recover_battery_home -v
```

独立、无重试的同条件评估：

```bash
python scripts/evaluation/evaluate_battery_pixelsac.py \
  --mode both --episodes 100 --seed 101 --alpha 0.25 --device cuda:0 --port 2000
```

每个条件使用相同逐轮种子，从开箱环境重置开始，每轮最多 30 秒仿真时间。
每步检查不含速度要求的稳定放置、闭爪远离电池和释放失败。
评估报告记录 alpha 和成功判据；当前判据不同于历史训练评估，成功率不可直接混比。
报告写入带时间戳的 `logs/pixelsac_evaluation/`。
若指定 `--output-dir`，不要复用含旧 episodes.jsonl 的目录。

历史 checkpoint 中没有训练 VLA 权重/统计的文件哈希，因此 manifest 中
`training_vla_identity_verified=false`。本次接入使用用户指定的 checkpoint-7000；
应以本机同条件评估为准，不把历史 60% 直接当成接入后的性能。
业务 `/autotest` 包含重试，其最终成功率应与首次成功率分别报告。
