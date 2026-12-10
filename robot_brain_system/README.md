### 电池任务自动测试

启动现有 Robot Brain System，并加载电池任务环境及 GO1/VLA 服务后，在系统控制台运行：

```text
/autotest open_battery_box 10    # 独立测试开电池箱 10 轮
/autotest assemble_battery 10    # 独立测试抓取电池 10 轮（沿用现有抓取并放置技能）
/autotest battery_full_task 10   # 完整流程 10 轮：开箱 → 机械臂物理回位 → 抓取电池
/stop_autotest                  # 停止当前测试并保存已执行的结果
```

以上是 `/autotest` 的测试名称，无需新增仿真环境。
完整流程每轮提交自然语言命令「请打开工具箱，抓取里面的电池并放到目标位置。」，
与手动输入共用 `execute_task → Brain 规划 → 主循环调度 → 技能执行/回位/重试` 链路。
测试线程仅提交任务、等待结果及汇总统计，不单独初始化、轮询或切换技能。
首轮完整流程使用当前场景；正常完成后沿用手动流程自带的场景重置，再提交下一轮。
失败耗尽重试后，下一轮调用现有普通环境重置。独立测试也通过自然语言提交单技能任务，
启动前用普通重置准备闭箱（开箱测试）或开箱（抓取测试）状态。
不再调用自动测试专用场景快照恢复，不额外推进预热控制步，也不检查全场景速度稳定门槛。
完整流程开箱成功后保留箱盖和电池状态，复用现有物理回位功能，再执行抓取。
独立开箱成功后同样完成手动链路的物理回位，再结束该轮，不执行抓取。
开箱最终失败时不执行抓取；抓取重试不会重新执行开箱技能。

每个技能首次执行后最多重试 **3 次**，即最多执行 **4 次**。
第 4 次执行成功仍算成功；第 4 次仍失败则该轮记为 `FAILED`。
启动前校验规划中的目标技能及顺序；技能成功必须由执行器收到服务端 `success_item` 确认。
完整流程必须依次确认开箱和抓取放置成功且任务正常结束；仅回到 `IDLE` 或 Brain 判断成功不计成功。
技能返回超时、等待执行超时和电池掉落都视为失败尝试，并共用该技能的 3 次重试额度。
自动测试与手动执行使用相同的物理回位技能：先机械臂回位并等待到位，再由回位技能张爪。
开箱成功后的技能切换、开箱及抓取失败/超时回位均直接复用该流程，不额外插入回位前释放确认。
开箱失败或超时后先物理回位，再仅恢复箱子初始位置及闭合箱盖，刷新相机后重试，
不执行完整场景重置。
箱子恢复使用仿真服务启动预热后保存的实际根世界位置和朝向，不使用资产生成坐标，
不重复叠加环境原点。该基准仅采集一次，开箱失败重试时恢复到此基准。
抓取失败或超时后仅物理回位，保留电池位置和箱盖状态，再重新预测并抓取。
电池掉落后停止旧动作预测，保持机械臂当前位置并张开夹爪，不重置电池；等待电池稳定后重新预测抓取。
自然掉落条件为：已观察到抓持及相对起点抬升 4 cm 后，电池到夹爪参考点的最小距离
≥ 8 cm，且相对本次记录的最高点下降 ≥ 3 cm，同时满足一次检测即确认。正常放置成功不算掉落。
机械臂回位或环境准备出错记为 `ERROR` 并结束测试，用户停止记为 `INTERRUPTED`，不消耗重试额度。

控制台显示实时统计，结束后沿用现有报告弹窗和日志目录中的
`autotest_<测试名称>_<时间>.json` 文件。报告字段：

| 字段 | 含义 |
| --- | --- |
| `requested_total` / `total` | 计划轮数 / 实际开始的轮数（包含中断或出错的轮次） |
| `success` / `failed` / `error` / `interrupted` | 重试后成功、耗尽重试后失败、流程错误、用户中断轮数 |
| `first_attempt_success` | 全部目标技能均首次执行成功的轮数 |
| `retry_count` | 实际启动的失败重试总次数，不包括首次执行 |
| `skills.<技能名>.retry_count` | 该技能累计重试次数，完整流程分别统计开箱和抓取 |
| `skills.<技能名>.failure_count` / `timeout_count` | 该技能失败尝试次数（含最终失败）/ 其中超时次数 |
| `skills.<技能名>.first_attempt_success` | 该技能首次执行成功次数 |
| `results` | 每轮结果及各技能的每次尝试明细 |

等待超时使用 `conf/config.yaml` 的 `test_scenes.scene_timeouts`：
`open_battery_box` 默认 300 秒，`assemble_battery` 默认 120 秒，
`recover_battery_home` 默认 300 秒。测试的重试上限固定为 3，独立于普通任务的重试配置。
现有 `/autotest all` 仍按原配置运行基础场景。

不启动仿真的逻辑回归测试（使用已安装项目依赖的 Python 环境）：

```bash
python -m unittest robot_brain_system.tests.test_battery_autotest \
  robot_brain_system.tests.test_battery_scene_preparation \
  robot_brain_system.tests.test_battery_drop_release -v
```

### system 状态机流程图
```
IDLE
  │
  │ execute_task()
  ▼
THINKING ────────► ERROR
  │
  │ plan success
  ▼
EXECUTING ◄───────────────────────────────────────┐
  │                                               │
  ├── skill_running: 监控、执行                    │
  │                                               │
  ├── skill_ended: _manage_skill_lifecycle        │
  │     │                                         │
  │     ├── has_pending_skills: _start_next_skill │
  │     │     │                                   │
  │     │     └── success ────────────────────────┘
  │     │
  │     └── no_pending_skills: → IDLE
  │
  └── human_feedback:
        ├── store feedback
        └── terminate_skill(INTERRUPTED)
              │
              └── skill_ended: → replan with feedback
```
