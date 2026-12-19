# A3 状态读取与单步执行

本目录只需 `omnihand_deploy`。旧代码使用 `omnihand_runtime` 时将兼容包放在同一级。
部署时无需 A3 工程、`a3.zip`、OpenPI 源码、PI0.5 服务或外部训练目录。
`_a3/` 收入原包的状态采集、ROS 消息构造、限幅、侧别锁定、MDU RPC 和重力补偿监控。
`_a3/executor.py` 仅保留原执行器的三个函数。模型关节限位和速度上限按名称从包内
`assets/sim2real/backend/build/manifest.json` 读取。权重从 `assets/policies/` 加载。

## 离线运行

按 [README](README.md) 安装 Python 推理依赖。下面的命令仅用合成的 A3 输入核对接口，
不需要 ROS、相机、网络或 MuJoCo 运行库。每次输出五行 JSON，分别对应 0、10、20、30 和 40 ms。
第一行和第五行进行策略决策，中间三行保持上一次滤波结果，并将它应用于当拍规则目标。
双臂示例中的雅可比只用于检查维度。

```bash
python -X utf8 -m omnihand_deploy.a3_replay --edge 01-05-pm --example
python -X utf8 -m omnihand_deploy.a3_replay --edge 05-01-mm --example
python -X utf8 -m unittest discover -s omnihand_deploy/tests
```

用 `python -X utf8 -m omnihand_deploy.a3_replay --edge 01-05-pm < samples.jsonl` 可回放采集记录。
每行提供 `now_ns`、`stamps_ns`（双臂、双手、腰部的三个单调时钟接收时间，单位 ns）、
`qpose`（37）、`arm_velocity`（14）和 `task`（下文的 A3TaskFrame 字段）。
可用 `python -c "import json; from omnihand_deploy.a3_replay import example; print(json.dumps(next(example())))"` 查看一行。
`proposal.target` 是未限步的策略候选，`bounded_target` 才是模拟执行命令。

## 输入契约

| 数据 | 读取或计算方式 |
|---|---|
| 37D 位置 | 原 A3 的 `_measured_snapshot()` 一次加锁返回。左臂 0–6，右臂 7–13，左手 14–23，右手 24–33，腰部 34–36 |
| 14D 臂速 | 同次读取，单位 rad/s。右臂 7–13 按训练方式乘 0.2。缺失速度立即失败 |
| `reference_target` | 当拍绝对规则目标，A3 顺序的 34D 或 37D，双臂 rad、手部 SDK 位置 0–4095。腰部锁定在会话初始指令，未提供指令的 shadow 使用首次实测值 |
| `actuator_names` | 34D 可指定真实通道排列。使用仿真手部关节名时须给 PPOBridge 提供 `hand_to_sdk` |
| `goal_arm` | 当前衔接的右臂 7D 名义目标，用于目标误差。不可用已加 PPO 残差的命令代替 |
| `cube`、`nominal`、`start` | 当前、名义、衔接起始的 CubeState。若未指定起始值则与名义值相同。位置 m，旋转为同坐标系下的 3×3 正交矩阵，速度为世界系 m/s、rad/s。当前状态需给出 `cube_grid`、`timestamp_ns` |
| `tactile` | 由 `o10_training_sample` 生成的四路魔方接触力及独立右手接触标志。附 `tactile_timestamp_ns`。离线缺失时使用占位且不能过门 |
| `steps`、`horizon` | 本技能经过时间与截止时间，单位 ms。调用方以 10 ms 调度，连续两次相差 10。调度由 ADU 负责，模块不自行启动定时发令 |
| `retreat_mm` | 右腕沿起始外退方向的有符号位移。转面填 0，翻面由真实腕部运动学给出 |
| `speed_ratio` | 适配器按 14 路臂速计算最大比例，调用方可补充手指等额外关节的最大速度比例，取两者最大值 |
| `expected_grid` | 预期魔方 54 色块，顺序同训练端。真机必须与当拍解码一致 |
| `left_wrist_jacobian` | 双臂策略需要左腕 6×7 几何雅可比，前三行为线速度，后三行为角速度，与魔方世界系一致。额外观测为左臂实测七关节及上次六维滤波结果 |

所有实时接收时间使用同一 ADU 的单调时钟。不要将相机硬件时钟或 Unix 时间戳直接传入。
可用 `A3StateAdapter().read(node)` 只读反馈，通过 `reader.inputs(sample, frame)` 构建
`ObservationInputs`。完整 60D 或 73D 向量在执行结果的 `proposal.observation`，包含策略历史。

## 与已启动的 A3 底座对接

以下为 Python 接口示例，变量由基座提供。默认使用 shadow。原有 A3 文件无需修改。
如果当前进程创建了 A3 节点和 MDU 监控，复用它们，避免再次创建发布器。
`current_command` 是底座最后成功下发的 Pose。按衔接创建实例，每个控制周期只调用一次 `step`。

```python
from omnihand_deploy import A3SingleStepExecutor, A3TaskFrame
from omnihand_deploy.bridge import PPOBridge

bridge = PPOBridge("01-05-pm", enable_bimanual=True)
session = A3SingleStepExecutor(
    node, bridge, args=args, current=current_command, candidate=candidate,
    lower_lock=lower_lock, side_scope=side_scope, stop_requested=stop_requested,
    plan=plan_next_skill,
)

def one_tick():
    result = session.step(build_frame)
    if result.bridge_pass:
        return bridge.fsm.window.last_plan
    return result.command
```

`build_frame(robot)` 接受当前 RobotState，返回 A3TaskFrame。也可直接传当拍 A3TaskFrame。
`plan_next_skill()` 返回有限的 N×7 路径或 None。入口连续稳定 100 ms 且规划通过后，此拍不再发布 PPO 命令。
调用方接管规则后段并验证技能出口。超时、错误排列、非有限状态、重复臂反馈、反馈过期或停止信号会锁停本次会话。
停止后不自动重试，也不自动复位。由底座执行原有故障保持和停机流程。

## 仅运行 OmniHand 的 ADU

可使用包内 `A3Settings` 和 `open_a3_session`，不依赖原 executor 参数解析器。
ADU 仍需系统 ROS 2、rclpy、sensor_msgs、joint_msgs、ros2_plugin_proto 和 Pillow。
调用方管理 rclpy 初始化和退出，开启胸部相机时还需现场对应的驱动和解码依赖。
下面示例只订阅反馈，无命令发布器，不访问 MDU。

```python
from omnihand_deploy import A3Settings, open_a3_session
from omnihand_deploy.bridge import PPOBridge

bridge = PPOBridge("01-05-pm")
with open_a3_session(A3Settings(), bridge) as session:
    feedback = session.reader.read(session.node)
    print(feedback.robot.qpose, feedback.robot.arm_velocity)
```

真机执行路径只有在显式选择 real、允许运动并通过原 A3 确认和预检时才可进入。
此路径要求提供实际 A3 控制频率、活动侧、刚度阻尼与手部模板、腰高、下肢锁定配置、
有效规划器及经过实机标定的 `strength_to_hand(strength, base_hand_sdk, robot)`，
其返回值为 20 个 SDK 位置。不能把抓力数值直接写入位置或 effort。
如需读取已有 A3 初始化文件，可用包内 `omnihand_deploy._a3.core.load_init_pose_config(path).select(pose_id)`。
独立会话使用原 A3 进程锁，复核发布冲突和消费者，只读核验 MDU 已启用重力补偿并启动监控。
不会自动开启 MDU、移动到初始位或执行复位。接管前必须由基座完成已验证的准备动作和停机安排。
三个待验证策略禁止进入真机路径。

发布前再次检查反馈、停止与 MDU 状态，沿用 `hold_state → bounded_action → hold_pose → publish_hold_once`。
步长上限按 A3 已配置频率和当拍间隔收紧。一次只发布一条受限目标，保留原手臂模板、
手部速度与 effort 模板、腰高和下肢锁定。现场需另行验证调度时延、视觉触觉同步、手部标定与实际机器人响应。
本包的离线通过结果不代表已完成物理机器人验收。
