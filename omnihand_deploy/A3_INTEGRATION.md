# A3 主循环、状态读取与单步执行

本目录只需 `omnihand_deploy`。旧代码使用 `omnihand_runtime` 时将兼容包放在同一级。
部署时无需 A3 工程、`a3.zip`、OpenPI 源码、PI0.5 服务或外部训练目录。
`_a3/` 收入原包的状态采集、ROS 消息构造、限幅、侧别锁定、MDU RPC 和重力补偿监控。
`_a3/executor.py` 仅保留原执行器的三个函数。模型关节限位和速度上限按名称从包内
`assets/sim2real/backend/build/manifest.json` 读取。权重从 `assets/policies/` 加载。

## 主循环入口

从 `omnihand_deploy/` 的上一级运行。前两条命令不连接 ROS，第三条需要 ADU 上的 ROS 2 环境。

```bash
python -X utf8 -m omnihand_deploy.run_a3_omnihand --edge 01-05-pm 05-01-mm --warmup-only
python -X utf8 -m omnihand_deploy.run_a3_omnihand --edge 01-05-pm 05-01-mm --example
python -X utf8 -m omnihand_deploy.run_a3_omnihand --edge 01-05-pm --check-feedback
```

* `--warmup-only` 校验有符号技能序列、权重哈希及网络输出。使用包内前向样例对照真实权重，每条边只预热一次。零残差边也核对权重，执行时保持零残差。3 条待验证边禁止进入主循环。
* `--example` 使用真实权重、虚拟时钟、合成反馈和模拟规划。示例两段共 46 拍，实际 PPO 决策 6 次，`published=0`。这里只验证控制流程，示例中的色块变化、雅可比和抓握信号不能用作真机标定。
* 给 `--example` 追加 `--timed` 可用本机高精度时钟实测合成反馈的采样间隔。输出的 `interval_ms` 仅代表当前主机的一次测试，不包括 ROS、相机或实机驱动时延。真机继续使用 ADU 的统一单调时钟，若其分辨率达到或超过 10 ms，主循环会拒绝开始。
* `--check-feedback` 预热后只读一组 A3 的 37 维位置、14 维臂速和三组接收时间。没有动作发布器，不访问 MDU，不需要魔方感知模块。

### 接入已启动的底座

当原 A3 进程已有节点、命令发布器和 MDU 监控时，使用下面的 Python 调用方式。
在底座接管运动之前构造 `loop` 完成预热。底座完成准备动作后，把最后一条有效指令传入 `current`。
运行期间关闭原 PI 的动作执行循环，整个任务只有一处发令。下面的例子默认 shadow。

```python
from omnihand_deploy import A3ControlLoop, A3SingleStepExecutor, SafetyPolicy

loop = A3ControlLoop(["01-05-pm", "05-01-mm"], site)
session = A3SingleStepExecutor(
    node, loop.first_bridge, args=args, current=current_command, candidate=candidate,
    lower_lock=lower_lock, side_scope=side_scope, stop_requested=host_stop_requested,
    strength_to_hand=site.strength_to_hand, plan=site.plan, safety=SafetyPolicy(),
)
report = loop.run(session)
```

这里的 `site` 是下表定义的 `A3Site`。宿主已有的 `args` 仍需包含原 A3 限步参数和控制频率。
若宿主只接受 PI 的 WebSocket 请求和 `50×37` 动作块，需在启动层选择独立入口。不能同时运行两个执行器。

### 独立运行和现场绑定

独立 CLI 在本包内加载 `--site` 指定的模块。例如在现场提供 `omnihand_deploy/robot_site.py`，
由 `create_site()` 返回 `A3Site`。文件名是示例，仓库中没有该设备的标定或私有驱动。
工厂只组装回调，在 `start` 内绑定本次节点。现场有可用的 `controller` 对象时，可按下列方式组装。

```python
from .a3_loop import A3Site

def create_site():
    return A3Site(
        start=controller.start, frame=controller.frame, plan=controller.plan,
        prefix=controller.prefix, tail=controller.tail,
        strength_to_hand=controller.strength_to_hand,
        stop_requested=controller.stop_requested, finish=controller.finish,
    )
```

| 现场回调 | 约定 |
|---|---|
| `start(node, candidate, current, edges)` | 在计时开始前检查接管姿态、模板腰高、下肢锁、感知及规则准备状态。只有明确返回 `True` 才能继续。不得自动驶向模板姿态 |
| `frame(edge, ms, robot)` | 用同拍反馈返回下文定义的 `A3TaskFrame`，包括本拍规则参考、目标、魔方、触觉及时间戳。转面边必须给出当前实际 `working_face`，双臂边需要实测左腕雅可比 |
| `plan()` | 基于最近一帧返回经过现场检查的有限 `N×7` 路径，至少两点。可恢复的规划失败返回 `None`，主循环至少间隔 200 ms 再试 |
| `prefix(edge, ms, robot)` | 可选。逐拍返回 `RuleCommand(frame, StrengthReference(left, right))`，结束时返回 `None`。已在入口抓姿时可省略 |
| `tail(edge, ms, robot, plan)` | 根据只读路径和当前反馈逐拍返回 `RuleCommand`。转面用右臂，翻面用左臂。按实机控制器完成动作、重抓和稳定，不能把 7 维路径直接发给 A3 |
| 后段完成后继续调用 `tail` | 返回 `ExitSample(frame, alignment_deg, target_reached)`。提供实测层偏角、目标到达判定、独立的预期出口排列和目标位姿。验证期间保持最后一次限幅后的指令，禁止恢复轨迹发令 |
| `strength_to_hand(strength, base_hand_sdk, robot)` | 用实机标定把左右抓持强度和基础手位转换成 20 个 SDK 位置。仿真手部角度输入还需提供 `hand_to_sdk` |
| `stop_requested()` | 预检和运行中都可能调用。停止或急停时返回 `True`。现场应保留独立的硬件安全机制 |
| `finish(current, error)` | 控制循环退出后、关闭 ROS 会话前调用，接收最后一条完整指令与异常，正常结束时异常为 `None`。由现场底座执行故障保持或正常交接，不能自动复位 |

现场模块准备好后，先在独立 ADU 进程以 shadow 接入，确认没有其他控制程序争用底座。

```bash
python -X utf8 -m omnihand_deploy.run_a3_omnihand --edge 01-05-pm --site robot_site --mode shadow
```

真机模式要求同时提供 `--mode real`、`--allow-real-motion`、`--confirm-token`（原 A3 授权值）、
`--init-pose-file`（经核准的 A3 模板，可用 `--init-pose-id` 选择）和 `--control-rate`（原 A3 限步所用频率）。
独立 CLI 使用包内 `A3Settings` 默认值，包括双侧活动、下肢锁和默认 MDU 地址。现场限幅、侧别或 MDU 地址不同，
应通过 `run_a3_omnihand.run_ros` 显式传入匹配的 `A3Settings`。`--max-actions` 限制整个任务的发布次数，
0 表示不设总次数上限。指定 `--stop-file` 后，检测到该文件就终止。真机执行只读核查 MDU 已启用重力补偿。

### 时序和验收

* 主循环使用 ADU 单调时钟，每 10 ms 读取反馈，PPO 每 40 ms 更新一次。各阶段从 `steps=0` 开始，
  按传入的 `ms` 递增 10，阶段内保持固定 `horizon`。后段和出口验证共用同一时钟与时限。
  规则和传感器回调应读取已经准备好的结果。阻塞的规划或推理一旦返回超时就锁停，禁止补发过期动作。
  该检查无法中断尚未返回的外部函数，需现场验证最坏耗时和下层超时保护。
* 入口连续稳定 100 ms 且规划通过后，交接拍停止发布 PPO。后段和 PPO 共用同一个受限发布通道。
  独立真机入口在 `start` 成功后重新取反馈，若接管姿态偏差超过原 A3 单步限幅则拒绝启动。随后再次检查 ROS 冲突及外部消费者，才创建发布器。
* 转面后段若转层暂时无法解码，可在 `RuleCommand(..., turn_angle_deg=实测角度)` 提供当前工作面从起点转过的角度，面朝观察者时顺时针为正。仅在方向正确、实际工作面一致且转动进度严格介于 3° 和 87° 时允许 `cube.cube_grid=None`。此时必须保持有效位姿、时限、视觉与触觉反馈，并给出入口或目标的 `expected_grid`。不得用规划角度代替实测角度。其余阶段仍需正常解码。
* 出口要求在 1 s 内连续稳定 100 ms。检查双手各两个接触垫、右手接触、速度、目标排列、层偏角和动作完成判定。
  翻面另验目标位姿 3 mm 和 3°，排列保持不变。转面由包内 `quarter_grid` 按入口实测排列、`working_face` 和该边的 `next_sign` 独立算出目标。现场预期和实测出口都须与其一致。
  真机的臂反馈、视觉和触觉时间均需覆盖稳定窗口。下一段保留最后命令、腰姿、锁定、累计发布数和已验证排列。
* 错误或中断会锁停并交给 `finish`。主循环不直接执行急停硬件动作，也不自行恢复控制。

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
| `actuator_names` | 34D 可指定真实通道排列。配置了 `hand_to_sdk` 时必须显式给出 34 路名称。20 路仿真手部关节名调用换算，20 路 A3 手部名称直接使用 SDK 值，不能混用 |
| `working_face` | 目标为 05 的主循环在桥接阶段要求实际工作面，取 `U/R/F/D/L/B` 之一。测量转动角时保持同一工作面，禁止用训练样例的历史工位代替 |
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

## 仅使用单步接口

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
