# OmniHand PPO deployment adapter

本目录包含部署源码、11 份策略权重、A3 适配器、仿真资产和测试。
只需要 `omnihand_deploy/` 目录及对应的 Python 依赖。仓库根目录的旧部署 ZIP 和兼容包无需下载。
可在 MuJoCo 中连续执行技能，也可以离线核对网络或生成 shadow 目标。
仿真及离线命令不会向真机发令。[A3 主循环与现场接口](A3_INTEGRATION.md) 默认使用 shadow。
独立入口 `run_a3_omnihand` 管理 ROS、预热、10 ms 调度和规则交接。已启动的 A3 进程可直接调用
`A3ControlLoop.run(session)`。真机发令需现场绑定、标定、运动授权及底座检查。
本目录没有提供现场视觉识别器、O10 标定或实机规则轨迹，不能仅凭离线测试判定真机已验收。

```bash
python -X utf8 -m omnihand_deploy.run_a3_omnihand --edge 01-05-pm 05-01-mm --warmup-only
python -X utf8 -m omnihand_deploy.run_a3_omnihand --edge 01-05-pm 05-01-mm --example
python -X utf8 -m omnihand_deploy.a3_replay --edge 01-05-pm --example
python -X utf8 -m omnihand_deploy.a3_replay --edge 05-01-mm --example
```

## 快速复现实验

建议使用 Python 3.12。从仓库根目录运行以下命令。只需要离线推理或 A3 回放时，
可以跳过仿真依赖和 MuJoCo 相关命令。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r omnihand_deploy/requirements.txt
python -m unittest discover -s omnihand_deploy/tests
python -m pip install -r omnihand_deploy/requirements-sim2sim.txt
python -X utf8 -m omnihand_deploy.sim2sim
python -X utf8 -m omnihand_deploy.live_chain --profile two-policies --output run_pair
python -X utf8 -m omnihand_deploy.live_chain --profile mixed --output run_mixed
python -X utf8 -m omnihand_deploy.live_chain --profile registered --output run_registered
```

模型原文件共 149,174,664 字节，按原始字节分为 36 段，位于
`assets/sim2real/model/model.mjb.part000` 至 `model.mjb.part035`。
`sim2sim`、`live_chain` 和 `check_training` 首次运行时在该目录离线合并模型，
核对训练资产清单中的 SHA-256 后再启用。首次仿真需有写入权限及约 150 MB 可用空间。
也可提前执行 `python -m omnihand_deploy.sim_model`。A3 回放和单独 PPO 推理不会合并模型。
`assets/policies/` 中的 `.zip` 是 Stable-Baselines3 直接读取的权重文件，请保留原格式。

| 模式 | 初始打乱 | 连续动作与验收 |
|---|---|---|
| `two-policies` | B | 从 U 面的 01+ 出口开始，`01-01-pp` 翻面接 `01-05-pm` 转 B'，检查 54 个色块 |
| `mixed` | R2 | 原生 R'、`05-01-mp` 零残差翻面、`01-05-pm` 转 R'，检查还原 |
| `registered` | B2 D' R2 | 以上 R' R' 前缀后，按注册计划由原生控制器执行 D、B、B 及最后的 L 面换抓，检查还原 |

`live_chain.py` 只在初始时载入模型和入口状态。一个任务使用同一套物理状态、
控制器、目标和双手抓持状态。切换技能时只重置该衔接的局部计时、滤波和验收状态。
不同阶段的端口记录会写盘，后续动作不从文件回灌。实时目标根据当前工作面确定。
`live_bridge.py` 从已校验的训练源码中只加载推理所需定义，跳过训练启动和快照重置。
每 40 ms 决策一次，按 10 ms 更新控制并检查入口，物理步长 1 ms。
保留原生稳定、层对齐、色块、接触、规划和关节约束，入口连续稳定 100 ms 才能进入规则后段。
切换工作面时如果临时抓姿与转面起始姿态不同，先调整右腕，再让左手重新夹稳。
仿真中连续正转 R 面时，第二次动作使用 175° 的右腕再抓角，左手保持支撑。
该角度由包内工位实测选定，只用于仿真。入口及出口的 3° 容差保持不变。

输出目录必须是新路径。查看 `chain.json` 的 `state`、`solved`、`ppo_decisions` 和
逐阶段 `before/after` 状态摘要。相邻阶段的步数和摘要必须连续。
`result.json`、`events.json`、`trace.npz` 及端口快照用于回放诊断。
在运行目录内放置 `stop_requested.json` 可请求终止。失败时返回非零状态。
`live_verification.json` 汇总此次实际仿真结果。

### 自定义有符号序列

```bash
python -X utf8 -m omnihand_deploy.live_chain --skills 05+ 01- --output run_dual
python -X utf8 -m omnihand_deploy.live_chain --skills 05- 01- 05- --allow-pending --output run_experimental
```

`01` 表示整个魔方翻面，`05` 表示当前工作面转动四分之一圈。
首个 `01+` 表示从已完成的 U 面入口状态开始，首个 `05±` 表示从注册 R 面执行一次转动。
缺少独立的 `01-` 入口，只能经前序技能到达。自定义序列逐段验收，`passed`
表示指定动作完成，是否还原需另看 `solved`。现有策略没有覆盖任意打乱的求解规划。
未注册的衔接在物理运行前拒绝，已注册的衔接也需要逐次通过实测抓姿和接触检查。

### 11 条技能配置

`assets/skills.json` 保存发布清单，`assets/solver_edges.json` 保存对应的相对路径、
符号、滤波、幅度及验证状态。路径指向包内的 `assets/policies/`。加载前校验 SHA-256。
完整实验配置中的外部路径不参与运行。缺失的名义轨迹和快照没有补造。

| 类型 | 技能边 | 执行方式 |
|---|---|---|
| 单臂已训练 | `01-01-pp`、`01-05-pm` | 60→9，确定性 PPO |
| 双臂已训练 | `05-01-mm`、`05-01-pm` | 73→15，额外输入左臂七关节和上一次左腕六维修正，左腕输出经阻尼雅可比逆解 |
| 零残差 | `05-01-mp`、`05-01-pp`、`05-05-mm`、`05-05-pp` | 规则参考或原生换抓，控制时残差为零，单独检查网络前向 |
| 发布清单标为待验证 | `01-05-mm`、`01-05-mp`、`01-05-pp` | 60→9，连续仿真与 shadow 模式须显式指定 `--allow-pending` |

## A3 单臂 shadow 调用链

```text
A3 37D 状态 + 魔方/触觉适配器
  -> ObservationBuilder（60D）
  -> SB3 PPO deterministic=True（9D）
  -> ResidualActionProcessor（每次 PPO 决策滤波一次）
  -> PhaseTarget / RuleController 参考目标
  -> 右臂残差 + 强度参考
  -> A3 target / shadow executor
```

`PPOBridge` 默认接受 60→9。73→15 由仿真 `live_chain` 或启用双臂的 A3 适配器提供左腕运动学。
`PPOPolicy.inspect_checkpoint` 可以在未安装 SB3 时检查权重文件的输入输出维度。

## 60D 观测

`observation.py` 按以下槽位生成有限 `float32[60]`：

```text
0:7 q                         7:14 goal_arm-q
14:21 qvel*0.2                21:28 min(q-lo, hi-q)
28:32 pads/5                  32 dx/3, 33 dr/3
34 steps/horizon              35 retreat/25
36:39 nominal position/0.003  39:42 nominal rotation-vector/rad(3°)
42:45 nominal linear velocity/0.03
45:48 nominal angular velocity/0.15
48 speed_ratio/0.05           49 stable/100 clipped to 1
50 right_contact               51:60 previous filtered action
```

旋转差使用 `rotation_error_vector(reference, current)` 的
`log(reference.T @ current)`。`nominal_rotation` 用于将速度变换到参考系。
`measures()`、`nominal_error()` 以及 `speed_ratio/stable/retreat` 的公式已经按
外部 `policies/train.py` 对齐；没有同一 snapshot 和逐步记录时，只能证明公式和
形状，不能声称实机数值等价。

外部 `policies/train.py` 用 MuJoCo `mj_objectVelocity()` 返回的 6D 速度填入
`velocity[3:]` 到 42:45、`velocity[:3]` 到 45:48；本适配层按语义命名为
`cube_linear_velocity_mps` 和 `cube_angular_velocity_rps`，调用方负责完成这次
MuJoCo 数组到语义字段的重排。

触觉没有有效数据时，builder 强制使用 `pads=[0.5]*4`，所以 28:32 是
`0.1`，并把 `right_contact` 置为 `False`。即使调用者传入 `right_contact=True`，
`contact_valid=False` 也会保持无效。`tactile.py` 可读取 EgoDex O10
`TactileSensor` 的 `thumb/index` 区域，当前四维聚合定义为每个区域的最大点力；
这是接入接口，尚未证明与训练时 `run.contacts()` 的 reduction 完全相同。

## 9D 输出、三种规则分支和 37D 映射

普通 PPO bridge 的规则是：

```python
target[right_arm_indices] += 0.035 * applied_action[:7]
left_strength  = 2.0 + 0.45 * applied_action[7]
right_strength = 2.0 + 0.45 * applied_action[8]
```

每次都从本轮规则基础目标拷贝再加残差，不会在上一次叠加后的 target 上累加。
`rule_reference` 使用左强度 `4.0 + 0.45*a[7]`、右强度 `0.0`；`flip` 使用
参考文件中的 opening/weight 公式。特殊分支不套用普通分支的手部逻辑。

包内 `assets/sim2real/` 提供原生 Baseline、注册文件、MuJoCo 模型、快照、
后端和仿真标定。`reference_package.py` 可静态检查这些文件。
`omnihand_deploy.sim2sim` 以该目录为根解析注册和快照路径。
部署推理入口的案例由 `assets/solver_edges.json` 提供。

参考实现的精确执行链是：

```text
Bridge.step(action)
  -> applied_action = alpha * amplitude * raw + (1-alpha) * previous
  -> for stride // 10 chunks: phase_target(action)
  -> mission.advance(10)
  -> SolveMission.pressure() / ctx.advance(10)
  -> Baseline.advance() -> Controller.step(target)
  -> desired = clip(target[controller.actq], bounds)
  -> rate-limited command + tip-force Jacobian + arm bias
  -> data.ctrl = clip(command + motor_offset / kp)
  -> mujoco.mj_step()
```

因此 PPO 每次决策只产生 9D residual；以配置中的 `stride=40` 为例，一个决策
会重复四个 10-tick 的 `mission.advance(10)` 块。`data.ctrl` 由 Controller 在
每个物理 tick 中计算，不能由 9D 或 37D 数组直接代替。

`real_machine_deploy_reference.py` 是仓库内的硬件中立参考实现：

* `JointMapper` 读取 `controller.actj`、`controller.actq`、`armq/handq`、bounds，
  并将 MuJoCo 的 64D target 转为运行时 `Nactive` 个 active actuator；
* `PhaseTarget.update()` 实现 `rule_reference`、`flip`、普通准备三分支；
* `BaselineAdapter.advance_simulation(10)` 调用 `mission.advance(10)`；
* `deployment_loop()` 默认每 40 ms 推理和滤波一次，在四个 10 ms 控制周期中复用同一个
  残差，每次都按当前时间更新规则目标并检查入口。传入 `stride` 可改变决策间隔。

因此 9D residual 不是 `data.ctrl`。最终控制量在 `mission.advance()` 以及下游
`Controller.step()` 中产生。当前部署层已经根据外部源码记录了这条链，但不会
在缺少 registration/model/snapshot 时伪造一个可运行的 `data.ctrl`。

### 34 路执行器和腰部保持

包内模型顺序为左臂 0–6、右臂 7–13、左手 14–23、右手 24–33。
`action_adapter.py` 的 `_HAND_CHANNELS` 逐项对应两手的主动关节与 A3 通道。
`order_actuators(values, names)` 按名称重排，保留原单位，适用于核对快照
`command` 和 `ctrl_current`。后者含仿真补偿。规则基础位置取本轮规则目标。

已由上游转换为 A3 单位时，传入 14 路手臂弧度和 20 路手部 SDK 目标（0–4095）。
首帧通过 `waist` 提供启动时实测的 roll、pitch、yaw（rad）。同一个 bridge
后续始终保持该目标，`reset()` 仅重置残差。跨技能创建新实例时传入同一份启动腰姿。
原有 37D 输入可直接使用，首帧省略 `waist` 时采用其最后三维。

```python
from omnihand_deploy.bridge import PPOBridge

bridge = PPOBridge("01-05-pm")
proposal = bridge.propose(inputs, reference_34_sdk, waist=robot_state.waist)
```

仿真关节角输入可用 `PPOBridge(edge, hand_to_sdk=converter)`，
调用 `propose` 时附加 `actuator_names=mapper.names`。转换函数接收排好序的
20 路手部角度，返回对应的 20 路 SDK 目标，使用设备侧已有的方向、零位和比例。
手臂按已对齐的弧度传入。指定模型手部名称时，缺少转换函数会报错。

## 技能状态机和安全

`TaskFSM()`、`PPOBridge` 和仿真快照检查共用 `assets/solver_edges.json` 的
`cases` 和 `verification_checkpoint`。显式指定旧配置时仍支持 `bridges/checkpoint`。
判断翻面看 `case["edge"]` 的目标技能。规则参考边也要检查右手释放。

| 技能边 | 入口条件 |
|---|---|
| 目标为 `01` 的全部衔接 | 右侧无魔方接触，右腕沿初始腕部远离魔方的方向退出至少 20 mm |
| 目标为 `05` 的全部衔接 | 右拇指和食指的接触力分别至少 0.5 N，右臂七关节误差的二范数不超过 0.12 rad |

共同条件为有效触觉、左拇指和食指各至少 0.5 N、魔方位置误差不超过 3 mm、
角度误差不超过 3°、速度比不超过 0.05、魔方排列与预期一致。未知排列重置计时，
已知排列错误进入故障。触觉占位、重复时间戳或漏采样都不能累积为连续稳定。

基座每完成 10 ms 控制就调用一次
`bridge.fsm.update_entry(inputs, grid_matches=matches, plan=planner)`。传入当拍的
`ObservationInputs`，包括毫秒时间戳 `steps` 和未归一化的触觉读数。视觉无法解码时
传 `matches=None`。连续稳定 100 ms 后才调用无参数的 `planner`，成功返回有效的
`N×7` 单臂路径，可重试的规划失败返回 `None`，相邻规划至少间隔 200 ms。
成功路径保存在 `bridge.fsm.window.last_plan`。每次衔接开始调用 `bridge.reset()`。
单独调用 `propose()` 只生成动作候选，无法替代 10 ms 反馈。

规划通过时 `bridge_pass` 为真。基座执行规则后段并验证双手稳定、目标排列、层对齐
和翻面目标后，调用 `record_full_skill`，传入 `tail_pass`、`planning_pass`、`cube_valid`、
`layer_aligned`、`contact_valid`、`right_contact` 和四路 `pads`。只有后段也通过才会
设置 `full_skill_pass`。翻面入口右手已松开，后段完成时右手必须已经重新抓稳。

`SingleStepExecutor` 只接受一条新鲜反馈并返回一个 shadow target；拒绝过期反馈，
不会调用 publish。没有把现有 A3 Executor 的完整 `50x37` chunk 当成 PPO 的
逐决策循环。

## 运行和验证

将完整的 `omnihand_deploy/` 目录放到基座程序可导入的位置，从它的上一级目录运行。
权重、衔接配置和前向样例都随 `omnihand_deploy/assets/` 迁移。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r omnihand_deploy/requirements.txt
python -m omnihand_deploy.serve_omnihand_ppo --edge 01-05-pm --recorded
python -m omnihand_deploy.serve_omnihand_ppo --edge 01-05-pm --mode shadow < input.jsonl
```

`--recorded` 可核对全部 11 份权重的网络前向。`01-05-pm` 与 `05-01-mp` 使用快照样例，
其余使用构造输入。零残差边的原始网络输出仅用于核对，实际执行时使用零残差。
普通模式逐行接收 JSON，字段为 `observation`（`ObservationInputs` 的字段）
和 `reference_target`（A3 单位的 34D 或 37D 规则目标）。34D 首帧需要
`waist` 三维实测值。可用 `actuator_names` 声明 34 路 A3 通道的实际排列。
新衔接的首行
可设置 `"reset": true`。候选位置和左右手抓持强度分别在 `target` 和
`strength` 中。候选位置的手部槽保留规则基础位置。

### 只计算候选目标的底层接口

若使用 `A3SingleStepExecutor`，以下反馈、推理、限步和发布已在 `step()` 中组合，
不要再次发令或重复更新滤波器、入口计时。下面仅供直接调用 `PPOBridge` 时参考。

基座调用 `from omnihand_deploy.bridge import PPOBridge`，按技能边创建实例。
每次衔接开始时调用 `reset()`，每个策略决策调用
`propose(observation_inputs, reference_target)`。实例维护滤波历史。
基座提供当前阶段的基础轨迹，并从实际阶段时间换算观测的 `steps`
（训练中每 tick 为 1 ms）。基座负责反馈采集、时间同步、命令约束、MDU 柔顺
和 SDK 发布。PPO 模块通过数据入参和候选结果与基座对接。

基座是控制循环的所有者。ADU 上的基座采集关节反馈，并按时间戳读取视觉和触觉，
再用这组反馈更新规则目标并调用 `propose()`。基座核对 MDU 柔顺状态、新鲜度和
关节约束后，由它的硬件发布器统一发布。下一轮仍由基座读取反馈。
如果 PPO 服务运行在另一台机器，ADU 基座维持同样的职责，远端只计算候选目标。

真实魔方和触觉数据、规则目标、手部单位换算和抓持强度下发需要按目标机器接入。
PPO 使用 `o10_training_sample()` 对齐训练的四个 pad。基座提供每个区域
经标定并归属到魔方的法向力（N）和独立的右侧魔方接触标志。适配器按 pad
累加非负法向力，`ObservationBuilder` 继续执行原来的 `pads / 5`。
缺少标定回调或接触标志时，样本标为 `contact_valid=False`。
基座可用 `propose(observation_inputs, reference_target, tactile_sample=sample)`
直接传入样本。样本覆盖本轮输入原有的 pad 和接触字段。
旧的最大点力转换可以继续用于诊断显示。

### 包内 MuJoCo 验证

安装基础推理依赖后，可选装仿真依赖。第一条运行命令验证原生 Baseline 初始化、
模型维度、11 条技能配置和三个去重后的快照。第二条运行命令执行完整规则回放，
并把逐阶段结果、轨迹和端口快照写入指定的新目录。

```bash
python -m pip install -r omnihand_deploy/requirements-sim2sim.txt
python -m omnihand_deploy.sim2sim
python -m omnihand_deploy.sim2sim --output ./omnihand_sim2sim_run
```

请用上面的模块入口运行。它扩展了原生 Baseline 的翻面和连续转面规划。
直接运行冻结的 `assets/sim2real/baseline/baseline.py` 不会应用这些修正。
原始模型、初始状态、物理步数上限、碰撞和关节检查保持原样。
`carry.py` 使用倾斜工位的坐标系，在左手支撑时对整段路径检查逆解和碰撞。
本例的四分之一翻面采用约 84° 的行程参考，允许带横向偏移的弧线避开躯干。
这些轨迹参数针对包内工位。时序参数来自原 `solver_v2.json` 的
`fast01_parameters`，复制在 `assets/fast01_parameters.json` 内。
连续正向转同一面时先恢复右腕的 180° 起始抓姿。

以下命令分别做快速回归和三个具备名义快照的单臂技能的训练端动态核对。动态核对按原训练代码的
名义快照重置，逐次比较 60D 观测、滤波后的 9D 动作、稳定计时和入口结果，
由训练端执行规则后段。`01-01-pp` 和 `01-05-pm` 共用原始求解配置指定的
`01_01_exit.npz`。这里三条边独立验证。上面的 `sim2sim --output` 只运行规则控制，连续 PPO 使用 `live_chain`。
本次仿真结果在 `verification.json`，其中 `rule_replay` 记录连续回放，
`training_reference_checks` 记录三条边的独立核对。该文件仅供复核，运行时不读取。

```bash
python -m unittest discover -s omnihand_deploy/tests
python -X utf8 -m omnihand_deploy.check_training --edge 05-01-mp
python -X utf8 -m omnihand_deploy.check_training --edge 01-05-pm
python -X utf8 -m omnihand_deploy.check_training --edge 01-01-pp
```
