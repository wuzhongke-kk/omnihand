# OmniHand 基础 PPO 真机输入与输出接口

适用于 `signed_bridge_sparse_long_r2` 的 **60 维输入、9 维输出**检查点。索引从 0 开始。双臂扩展策略使用独立的 73 维输入、15 维输出接口。本文给出仿真策略的原始约定及硬件适配方法。当前资产验证覆盖离线模型和策略前向，目标机器的轴映射、传感器和指令接口仍需实测。

## 60 维输入

拼接后整体转换为 `float32[60]`。表内是原代码的缩放，构造时沿用原顺序和公式。代码只对阶段进度和稳定进度做表内的上限截断。

`p, R` 为当前魔方根体在公共坐标系的位置和旋转，`p0, R0` 为本次衔接开始时的魔方姿态，`p_ref, R_ref` 为名义参考姿态。矩阵 `R` 从魔方局部坐标系转到公共坐标系。`v, ω` 为公共坐标系下魔方根体线速度、角速度。`w,w0` 为当前和起始右腕位置，`n_out = normalize(w0 − p0)`。`rotvec` 使用轴角旋转向量，分量单位为 rad。

| 索引 | 观测量 | 按代码归一化 | 数据来源 |
|---:|---|---|---|
| 0 | 右臂 shoulder_pitch 位置 | `q[shoulder_pitch]`，rad | 真机编码器。离线用快照 `qpos64` |
| 1 | 右臂 shoulder_roll 位置 | `q[shoulder_roll]`，rad | 真机编码器。离线用快照 `qpos64` |
| 2 | 右臂 shoulder_yaw 位置 | `q[shoulder_yaw]`，rad | 真机编码器。离线用快照 `qpos64` |
| 3 | 右臂 elbow 位置 | `q[elbow]`，rad | 真机编码器。离线用快照 `qpos64` |
| 4 | 右臂 wrist_roll 位置 | `q[wrist_roll]`，rad | 真机编码器。离线用快照 `qpos64` |
| 5 | 右臂 wrist_pitch 位置 | `q[wrist_pitch]`，rad | 真机编码器。离线用快照 `qpos64` |
| 6 | 右臂 wrist_yaw 位置 | `q[wrist_yaw]`，rad | 真机编码器。离线用快照 `qpos64` |
| 7 | 右臂 shoulder_pitch 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 8 | 右臂 shoulder_roll 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 9 | 右臂 shoulder_yaw 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 10 | 右臂 elbow 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 11 | 右臂 wrist_roll 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 12 | 右臂 wrist_pitch 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 13 | 右臂 wrist_yaw 目标误差 | `q_goal − q`，rad | 参考目标可来自目标快照或实时规划。实际值来自编码器 |
| 14 | 右臂 shoulder_pitch 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 15 | 右臂 shoulder_roll 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 16 | 右臂 shoulder_yaw 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 17 | 右臂 elbow 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 18 | 右臂 wrist_roll 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 19 | 右臂 wrist_pitch 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 20 | 右臂 wrist_yaw 速度 | `0.2 × dq`，原始 rad/s | 真机速度反馈或带时间戳的位置估计。离线用快照 `qvel64` |
| 21 | 右臂 shoulder_pitch 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 22 | 右臂 shoulder_roll 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 23 | 右臂 shoulder_yaw 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 24 | 右臂 elbow 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 25 | 右臂 wrist_roll 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 26 | 右臂 wrist_pitch 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 27 | 右臂 wrist_yaw 最近限位余量 | `min(q − lo, hi − q)`，rad，可为负 | 策略模型限位与当前编码器位置。另设经真机验证的执行限位 |
| 28 | 左拇指法向力 | `F_L_thumb / 5`，原始 N | 实时指垫法向力或经过标定的估计。标定文件只有接触位置可做几何参考 |
| 29 | 左食指法向力 | `F_L_index / 5`，原始 N | 实时指垫法向力或经过标定的估计。标定文件只有接触位置可做几何参考 |
| 30 | 右拇指法向力 | `F_R_thumb / 5`，原始 N | 实时指垫法向力或经过标定的估计。标定文件只有接触位置可做几何参考 |
| 31 | 右食指法向力 | `F_R_index / 5`，原始 N | 实时指垫法向力或经过标定的估计。标定文件只有接触位置可做几何参考 |
| 32 | 魔方相对衔接起点位移量 | `norm(p − p0) / 0.003`，原始 m | 实时魔方位姿，开始衔接时记录起点 |
| 33 | 魔方相对衔接起点转角 | `angle(R × R0ᵀ) / radians(3)` | 实时魔方姿态，开始衔接时记录起点 |
| 34 | 衔接阶段进度 | `min(ticks / horizon, 1)` | 执行器上层的阶段计时器和当前衔接配置 |
| 35 | 右腕沿撤离方向位移 | 翻转衔接 `dot(w − w0, n_out) / 0.025`，原始 m。转层衔接为 `0` | 实时右腕位置或由关节 FK 得出。起始腕位及方向在进入时计算 |
| 36 | 魔方相对参考位置误差 x | `[R_refᵀ × (p − p_ref)]_x / 0.003` | 参考可由源快照和模型 FK 得出，实际位置须实时测量或估计 |
| 37 | 魔方相对参考位置误差 y | `[R_refᵀ × (p − p_ref)]_y / 0.003` | 参考可由源快照和模型 FK 得出，实际位置须实时测量或估计 |
| 38 | 魔方相对参考位置误差 z | `[R_refᵀ × (p − p_ref)]_z / 0.003` | 参考可由源快照和模型 FK 得出，实际位置须实时测量或估计 |
| 39 | 魔方相对参考旋转误差 x | `rotvec(R_refᵀ × R)_x / radians(3)` | 参考可由源快照和模型 FK 得出，实际姿态须实时测量或估计 |
| 40 | 魔方相对参考旋转误差 y | `rotvec(R_refᵀ × R)_y / radians(3)` | 参考可由源快照和模型 FK 得出，实际姿态须实时测量或估计 |
| 41 | 魔方相对参考旋转误差 z | `rotvec(R_refᵀ × R)_z / radians(3)` | 参考可由源快照和模型 FK 得出，实际姿态须实时测量或估计 |
| 42 | 魔方线速度 x | `(R_refᵀ × v)_x / 0.03`，原始 m/s | 实时魔方位姿估计器输出，离线可由快照和仿真模型计算 |
| 43 | 魔方线速度 y | `(R_refᵀ × v)_y / 0.03`，原始 m/s | 实时魔方位姿估计器输出，离线可由快照和仿真模型计算 |
| 44 | 魔方线速度 z | `(R_refᵀ × v)_z / 0.03`，原始 m/s | 实时魔方位姿估计器输出，离线可由快照和仿真模型计算 |
| 45 | 魔方角速度 x | `(R_refᵀ × ω)_x / 0.15`，原始 rad/s | 实时魔方位姿估计器输出，离线可由快照和仿真模型计算 |
| 46 | 魔方角速度 y | `(R_refᵀ × ω)_y / 0.15`，原始 rad/s | 实时魔方位姿估计器输出，离线可由快照和仿真模型计算 |
| 47 | 魔方角速度 z | `(R_refᵀ × ω)_z / 0.15`，原始 rad/s | 实时魔方位姿估计器输出，离线可由快照和仿真模型计算 |
| 48 | 最大关节速度比例 | `max_j(abs(dq[j]) / vmax[j]) / 0.05` | `j` 遍历 backend manifest 的全部 `limits` 关节，含双臂及手部映射。需实时速度 |
| 49 | 连续稳定进度 | `min(stable_ms / 100, 1)` | 软件计数，依赖实时接触、魔方状态、关节及腕位反馈 |
| 50 | 右侧与魔方接触标志 | `float(right_contact)`，`0` 或 `1` | 实时接触或经过验证的估计。仿真涵盖右侧本体接触，范围不限于两个指垫 |
| 51 | 上一拍 shoulder_pitch 滤波动作 | `b_prev[0]` | 软件状态。每次衔接重置为 0 |
| 52 | 上一拍 shoulder_roll 滤波动作 | `b_prev[1]` | 软件状态。每次衔接重置为 0 |
| 53 | 上一拍 shoulder_yaw 滤波动作 | `b_prev[2]` | 软件状态。每次衔接重置为 0 |
| 54 | 上一拍 elbow 滤波动作 | `b_prev[3]` | 软件状态。每次衔接重置为 0 |
| 55 | 上一拍 wrist_roll 滤波动作 | `b_prev[4]` | 软件状态。每次衔接重置为 0 |
| 56 | 上一拍 wrist_pitch 滤波动作 | `b_prev[5]` | 软件状态。每次衔接重置为 0 |
| 57 | 上一拍 wrist_yaw 滤波动作 | `b_prev[6]` | 软件状态。每次衔接重置为 0 |
| 58 | 上一拍左手抓握滤波动作 | `b_prev[7]` | 软件状态。每次衔接重置为 0 |
| 59 | 上一拍右手抓握滤波动作 | `b_prev[8]` | 软件状态。每次衔接重置为 0 |

### 获取参考量和软件状态

- **快照可提供参考和离线回放输入。** `qpos64` 和 `qvel64` 分别按模型的 `jnt_qposadr` 和 `jnt_dofadr` 映射。目标快照的 `command` 按控制器 `actq` 映射到右臂。它与 `qpos64` 使用不同索引空间。源快照 `qpos64` 经模型 FK 可恢复名义魔方姿态。普通翻转的右臂目标由规则 IK 计算，对应起始右腕沿撤离方向外移 27 mm。运行时若触发换抓适配，执行器会用换抓后的目标与魔方姿态刷新参考量。历史快照中的速度和位姿适合离线核对，在线观测使用当前反馈。 [Bridge.reset](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/signed_bridge_sparse_long_r2/train.py:112) · [在线换抓适配](/home/dn/omnihand/OmniHand/app/omnihand_rubik_share_20261201/rubiklab/vendor/solver_v2/execute.py:721)
- **现有标定文件提供仿真指垫几何。** `middle-layer-brace.npz` 的 `l_contact_sites`、`r_contact_sites` 分别是两个指垫的三维局部位置。`Baseline` 把它们写入 MuJoCo 的 `site_pos`。真机需建立关节零点与方向、基座/相机/末端坐标外参、接触传感器的力标定及硬件执行限位。若使用视觉或传感器融合，将位置、线速度和角速度先转换到公共坐标系，再按表变换。 [仿真标定读取](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/standard_01_05_chain_r1/baseline.py:35)
- **接触量按仿真定义对齐。** 每个指垫输入是该指垫与魔方接触的非负法向力之和。右侧接触标志从任意右侧机器人几何体与魔方的接触产生。四指垫传感器覆盖之外的接触需要通过其他反馈或经验证的估计处理。 [接触计算](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/standard_01_05_chain_r1/baseline.py:153)
- **软件计时和稳定门槛按当前衔接维护。** 仿真 tick 为 1 ms，当前求解配置 `stride=40`，即每 40 ms 仿真时间更新一次 PPO；规则命令和稳定检查按 10 ms 小段推进，达到终止条件可提前结束。阶段长度 `horizon` 包含适用的参考前段和控制窗口，由当前衔接的 reset 设置。稳定条件包括左指垫最小值 ≥ 0.5 N、相对起点位移 ≤ 3 mm、转角 ≤ 3°、最大速度比例 ≤ 0.05 和魔方格面符合预期。翻转还要求右侧无接触且后撤 ≥ 20 mm；转层还要求右指垫最小值 ≥ 0.5 N、右臂目标误差 L2 ≤ 0.12 rad。任一条件失效时计数归零。真机需要可用的格面检查信号来实现这道门槛。 [观测构造](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/signed_bridge_sparse_long_r2/train.py:216) · [步进和门槛](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/signed_bridge_sparse_long_r2/train.py:307)

## 9 维输出

`PPO.predict(obs, deterministic=True)` 返回 `float32[9]`，动作空间为 `[-1, 1]`。设原始输出为 `a`，本拍实际残差为 `b`，上拍实际残差为 `b_prev`。策略环境先计算 `b = alpha × amplitude × a + (1 − alpha) × b_prev`，保存 `b` 供下一拍索引 51–59 使用。

当前 `05-01-mp` 的 `alpha=0.25`、`amplitude=0.35`，走规则参考分支。`01-05-pm` 的 `alpha=0.25`、`amplitude=1.0`，走普通转层分支。参数随衔接选取。[求解配置](/home/dn/omnihand/OmniHand/root/data/omnihand_profiles/solver_v2.json)

| 索引 | 残差通道 | 滤波后应用公式 | 送往控制器的量 |
|---:|---|---|---|
| 0 | 右臂 shoulder_pitch | `q_ref[0] + 0.035 × b[0]` | 右臂相应关节的位置目标，rad |
| 1 | 右臂 shoulder_roll | `q_ref[1] + 0.035 × b[1]` | 右臂相应关节的位置目标，rad |
| 2 | 右臂 shoulder_yaw | `q_ref[2] + 0.035 × b[2]` | 右臂相应关节的位置目标，rad |
| 3 | 右臂 elbow | `q_ref[3] + 0.035 × b[3]` | 右臂相应关节的位置目标，rad |
| 4 | 右臂 wrist_roll | `q_ref[4] + 0.035 × b[4]` | 右臂相应关节的位置目标，rad |
| 5 | 右臂 wrist_pitch | `q_ref[5] + 0.035 × b[5]` | 右臂相应关节的位置目标，rad |
| 6 | 右臂 wrist_yaw | `q_ref[6] + 0.035 × b[6]` | 右臂相应关节的位置目标，rad |
| 7 | 左手抓握残差 | 普通分支 `2.0 + 0.45 × b[7]`。规则参考分支 `4.0 + 0.45 × b[7]` | 左手指尖模型的抓握强度参数 |
| 8 | 右手抓握残差 | 转层 `2.0 + 0.45 × b[8]`。普通翻转 `max(0, (2.0 + 0.45 × b[8]) × (1 − opening))`。规则参考分支固定为 `0` | 右手指尖模型的抓握强度参数 |

`q_ref` 是这一拍规则控制器的参考关节目标。普通翻转分支还用 `phase = clip((ticks − 240) / 1350, 0, 1)` 在右臂起点与撤离目标间插值，并用 `opening = clip(ticks / 400, 0, 1)` 插值右手指关节的开合目标。普通转层从 `base_target` 或插值参考轨迹出发。每次在该拍的规则目标上叠加残差，随后进入规则技能的翻转或转层执行。[残差应用](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/signed_bridge_sparse_long_r2/train.py:256)

## 从策略残差到硬件指令

1. **关节位置通道。** 每个 SDK 关节需要对应模型关节名、零位 `x0`、模型零位 `q0`、方向 `s ∈ {−1,+1}` 及比例 `k`（每 rad 对应的 SDK 单位数）。如采用线性映射，输入换算为 `q_model = q0 + s × (x_measured − x0) / k`，输出换算为 `x_cmd = x0 + s × k × (q_cmd − q0)`，速度同样按方向与比例换算。若 SDK 返回电机轴角，比例还需纳入传动比。实际 ID 和参数由目标机器人提供。
2. **目标限位和限速。** 在模型坐标下对叠加后的关节目标应用经真机验证的行程约束，再按低层实际周期 `dt` 限制每步变化量。仿真先裁剪关节目标，再按 `rate × dt` 从上一条指令向目标推进，同时处理从动关节耦合。硬件侧按实际传动和 SDK 的控制模式实现。 [仿真控制器](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/baseline_diagnostic_continue/src/a3_rubik/control.py:121)
3. **抓握通道。** 仿真对闭合手沿拇指与食指连线给两指施加方向相反的抓握力，并给两指加向上支撑项。控制器用 `JᵀF` 映射到关节力矩，叠加臂部偏置力，再用仿真执行器增益转换成位置控制偏移。真机若有夹持力接口，需要实测该参数和实际指垫力的对应关系；若只有位置或电流接口，需要经标定的力反馈与闭环映射。抓握参数、实际接触力及 SDK 电流之间需分别核对。 [指尖力模型](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/baseline_diagnostic_continue/src/a3_rubik/mission.py:61) · [执行器转换](/home/dn/omnihand/OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/baseline_diagnostic_continue/src/a3_rubik/control.py:121)
4. **执行闭环。** 对齐编码器、位姿估计、接触反馈和阶段计时的时间戳，再生成下一拍观测。低层驱动频率由硬件 SDK 决定，PPO 的 40 ms 是当前仿真配置的策略更新周期。根据实测反馈核对观测分布、参考技能执行和抓握映射，分别验证零残差及训练策略。 [离线前向记录](/home/dn/omnihand/omnihand_deploy/ppo_forward.json)
