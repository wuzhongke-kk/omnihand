# OmniHand 真机接入清单

适用于交接包中 **60 维输入、9 维输出**的两份基础 PPO 策略。真机运行链为 **实时反馈 → 组装 60 维观测 → PPO 推理 → 滤波并叠加到规则动作 → 硬件约束与 SDK → 下一拍反馈**。本清单以 A3 已有或可以接入基础技能为前提，具体驱动接口以目标机器为准。

## 哪些文件直接用，哪些留作参考

| 文件或资产 | 做 Sim2Real 时怎么处理 |
|---|---|
| [两份 PPO 权重与衔接配置](sim2real_bundle/policies/solver_edges.json) | 在兼容的 SB3 环境直接加载。按技能边选权重，并保留该边的动作幅度、滤波参数和规则分支。`05-01-mp` 是零残差基线，`01-05-pm` 是训练后的残差策略。 |
| [60 维观测与 9 维动作规格](ppo_60d_9d_hardware.md) | 直接采用索引、单位、缩放、坐标系和滤波公式。重写组装这些量的数据来源，让其读取真机的实时反馈。 |
| [turn_entry_snapshot.npz](sim2real_bundle/baseline/turn_entry_snapshot.npz)、[snapshot_io.py](sim2real_bundle/snapshot/snapshot_io.py) | **保留作抓姿参考和离线测试。** `integration[1424]` 用于恢复 MuJoCo 状态。`command[34]` 先按模型的执行器与关节映射取出需要的关节，再转换单位、方向和零位，才能用作真机抓姿参考。应按当前技能边选择对应参考快照。策略每轮读取真机关节、魔方和抓握状态。 |
| [Controller](sim2real_bundle/backend/src/a3_rubik/control.py)、[SolveMission](sim2real_bundle/backend/src/a3_rubik/mission.py)、[build/manifest.json](sim2real_bundle/backend/build/manifest.json) | **保留规则功能和关节约定。** 9 维 PPO 输出是残差，规则层要给出基础关节目标、抓持设定、阶段切换及完成条件。如果 A3 已有支持这些目标和阶段的技能控制器，接它的接口。如果复用原代码，替换 MuJoCo 的状态读取和执行部分，并保留或替换 FK、IK、指尖接触几何、碰撞检查和转层验收。manifest 提供仿真关节名、限位及耦合参考，硬件约束用目标设备上确认的参数。 |
| [middle-layer-brace.npz](sim2real_bundle/backend/assets/calibration/middle-layer-brace.npz) | **保留作几何参考，同时做真机标定。** 文件里的四个点是两手拇指和食指的仿真接触点。真机需确认指尖坐标系、关节 ID、轴方向、零点、单位、行程和触觉对应关系。力或电流指令与接触力之间的关系也需实测。 |
| [模型](sim2real_bundle/model/model.mjb)、[仿真登记](sim2real_bundle/baseline/registration.json)、[Baseline](sim2real_bundle/baseline/baseline.py) | 用于完整复现仿真。若真机上位机继续用 MuJoCo 做 FK、IK 或碰撞预检，可保留相关模型和计算模块。实时执行的物理状态来自真机。 |
| [train.py](sim2real_bundle/policies/train.py)、[reward.py](sim2real_bundle/policies/reward.py) | 继续训练或分析时使用。部署时从 `train.py` 提取观测、动作和阶段逻辑到推理适配层。文件顶层包含实验初始化和训练流程，直接导入会执行这些流程。 |

如果要从打乱公式开始自动生成技能序列，可以复用完整项目中的符号规划器及其依赖，再把输出的技能和工作面交给真机规则层。若先测试单条衔接，可以直接指定技能边和工作面。

## 具体需要改接的代码

| 原位置 | 真机侧的改法 |
|---|---|
| [`Bridge.reset()`](sim2real_bundle/policies/train.py#L112) | 从当前实测关节、魔方和腕部位姿建立衔接起点，记录目标和阶段参数，并清零稳定计数及动作滤波状态。真机就位由规则控制器执行。 |
| [`Bridge.obs()`](sim2real_bundle/policies/train.py#L216) | 保留 60 维拼接和归一化。将 `d.qpos/qvel` 替换为编码器反馈或估计，将物体位姿和速度替换为真机估计，将接触量替换为触觉或经过验证的估计。魔方速度和四指垫法向力需要与训练时的坐标系和单位对齐。 |
| [`Bridge.phase_target()`](sim2real_bundle/policies/train.py#L256)、[`Bridge.step()`](sim2real_bundle/policies/train.py#L307) | 保留每条边的滤波系数、幅度、参考分支和残差叠加方式。前 7 维对右臂目标叠加 `0.035 × 滤波动作` rad。后 2 维走独立的左右手抓握映射，具体按 SDK 支持的力、位置或电流接口以及标定结果转换。用实际时间维护阶段和连续稳定门槛。 |
| [`Controller.step()`](sim2real_bundle/backend/src/a3_rubik/control.py#L121)、[`Baseline.advance()`](sim2real_bundle/baseline/baseline.py#L120) | 用硬件控制周期取代仿真步进。目标先按真机约束做限位和限速，再按关节映射送到 SDK。原代码的 `d.ctrl`、`mj_step()`、增益偏移和重力补偿属于仿真执行路径，硬件侧按驱动控制模式实现。 |
| [`Controller.fk()/arm_ik()/fit_points()`](sim2real_bundle/backend/src/a3_rubik/control.py#L72)、[`SolveMission.plan()/execute()`](sim2real_bundle/backend/src/a3_rubik/mission.py#L100) | 可选 A3 SDK 的运动学和碰撞规划，或保留与实机关节及坐标已对齐的模型做离线或在线几何计算。原版 `plan()` 直接使用 MuJoCo 数据和碰撞几何，`execute()` 依赖控制周期推进。将规划结果转换成支持逐拍残差叠加的参考目标。 |
| [`SolveMission.wrist()/cube_pose()/pressure()`](sim2real_bundle/backend/src/a3_rubik/mission.py#L55)、[`Baseline.contacts()/stable()`](sim2real_bundle/baseline/baseline.py#L153) | 真机由腕部 FK 或测量、魔方视觉或传感器融合、指垫法向力及右侧接触估计供数。用格面或层角反馈核对实际转层和稳定抓握。不要用假定接触或“指令已发出”代替执行验收。 |
| [求解器的 PPO 推理调用](../OmniHand/app/omnihand_rubik_share_20261201/rubiklab/vendor/solver_v2/execute.py#L739) | 复用 `PPO.load(..., device='cpu')` 和 `predict(obs, deterministic=True)` 两个接口，封装进真机循环。原执行器还负责 MuJoCo 初始化、仿真状态保存和复验，这些属于仿真入口。 |

## 接入顺序

1. **先验证反馈和关节映射。** 为每个关节确定模型名、SDK ID、零位、方向、比例、测量单位与可用限位。确定魔方位姿、四指垫法向力及右侧接触从哪里来。
2. **再接 A3 的基础技能。** 让基础技能逐拍提供参考关节目标、左右手抓持设定和当前阶段。如果 SDK 只提供整段轨迹动作入口，先确认是否支持实时叠加残差并接收中途反馈。
3. **先离线再闭环。** 用[前向记录](ppo_forward.json)核对 60→9 推理。到目标设备上先核对零残差规则执行，再分别验证训练残差的观测、方向、幅度与完成条件。

当前清单基于源码和离线资产。具体 SDK 方法、各轴映射、触觉或视觉数据格式和设备实测标定还需从目标 A3 系统取得。
