# OmniHand Sim2Real 交接包

本包覆盖已验证的两条基础 PPO 衔接，输入 60 维、输出 9 维。

| 文件 | 用途 | 真机纯策略推理 |
|---|---|---|
| `policies/05-01-mp/policy_000000.zip`、`policies/01-05-pm/policy_020000.zip` | 零残差与训练后策略 | 需要对应的策略权重 |
| `ppo_60d_9d_hardware.md`、`policies/solver_edges.json` | 观测顺序、归一化、动作滤波、参考动作与硬件接口 | 需要等效实现 |
| `policies/train.py`、`reward.py`、`reference.py` 等 | 原始基础 PPO 训练源码及相关模块 | 训练或分析时使用 |
| `baseline/baseline.py`、`baseline/registration.json`、`model/model.mjb` | 仿真初始化、资产校验和物理模型 | 使用 MuJoCo 验证或保留仿真组件时使用 |
| `baseline/turn_entry_snapshot.npz`、`snapshot/` | 仿真入口、两条衔接各自的源快照和已有目标快照，以及读取器。NPZ 内保留原始元数据 | 可作为参考抓姿和离线回归输入。实时状态来自真机 |
| `backend/src/a3_rubik/control.py`、`backend/src/a3_rubik/mission.py` | Controller 和 SolveMission，包含规则动作、逆运动学、抓握与仿真控制 | 实际执行需要规则技能的等效实现及硬件 SDK |
| `backend/assets/calibration/`、`backend/build/manifest.json` | 仿真抓点、几何和限位参考 | 实机零点、方向、限位、坐标外参及抓握映射需按设备实测 |

两份策略权重分别服务于 `05− → 01+` 和 `01+ → 05−`。PPO 输出基于规则技能的局部残差，完整执行还需要参考动作、实时观测和硬件驱动。此包收录训练源码，训练作业的完整实验登记、训练运行环境及其历史依赖需使用原工程。

从解压后的包根目录使用相对路径配置 `baseline/registration.json`。前向记录 `ppo_forward.json` 包含已验证的输入输出和原训练依赖版本，`asset_sha256.json` 包含复制资产的哈希。

验证用 Python 3.12.16、Stable-Baselines3 2.9.2、PyTorch 2.8.0+cu126、Gymnasium 1.2.3、NumPy 2.5.4 和 MuJoCo 3.17.0，在 CPU 上检查 Baseline 初始化与 PPO 前向。
