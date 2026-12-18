# OmniHand 真实机器部署参考包

此包用于参考和移植仿真中的 PPO 残差控制、baseline、Mission/Controller、Sim2Sim 和真实机器人执行。

## 目录

- `reference/real_machine_deploy_reference.py`：硬件无关部署运行框架。
- `sources/backend/src/a3_rubik/`：完整仿真后端，包括 `control.py`、`mission.py`、IK、碰撞规划和建模。
- `sources/baseline/baseline.py`：物理基线和原生门控。
- `sources/baseline/relative_target.py`：翻转位姿的相对目标计算。
- `sources/baseline/assets/`、`build/`、`config/`：机器人模型、限制和配置。
- `live_chain/chain_matched_r3.py`：连续 live 技能链执行入口。
- `live_chain/turn_regrasp.py`：转动入口重抓取适配。
- `live_chain/reference_matched_r3.py`：live reference/setup。
- `policies/train.py`：原始 PPO 环境、观测、动作映射和训练入口。

## 9维到运行时执行器维度的核心链路

```text
PPO policy
  └─ 9D action
      ├─ action[0:7] -> 右臂7D关节残差
      ├─ action[7]   -> 左手强度
      └─ action[8]   -> 右手强度

baseline 64D qpos
  ├─ target64[右臂qpos] += 0.035 * action[0:7]
  ├─ target64[手指qpos] 由力量/抓握状态更新
  └─ controller.couple(target64) 处理联动关节

运行时 actuator target
  └─ target64[controller.actq] -> target36
      └─ hardware.write_joint_targets(target36)
```

右臂映射公式：

```python
q_right = q_baseline_right + 0.035 * clip(action[0:7], -1, 1)
```

完整运行时执行器目标取法：

```python
target36 = target64[controller.actq]
```

## 优先阅读顺序
## 棘手点：检查 checkpoint 与 MuJoCo 配套维度

```bash
python3 inspect_ppo_mujoco.py \
  --checkpoint /absolute/path/to/policy.zip \
  --registration /data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/standard_01_05_chain_r1/registration.json
```

或直接配合 baseline：

```bash
python3 inspect_ppo_mujoco.py --checkpoint /absolute/path/to/policy.zip --baseline /data/swj/dexterous_rubik/sda1/dexterous_rubik/research/v15_speedup_v1/standard_01_05_chain_r1/baseline.py
```

1. `reference/real_machine_deploy_reference.py`
2. `sources/backend/src/a3_rubik/control.py`
3. `sources/backend/src/a3_rubik/mission.py`
4. `sources/baseline/baseline.py`
5. `live_chain/chain_matched_r3.py`
6. `policies/train.py`

## 部署注意事项

- 不要把 action[0:9] 直接线性复制成所有关节；执行器维度由运行时 Controller.actj、Controller.actq 和 model.nu 决定，只有右臂前7维参与关节残差叠加。
- 真实机必须按运行时关节名称建立映射，并校验 actuator 下标顺序；manifest 中的 `nu:34` 不是可硬编码的部署维度。
- 仿真和真实机都应在位置、速度和夹紧力上设置硬限制。
- 原生 `mission.execute()`、`mission.quarter()`、`mission.approach()` 和 `mission.regrip_left()` 负责尾部动作，只在入口门控通过后调用。
- 真实硬件中应替换 `HardwareInterface` 的四个方法；不要直接复用 MuJoCo 接触力接口。
- 上线前至少完成：名义零扰动、左右方向探针、变体、尾部原生审计、长时稳定性和急停测试。

## 已验证文件格式

参考文件可先运行：

```bash
python3 -m py_compile reference/real_machine_deploy_reference.py
```

完整仿真包运行需要原工作区的 Python 环境、MuJoCo、SciPy、Gymnasium 和 Stable-Baselines3。
