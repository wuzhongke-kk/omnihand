# OmniHand

OmniHand 双手魔方求解、MuJoCo 仿真和真机部署源码。仓库根目录也保留已有的 A3 策略与部署工具。

- [仿真与求解源码](OmniHand/app/omnihand_rubik_share_20261201)包含规则控制、PPO 衔接、训练入口与渲染工具。
- [仿真研究源码](OmniHand/root/data/swj/dexterous_rubik/sda1/dexterous_rubik/research)和 [运行配置](OmniHand/root/data/omnihand_profiles)保留原始目录结构。
- [真机部署](真机部署/README.md)和 [Sim2Real 部署](omnihand_deploy/sim2real_integration.md)记录策略接口与部署方式。

## 运行 55 mm 仿真

将 [OmniHand](OmniHand) 源码覆盖到现有离线运行包的对应目录，保留其 Python 环境、MuJoCo 模型、PPO 权重、快照和轨迹。根据[运行说明](OmniHand/先读我.md)，在本仓库根目录执行：

```bash
bash Omnihand-training/OmniHand/运行.sh solve "B U" --cube-edge-mm 55
```

`--cube-edge-mm` 指魔方的外边长，单位为毫米。运行时会缩放碰撞几何，并重新计算抓握目标。成功后，55 mm 模型、仿真报告和双视角视频保存在对应的 `OmniHand/output/` 运行目录。离线运行包、虚拟环境、模型、权重、快照、轨迹及输出视频由运行环境提供。
