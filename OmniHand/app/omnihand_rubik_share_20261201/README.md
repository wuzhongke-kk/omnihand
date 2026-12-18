# OmniHand 魔方复原源码共享版

这个包包含技能组合求解器、规则执行和 PPO 衔接代码、两类 PPO 训练入口、V15/018/PPO 固定序列复验入口，以及双视角渲染工具。01± 是整方翻转，05± 是转层，PPO 将上一技能的实际末态接到下一技能标准入口。原作者的 V15 仿真代码保留在 vendor/v15/src。

## 不用仿真资产就能运行

安装 Python 3.10+、NumPy 和 SciPy，在本目录运行：

```bash
python -m rubiklab doctor
python -m rubiklab plan "B U"
python -m rubiklab skills
python -m rubiklab timing
python -m rubiklab compare 01-01-pp
python -m rubiklab web --port 8780
```

plan 从打乱的格面生成技能序列。对 B U，结果是 05− → 01+ → 05−，对应 U′ → B′。timing 重建三版本的逐步耗时表。compare 默认读取冻结的规则/PPO 配对结果。网页监听本机，可使用只规划功能。安装包命令为 `python -m pip install .`，安装后可以直接运行 rubiklab。

## 在实验室环境跑物理

先挂载项目和运行目录，然后把以下环境变量指向当地可用的路径：

| 环境变量 | 指向 |
| --- | --- |
| RUBIKLAB_PROJECT | 含项目存储校验程序和实验登记目录的项目根 |
| RUBIKLAB_RUNS | 新仿真和训练输出目录 |
| RUBIKLAB_PROFILE_DIR | 实验室批准使用的运行 JSON 配置目录 |
| RUBIKLAB_PHYSICS_PYTHON | 装有 MuJoCo、PPO 等依赖的 Python |
| RUBIKLAB_MEDIA | 已生成的冻结视频目录，可选 |

运行配置引用 MuJoCo 模型、标准入口与出口快照、参考轨迹和冻结 PPO 权重，并保留 SHA-256 身份。处于已有实验环境时使用已配置的目录。更换机器时由项目维护者布置这些资产，再用 doctor 启动校验。环境版本参考 requirements-lab.lock；训练需要批准的 CUDA 设备，软件渲染需要 ffmpeg 和 Mesa EGL。

```bash
python -m rubiklab doctor --profile solver
python -m rubiklab solve "B U"
python -m rubiklab replay 018
python -m rubiklab replay ppo
python -m rubiklab replay v15 --recording /path/to/original-v15-recording
python -m rubiklab compare 05-01-mm --rerun
python -m rubiklab render /path/to/trace.npz --model /path/to/model.mjb
```

V2 求解从冻结的首技能抓姿出发，覆盖受技能和入口所限的路径。B U 案例实测 28.240 秒，最终 54 格还原。V15 136.760 秒、018 98.273 秒、PPO 87.258 秒是固定对照序列的冻结结果，三个数据均可用 timing 导出。代码与数据无需一起发送，完整仿真和训练的模型、权重与运行配置在实验环境中单独提供。
