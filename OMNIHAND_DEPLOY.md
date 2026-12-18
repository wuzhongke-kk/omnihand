# OmniHand 连续技能仿真

在空目录中下载本次提交的 [omnihand_deploy.zip](./omnihand_deploy.zip) 和 [omnihand_runtime.zip](./omnihand_runtime.zip)。
**请按下面的顺序解压到同一目录，允许第二包覆盖第一包中的同名文件。** 第一包提供原有的 MuJoCo 模型和基座，第二包提供新版部署代码、补充权重、报告与兼容入口。两个压缩包合用，单解压第一包仍是旧版。解压后在 `test_run` 目录内运行。建议使用 Python 3.12。

```bash
python -m zipfile -e omnihand_deploy.zip test_run
python -m zipfile -e omnihand_runtime.zip test_run
cd test_run
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r omnihand_deploy/requirements.txt -r omnihand_deploy/requirements-sim2sim.txt
python -X utf8 -m omnihand_deploy.sim2sim
python -X utf8 -m omnihand_deploy.live_chain --profile two-policies --output run_pair
python -X utf8 -m omnihand_deploy.live_chain --profile mixed --output run_mixed
python -X utf8 -m omnihand_deploy.live_chain --profile registered --output run_registered
```

每次运行使用新输出目录。`chain.json` 中的 `state` 表示动作是否通过验收，`solved` 表示 54 个色块是否还原。
端口快照仅用于诊断，技能间保留同一份实时物理状态、抓握和控制目标。

| 场景 | 执行 | 物理步 | 实际 PPO 推理 | 最终结果 |
|---|---|---:|---:|---|
| `two-policies` | B，连续执行两条训练策略 | 19,980 | 25 | 已还原 |
| `mixed` | R2，规则和 PPO | 31,700 | 3 | 已还原 |
| `registered` | B2 D' R2，前段混合、后段规则，最后换抓到 L 面 | 120,060 | 3 | 已还原 |

11 条配置在多个仿真序列中分别通过。9 份权重为 60→9，2 份为 73→15。
4 条零残差衔接使用规则控制。3 条训练端标为待验证的策略仍需显式使用 `--allow-pending`。
这组测试没有覆盖任意打乱，也没有向真机发送命令。

解压后的 `omnihand_deploy/README.md` 含接口和自定义动作说明。
`omnihand_deploy/live_verification.json` 记录各段状态摘要、权重哈希、稳定时间和验收结果。
对应的原始配置见 [真机部署](./Omnihand-training/真机部署/求解配置)。

## 文件 SHA-256

```text
6aacf997170137f245bd65332da7d7d045da4f722da1c29bf1c467846ba8e8b5  omnihand_deploy.zip
dda14d6f6de91cce196fe63e47d84e0b6807ea4ad0acecf42034aa58b2a88407  omnihand_runtime.zip
```
