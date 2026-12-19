# EngineAI T800 Locomotion & Fall-Recovery Optimization Log

本文档记录 `supermimic_AMP` 中针对 **EngineAI T800（25-DoF，约 85 kg）** 的双足运动跟踪（Locomotion）与跌倒起立（Fall Recovery）优化项、设计动机及版本演进，并按**对策略收敛与起立成功率的重要程度**分级说明。

---

## 一、核心高优先级优化（决定能否稳定行走与起身）

### 1. 跌倒起立专属重置与延迟终止机制
- **代码位置**：
  - [src/tasks/amp_loco/config/t800/env_cfgs.py](src/tasks/amp_loco/config/t800/env_cfgs.py)
  - [src/tasks/amp_loco/mdp/events.py](src/tasks/amp_loco/mdp/events.py)（`MotionResetManager`、`init_motion_loader`）
  - [src/tasks/amp_loco/mdp/terminations.py](src/tasks/amp_loco/mdp/terminations.py)（`DelayedTerminationManager`）
  - [src/tasks/amp_loco/mdp/rewards.py](src/tasks/amp_loco/mdp/rewards.py)（`_apply_delay_env_reward_scaling`、`_apply_delay_env_reward_mask_only`）
- **具体改动**：
  1. **双重置池拆分**：`delay_reset_env_ratio = 0.5`，50% 环境从 `WalkandRun/` 重置，50% 环境从 `Recovery/` 重置。
  2. **过滤站立帧（`recovery_fallen_only = True`）**：仅保留 `root_z < 0.62 m` 或倾角 `> 70°` 的真正倒地帧用于起立池重置。
  3. **延迟终止（`max_delay_steps = 250`）**：起立池环境在触发倒地终止后，抑制 reset 最长 250 步（50 Hz 下约 5 秒）；站稳后清零计数恢复正常跟踪。
  4. **延迟期奖励切换（`mask_delay = True`）**：倒地宽限期内将 `track_anchor_linear_velocity`、`track_anchor_angular_velocity`、`body_ang_vel_xy_l2` 权重缩放设为 `0.0`，同时将 `track_root_height` 的 `delay_env_rew_ratio` 提高到 `5.0`。
- **原因**：
  - 未过滤 `Recovery/` 时，后半段大量站立帧会稀释倒地采样；
  - 若倒地后不延迟终止，策略没有足够时间完成“翻身 → 撑地 → 站起”的长序列动作；
  - 倒地瞬间要求追踪水平速度会与撑地起身冲突，屏蔽速度奖励并放大高度恢复奖励才能让策略优先站立后再恢复步态。

### 2. 无奇异广义坐标世界模型（`GenCoord` + `Bryson` 物理尺度损失）与长视野（`horizon = 48`）
- **代码位置**：
  - [supermimic/core/state.py](supermimic/core/state.py)（`gencoord_features`、`gencoord_delta`、`gencoord_integrate`、`bryson_state_loss`）
  - [supermimic/core/world_model.py](supermimic/core/world_model.py)（`WorldModel`）
  - [supermimic/train_fast.py](supermimic/train_fast.py)（`DEFAULTS`）
- **具体改动**：
  1. 将世界模型输入改为无奇异特征 `[z, g_b, v_b, w_b, q_j, v_j]`（投影重力 `g_b` 取代易奇异的欧拉角/局部旋转增量），预测加速度级增量 `[dv_b, dw_b, dv_j]` 并以 `substep_coeff = 0.625` 做半隐式积分。
  2. 将世界模型损失切换为 `wm_loss_mode = "bryson"`，按 `nominal_root_pos = 0.01`、`nominal_root_ori = 0.02`、`nominal_joint_pos = 0.1`、`nominal_joint_vel = 3.14` 归一化各物理量误差。
  3. T800 起立训练（`v6_h48`、`v7_b4096_h48`）将想象视野 `horizon` 从 `32`（0.64 s）延长到 `48`（0.96 s）。
- **原因**：
  - 跌倒与翻身伴随大角度滚转和俯仰（甚至仰卧/俯卧），传统局部增量表示容易在大姿态角下出现奇异性与多步 rollout 发散；
  - Bryson 加权使位置、姿态与关节速度在多步预测中梯度尺度均衡；
  - 85 kg 机身起身耗时明显长于普通步态周期，更长的 `horizon = 48` 能把“撑地发力 → 重心抬升”纳入同一次 BPTT 信用分配。

### 3. 基于回报的自适应重置采样（`ReturnSampler`）
- **代码位置**：[supermimic/core/reset_sampling.py](supermimic/core/reset_sampling.py)（`ReturnSampler`、`DualPoolReturnSampler`）
- **具体改动**：
  - 分别跟踪 `walk_run` 与 `recovery` 池各分箱（bin）的折现回报 $V[b]$，按
    $$P(b) = \frac{\text{explore}}{B} + (1 - \text{explore} - \text{keep})\operatorname{softmax}\!\left(-\text{steepness}\frac{V[b]}{V_{\max}}\right) + \text{keep}\cdot\text{effort}[b]$$
    自适应重采样重置帧（默认 `explore = 0.5`、`keep = 0.1`、`steepness = 25.0`）。
- **原因**：均匀采样会在已经掌握的简单姿态上浪费大量步数，而纯粹只采低回报姿态容易遗忘已学会的动作；`ReturnSampler` 兼顾了难例聚焦与历史难例复习。

### 4. T800 执行器 PD 参数与动作幅度适配
- **代码位置**：[src/assets/robots/t800/t800_constants.py](src/assets/robots/t800/t800_constants.py)
- **具体改动**：
  1. 重调各关节刚度与阻尼：髋/膝俯仰 `180.0 / 5.0`、髋滚转/偏航 `100.0 / 3.0`、躯干偏航 `100.0 / 5.0`、肩肘俯仰 `60.0 / 1.6`、肩滚转/偏航 `50.0 / 1.6`、脚踝 `40.0 / 1.6`、肘偏航 `50.0 / 1.0`、头部 `100.0 / 1.0`。
  2. 差异化 `T800_ACTION_SCALE`：下肢保持 locomotion 默认尺度，上肢放宽至 `0.5`（肩俯仰/滚转、肘俯仰）与 `0.25`（躯干/肩偏航/肘偏航），并将头部关节 `HEAD_PITCH/YAW` 动作缩放设为 `0.0` 锁死。
  3. 增加 `self_collisions` 惩罚（权重 `-0.1`，阈值 `10.0 N`）与 `bad_base_height = 0.62 m`。
- **原因**：T800 重约 85 kg，早期过小的阻尼（`0.3`）和过窄的上肢动作范围不足以支撑手臂撑地起身且容易震荡；锁死头部防止视觉与 IMU 产生无效扰动。

---

## 二、重要训练稳定性与效率优化（决定收敛速度与长视野训练稳定性）

### 5. `Muon` 优化器 + `LayerNorm + GELU` 网络 + 大 Batch（`v7`）
- **代码位置**：
  - [supermimic/core/optimizers.py](supermimic/core/optimizers.py)
  - [supermimic/core/policy.py](supermimic/core/policy.py)（`build_ln_gelu_mlp`）
  - [supermimic/train_fast.py](supermimic/train_fast.py)
- **具体改动**：
  - 对 2D 线性权重使用 `Muon`，其余参数与偏置使用 `Adam`；
  - Actor 与 Critic 启用 `LayerNorm + GELU`；
  - `batch_size` 由 `1024` 提升至 `4096`，`precision = "bf16"`，`holdout_fraction = 0.0`（全部 4090 个环境参与训练），探索噪声从 `0.1` 线性/余弦衰减至 `0.01`。
- **原因**：在 `horizon = 48` 的长视野想象 BPTT 中，Actor/Critic 加入 `LayerNorm + GELU` 与 `Muon` 正交化更新能有效抑制梯度爆炸与梯度消失，提高每轮数据利用率和壁钟吞吐。

### 6. 紧凑 `SimContext`、动作缩放与 `encoder_bias` 观测对齐
- **代码位置**：
  - [supermimic/core/sim_context.py](supermimic/core/sim_context.py)
  - [supermimic/cli.py](supermimic/cli.py)（`apply_encoder_bias_obs_cfg`）
  - [supermimic/core/fast.py](supermimic/core/fast.py)
- **具体改动**：
  - `context_mode = "compact"` 仅提取真正启用域随机化的通道（足端摩擦、质心偏移、编码器零偏）并归一化到 `[-1, 1]`（T800 为 29 维，取代旧版 200+ 维冗余上下文）；
  - 世界模型启用 `scale_actions = True`；
  - 在真实观测与世界模型想象观测中统一注入 `encoder_bias`（`encoder_bias_obs = True`）。
- **原因**：消除世界模型输入中的无关常量通道，同时让想象轨迹与真实仿真在存在编码器零偏时保持观测分布一致。

### 7. AI Infra 加速（零同步采样、精简 Replay、编译与异步保存）
- **代码位置**：[supermimic/core/replay.py](supermimic/core/replay.py)、[supermimic/core/checkpoint.py](supermimic/core/checkpoint.py)、[supermimic/train_fast.py](supermimic/train_fast.py)
- **具体改动**：零 CPU/GPU 同步 replay 采样、`slim_replay` 因果回放缓存、编译/融合 AMP 判别器、分块想象与异步硬链接 checkpoint 保存。
- **原因**：使 `4090` 并行环境 + `batch_size = 4096` + `horizon = 48` 能在单卡（如 RTX 5080 Laptop 16 GB）上高效运行。

---

## 三、Sim2Sim 验证与可视化优化（`scripts/sim2sim.py` 与资产）

- **代码位置**：[scripts/sim2sim.py](scripts/sim2sim.py)、[src/assets/robots/t800/xmls/t800.xml](src/assets/robots/t800/xmls/t800.xml)
- **改动与原因**：
  1. **CUDA Graph + `bfloat16` 世界模型想象渲染**：将 24 步想象 rollout 从 CPU（~924 ms）迁移并固化为 CUDA Graph（~7.3–7.8 ms/帧），实现 50 Hz 无卡顿的橙色完整网格预测虚影与轨迹渲染，并在退出时先释放 CUDA Graph 再关闭 GLFW 避免退出段错误。
  2. **上下文均值恢复（`wm.input_mean[-cdim:]`）**：同时兼容旧版 239 维未归一化 G1 checkpoint 与新版 29 维 T800 checkpoint 的世界模型标称条件推演。
  3. **头顶双速度箭头与无冲突按键**：仅在机器人头顶显示指令速度（绿）与实际速度（青），使用方向键 / `,` / `.` / `6–9` 避开 MuJoCo 内置字母和 `0–5` 快捷键冲突，并支持 `--record` 录制 H.264 MP4 Demo 视频。
  4. **补齐 T800 16 张 PNG 贴图**：从官方 SDK 资源补充材质贴图并修复 `t800.xml` 的 `texturedir` 与材质绑定，同时移除冗余的 `t800_pro` 资产与引用。

---

## 四、T800 训练实验演进对照

| 阶段 / 运行目录 | 关键配置变化 | 解决的问题 |
|---|---|---|
| `t800_wmrl_v3` ~ `v5` | `fp32`、`batch=1024`、`horizon=32`、`local_increment` + `delta_std`、`adam`、均匀重置 | 验证 T800 PD/上肢尺度与延迟终止基本链路；长序列起身仍受限于 0.64 s 视野与姿态表示 |
| `t800_wmrl_v6_h48` | `horizon=48`、`exploration_decay_updates=60000` | 将想象视野从 0.64 s 拓宽到 0.96 s，覆盖翻身与撑地起身过程 |
| `t800_wmrl_v7_b4096_h48` | `gencoord` + `bryson` + `muon` + `bf16` + `batch=4096` + `LayerNorm/GELU` + `ReturnSampler` + `compact SimContext` + `recovery_fallen_only` + 新版 T800 PD | 全面对齐官方 SuperMimic WMRL：解决大倾角动力学稳定、多尺度误差失衡、站立帧稀释及长视野 BPTT 收敛效率问题 |
