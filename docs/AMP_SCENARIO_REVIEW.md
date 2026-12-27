# AMP 双腿间距与主动场景复习

以提交 `5c6d416` 为基线。借鉴 [MimicNow](https://arxiv.org/html/2612.39768v1) 的几何屏障和失败复习思路。支持仓库的 G1、T800 AMP Flat 与 AMP Rough 训练，所有新功能默认关闭。无需安装 MimicNow，也无需更改部署输入。

## 第一阶段对照

在仓库根目录的 mjlab 环境运行。每次选择一个版本，保留相同的初始化、种子、训练预算和保存间隔。以下示例选择 V3。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
version=v3
case "$version" in
  v0)       options=() ;;
  v1)       options=(--supermimic.clearance-weight=1) ;;
  v2)       options=(--supermimic.review-share=0.5) ;;
  v3)       options=(--supermimic.clearance-weight=1 --supermimic.review-share=0.5) ;;
  v3_speed) options=(--supermimic.clearance-weight=1 --supermimic.review-share=0.5
                     --supermimic.wm-switch-update=3000 --supermimic.wm-late-batches=4) ;;
  *) echo "Unknown experiment $version" >&2; exit 1 ;;
esac
python scripts/train.py EngineAI-T800-AMP-Rough \
  --agent.run-name="t800_review_${version}" --agent.seed=42 \
  --agent.max-iterations=6000 --agent.save-interval=1000 \
  --agent.algorithm.learning-rate=0.00005 --env.scene.num-envs=512 \
  --supermimic.init-policy=runs/t800_wmrl_v7_b4096_h48/actor_32000.pt \
  --supermimic.actor-warmup-updates=500 --supermimic.wm-pretrain-updates=1000 \
  --supermimic.batch-size=4096 --supermimic.actor-microbatch=1024 \
  --supermimic.utd=0.2 --supermimic.horizon=48 --supermimic.wm-batches=10 \
  --supermimic.exploration-initial=0.04 --supermimic.exploration-decay-updates=20000 \
  --supermimic.clearance-margin=0.03 --supermimic.clearance-recovery-scale=0.25 \
  "${options[@]}"
```

输出位于 `logs/rsl_rl/t800_supermimic_amp_rough/`。先核对 config.json 和启动时报告的每帧观测维度 84 → 271。6000 轮包含 1000 轮预训练与 500 轮 Actor 冻结。切换 WM 批数使用全局更新编号，预训练始终用原批数。续训从 checkpoint 读取场景统计和模块参数，重新采集初始回放。独立消融均从同一平地权重开始。G1 使用自己的同构 Actor 权重或统一随机初始化，建议从 0.05 m 间距开始。

## 主动课程与三路独立消融

原 V2 只改变 Actor 的想象起点。现在可以用同一个场景风险分布，分别调整物理重置、世界模型（WM）的训练窗口和 Actor 的想象起点。三个比例都默认设为 0，取值范围为 [0, 1)。启动命令沿用上面的训练配置。将 `version=v3` 到 `esac` 替换为以下内容，保留后面的训练命令。每次选择一个版本并从同一平地权重开始。

```bash
version=joint
case "$version" in
  baseline) reset=0    wm=0    actor=0    every=0 ;;
  reset)    reset=0.20 wm=0    actor=0    every=50 ;;
  wm)       reset=0    wm=0.15 actor=0    every=50 ;;
  actor)    reset=0    wm=0    actor=0.30 every=50 ;;
  joint)    reset=0.20 wm=0.15 actor=0.30 every=50 ;;
  no_probe) reset=0.20 wm=0.15 actor=0.30 every=0 ;;
  *) echo "Unknown experiment $version" >&2; exit 1 ;;
esac
options=(--supermimic.reset-review-share="$reset"
         --supermimic.wm-review-share="$wm"
         --supermimic.review-share="$actor"
         --supermimic.scenario-screen-every="$every"
         --supermimic.scenario-screen-batch=128)
```

以上比例是试验起点。所有组固定关闭间距屏障和 WM 更新调度，避免混淆。比较 joint 和 no_probe 可单独衡量独立预演的价值。预训练和续训回填仍用基础采样。

### 运行时序

1. **场景库与独立预演**。从预训练结束后的第 1 轮开始，每隔 `scenario_screen_every` 轮刷新一次。按地形列、难度档和恢复阶段保留近期的真实训练快照，回放覆盖后仍可继续预演。只使用训练分区、动力学有效且距离超时足够远的状态。轮流替换最新一帧的速度指令，保留历史、地形扫描和物理上下文。预演不计算梯度、奖励或判别器分数，不把生成状态写进物理回放。每轮最多预演 `scenario_screen_batch` 个组合。尚未访问的地形通过物理重置探索，场景库不会凭空生成扫描。
2. **风险更新**。用训练中的硬终止次数和有效暴露步数更新 Beta 后验，每轮抽一次 Thompson 样本。取已采样想象风险与独立预演风险的较大值作为预测项，沿用 V2 的混合权重。每次预演将旧的独立风险乘 0.95，并替换本次预演的分数。
3. **物理重置**。训练环境每次按 `reset_review_share` 的概率接受定向练习。保持原有行走和恢复池，按池抽取地形列、难度档和指令方向。地形在写入姿态之前切换，指令在命令管理器重置后写入。沿正负三个速度轴分别取对应上限或下限的 75%，另含任务允许的静止指令。保留原命令刷新计时。临时练习结束后恢复基础地形进度。Flat 仅调整指令。
4. **WM 回放**。每个 minibatch 中 `floor(wm_review_share × batch_size)` 个窗口按场景风险采样。先按有效起点数均分每个场景的采样权重，避免常见场景因帧数多而主导复习。剩余窗口维持均匀采样。原有终止、截断和无效转移掩码继续生效。
5. **Actor 起点**。沿用 V2 的 `review_share`，维持恢复与普通环境的分组，以及命令剩余时间约束。设为 0 时不执行优先重采样。所有比例均与留出环境隔离。

### 如何核实练习是否生效

| TensorBoard 指标（Train/ 下） | 含义 |
|---|---|
| scene_reset_eligible / scene_reset_targeted / scene_reset_delivered | 累计可选重置、被选重置、首个采集步地形档与指令方向均匹配的次数。最后一次重置可能尚未采集 |
| scene_reset_pending | 当前已有定向重置、尚未采集首步的环境数 |
| scene_wm_target_fraction / scene_actor_target_fraction | 各自批次的起点中，来自定向练习且仍匹配目标地形档和指令方向的比例。均匀部分也可能抽到这些状态 |
| scene_bank_slots / scene_probes | 已填充的快照槽位与累计预演组合次数 |
| scene_probe_peak | 独立预演风险峰值 |
| scene_wm_review_priority / scene_actor_priority | WM 优先部分与 Actor 整批起点的平均优先级 |

检查点保存场景统计、场景库、轮转位置和定向重置累计数。续训按原项目约定重新建立物理环境与回放。上一段训练尚未采集首步的重置不会跨进程继续。比较训练速度时使用包含预演耗时的整体墙钟时间。

## 第一阶段实现范围

- V1 从两只脚的 site 向上遍历到公共祖先，按碰撞掩码与排除表选择左右腿几何对。球、胶囊用线段距离，盒体使用分离轴下界、内接胶囊及对侧线段的 8 点采样。每步代价为 `dt × weight × clamp(1 − gap/margin, 0, 3)`，在延迟恢复阶段乘恢复系数。只在 Actor 目标扣除折扣加权代价。Critic 目标和 AMP 奖励定义不变。新增机型需先支持现有 AMP 任务和左右脚 site，校准阈值。暂不支持腿部 mesh 或全身间距屏障。
- V2 以地形列、难度三档、主要速度指令方向和恢复阶段分组。训练环境提供终止次数和步数，每步衰减 0.999。利用已有想象轨迹计算生存风险和延迟恢复占比，取较大值，每轮衰减 0.99。按 Beta 后验抽样，把每步终止率换算为视野内风险。优先级为 0.01 + 0.65 × 仿真风险 + 0.35 × 想象风险。采样在原有的正常与恢复分组内完成，保留命令时长和训练集限制。设为 0.5 时各组约一半均匀抽样，另一半按候选起点的场景优先级有放回采样。此设计复用已访问的训练场景，对未见地形没有独立筛查能力。环境重置、地形升级和 WM 数据采样保持原规则。
- V3 联合上述两项。V3-Speed 额外降低后期 WM 更新次数。记录 TensorBoard 的 `Train/clearance_cost`、`Train/scene_predicted_risk`、`Train/scene_bins_seen` 和 `Train/wm_batches`。场景计数仅统计近期有训练数据的分组。

## 验证与选型

`python -m unittest discover -s supermimic/tests -v` 可检查参数、梯度、采样隔离和超时。CPU 短程验证仅检查训练接线。按 MuJoCo 原始 XML 和全部 WalkandRun、Recovery 帧计算左右腿最小间距，G1 在 5 cm、T800 在 3 cm 下共 19,986 帧阈值分类与 mj_geomDistance 一致。盒体距离为近似值，未覆盖策略生成的全部姿态。

首轮使用种子 42，在相同物理场景和初始状态下分别比较等交互量、等墙钟时间的策略。每 1000 轮检查实际地形暴露和开销。按地形等权汇总 20 秒行走存活率、速度 RMSE、自碰撞步占比，以及 5 秒内连续 1 秒满足该机型相对地面高度与直立要求的起立率。失败计入分母，超时与重置后帧分开处理。固定评估入口当前绑定 G1 Flat，Rough 需要独立的物理评估。不能用想象回报或判别器分数替代评估。待确认困难场景收益和训练代价后再扩至多个种子。

### 主动课程 GPU 短测记录

T800 Rough 从 `actor_32000.pt` 启动，种子 42，64 个环境中留出 8 个。运行 35 轮，含 WM 预训练 2 轮和 Actor 冻结 2 轮。为在短时间内观察采样行为，开启的重置、WM、Actor 比例分别用 0.35、0.25、0.30，开启预演时每 5 轮最多 64 个组合。下表按训练分区检查点中暴露步数大于零的场景计数。每档最多有 20 个地形列，同一列可出现在多个档。

| 组别 | 场景数 | 低 / 中 / 高难度覆盖列数 | 首步匹配数 / 定向重置数 |
|---|---:|---:|---:|
| baseline | 未记录 | 未记录 | — |
| actor | 165 | 20 / 0 / 0 | — |
| wm | 190 | 20 / 0 / 0 | — |
| reset | 201 | 20 / 13 / 15 | 79 / 80 |
| joint | 211 | 20 / 13 / 12 | 80 / 80 |
| no_probe | 218 | 20 / 14 / 14 | 78 / 79 |

首轮未记录待采集数，不能判定两条未确认记录的原因。另行复测 reset 时，68 次定向重置中 67 次匹配，1 次尚待采集。复测 no_probe 时 72 次全部匹配。G1 Flat 也通过了重置、WM 和预演联用的短测，121 次定向重置全部匹配。

本次验证了物理重置能引入中高难度数据。单种子短测无法判断独立预演是否有额外收益，也无法判断收敛速度和最终策略表现。

## 直行航向与横向速度

在 `python -m supermimic.train_fast` 的原训练命令中追加以下参数。使用 `scripts/train.py` 时给参数名加 `supermimic.` 前缀。

```bash
--yaw-rate-std 0.5 --heading-hold-weight 0.5 --straight-lateral-weight 0.25
```

前一项沿用偏航角速度实验。后两项是独立的非负权重，默认均为 0，示例值仅用于首轮验证。要单独检验一项可将另一项设为 0。两项都作用于物理奖励和可微想象奖励，保留 Actor 原有观测尺寸。

- 直接速度指令要求纵向速度绝对值超过 0.1 m/s，侧向速度和偏航角速度绝对值均小于 1e-5。包含直线倒退，排除站立、侧移、主动转弯与航向控制模式。延迟恢复期间不扣分。
- 直行开始时锁定基座朝向，利用非航向控制模式下闲置的 `heading_target` 保存到回放。重置、指令重采样和延迟起立时刷新参考。想象起点沿用采集到的参考。航向误差按圆周上的最短角差计算，不会在跨越 ±π 时跳变。
- 航向保持代价为 `w_h × (1 − exp(−2(1 − cos(Δψ))/0.35²))`。横向代价为 `w_y × (1 − exp(−v_perp²/0.30²))`，其中横向速度投影到直行起始方向的法线。两项从任务奖励中扣除。
- `Train/straight_start_fraction` 统计纯直行指令在 Actor 想象起点中的占比，含尚处于延迟恢复的起点。连续随机采样几乎不会恰好得到纯直行指令，当前主要由主动重置提供。未开启主动重置时需检查这个指标。Actor 没有新增绝对航向输入，长期纠偏能力仍需实测。

运行 `python -m supermimic.benchmarks.expert_yaw` 可以复核 T800 行走池中各片段的基座与腰部净偏航。按片段等权平均，4 段正向直行的基座净偏航率为 +0.12°/s，全部 17 段为 −0.88°/s。每段先展开偏航角再用首尾差除以时长，不能用净值代表步态摆动幅度。弧线和原地转向共占行走池 7/17，按 75% 行走、25% 起立的比例折算约占全部专家样本的 30.9%。未改动专家库或判别器采样。

### 直行反馈与策略本身的直行能力

在仓库根目录的 mjlab 环境运行。播放默认关闭反馈。固定直行时可用以下命令，对比时去掉 `--straight-hold True`。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ckpt=runs/t800_flat_yaw05_20261226_215544/joint/actor_10000.pt
python scripts/play.py EngineAI-T800-AMP-Flat --checkpoint-file "$ckpt" \
  --command 1,0,0 --straight-hold True --num-envs 1 --start-mode standing
python -m supermimic.evaluation.straight --checkpoint "$ckpt" \
  --output "runs/straight_eval_$(date +%Y%m%d_%H%M%S)" --seeds 77 131 217
```

独立 MuJoCo 播放使用 `scripts/sim2sim.py` 的 `--straight-hold` 开关。无窗口固定直行会输出 `max_abs_lateral_m` 和 `forward_m`。控制器在 ONNX 网络外运行，需要可靠的基座平面位置与航向估计。每段直行记录起点和朝向，根据横向位移和航向误差修正侧向速度和转速，限制在 ±0.65 m/s 和 ±1 rad/s。倒退时翻转位移对应的转向修正。转弯、侧移、停止后重新直行会重新锁定基准线。仿真验证使用真值位姿，未验证实机定位误差。

T800 Flat 同一份偏航容差 0.5 的第 10000 轮权重，从站姿开始。每档 3 个评估种子，各 8 个环境，20 秒无推力，关闭观测噪声。两组各 72 次均未提前终止。表内偏移为每次最大绝对横向位移的均值，前进为沿初始方向的净位移。

| 目标速度 | 原策略偏移 | 开启反馈偏移 | 原策略前进 | 开启反馈前进 |
|---|---:|---:|---:|---:|
| 0.5 m/s | 3.71 m | 0.112 m | 5.25 m | 7.66 m |
| 1.0 m/s | 8.37 m | 0.139 m | 13.06 m | 17.98 m |
| 1.5 m/s | 9.47 m | 0.136 m | 20.60 m | 25.82 m |

训练可独立追加 `--straight-command-share 0.30`（默认 0）。预训练或回填后，训练分区普通速度指令重采样时按此概率保留纵向速度并将横向速度和偏航角速度置零。保留站立、航向模式、留出分区以及主动课程指定的目标。训练不注入播放反馈。比较策略本身时应使用评估输出的 `raw` 组，单独报告 `hold` 组。

## Flat 第一阶段训练效率对照

在 mjlab 环境从项目根目录运行 `bash scripts/flat_stage1.sh` 可复现六组训练和评估。也可追加组名，例如 `risk F3 F4`。每组目录的 `summary_77.json` 保存首次达标检查点、用时、首个检查点之后的平均吞吐量与最终成绩。

使用 `python -m supermimic.train_fast` 的 `--flat-skills`，或脚本入口的 `--supermimic.flat-skills`。仅适用于 AMP Flat。启用后与风险采样、独立预演、旧直行专项采样互斥。所有组从零初始化，预训练和续训回填使用原始指令，之后在下一次物理重置或指令重采样时生效。保留原起立池和回报重置机制。

| 组别 | 参数 | 训练分区的速度指令 |
|---|---|---|
| risk | `--reset-review-share .2 --wm-review-share .15 --review-share .30 --scenario-screen-every 50 --scenario-screen-batch 128` | 原失败风险组 |
| F0 | `--flat-skills off` | 原始分布 |
| F1 | `--flat-skills mix` | 20% 直线、20% 小幅纠偏、60% 原始分布 |
| F2 | `--flat-skills balanced` | 在 F1 的两种专项指令中，按速度档均匀抽样 |
| F3 | `--flat-skills tracking` | 专项速度档按 50% 均匀、50% 跟踪误差加权抽样 |
| F4 | `--flat-skills joint` | F3 加起立结果自适应重置、起立阶段想象采样 |

纠偏的侧向速度和角速度分别在 ±0.20 m/s 和 ±0.25 rad/s 内均匀抽样，受任务上限约束。专项纵向速度排除 ±0.1 m/s 静止区间，F2/F3 在前进、倒退方向分别按该方向速度上限的 25%、50% 划成三档。F3 以真实仿真基座局部平面速度误差和半倍偏航角速度误差的联合二范数为依据，截断至 [0.05, 2]，每个物理控制步按档计算均值并以 0.02 系数更新指数移动平均。留出环境、终止、超时和延迟起立步剔除。空档保留旧值。20/20/60 是抽取指令时的概率，实际占用帧数随持续时间和重置而变化。

统一 T800 Flat、种子 42、4090 环境、Actor 批量 4096、微批 2048、视野 48、500 轮世界模型预训练、共 5000 轮。统一奖励参数 `--yaw-rate-std .5 --heading-hold-weight .5 --straight-lateral-weight .25`，关闭间距屏障。每 1000 轮保存，按检查点的 training_wall_seconds 计时，包含预训练和运行时编译。首组可能有冷编译额外耗时，应同时报告稳定阶段吞吐。

训练完成后运行 `python -m supermimic.evaluation.flat_skills <各组目录>`。不启用直行反馈、外部推力或观测噪声。固定评估种子 77，20 条指令各 12 个站立起点和 48 个跌倒起点。跟踪合格需要存活 20 秒，按 1 秒窗口平均后的平面速度和偏航角速度 RMSE 分别不超过 0.30 m/s、0.30 rad/s，直行还要求最大横向偏移不超过 2 米。提前终止记为失败，连续误差均值仅统计存活轨迹。恢复要求 5 秒内连续 1 秒基座高度至少 0.8 米、倾角不超过 30 度且未终止。首次满足存活率 ≥95%、跟踪合格率 ≥60% 和恢复率 ≥50% 的检查点记为达标时间。未达标时不推算达标时间。

F4 同一策略联合训练行走和恢复。保持恢复环境比例，按恢复动作库时间分箱，训练分区每次恢复重置有 50% 采用原回报采样，50% 按各箱起立难度采样。每次重置只计一次，起立判据同评估（G1 高度为 0.55 米）。成功难度为 0.1 加 0.2 倍用时占比，失败难度为 1 减 0.4 倍最佳高度达成率与直立度的乘积。每 100 个控制步更新分布，加入 4 次难度 0.5 的先验，历史统计乘以 0.98。Actor 原有 40% 恢复配额中一半专采终止延迟计数为正的帧，缺样时回退到原恢复采样。WM 保持通用采样。F4 对 F3 衡量两项恢复改动的合计效果。

5000 轮用于比较早期学习。另报告 3 秒内起立率、失败计 5 秒的平均起立时间，以及起立成功、存活到 20 秒且最后 1 秒站稳的比例。48 个固定跌倒姿态来自训练库，只能衡量库内恢复能力。未达标组单独比较行走和恢复曲线。
