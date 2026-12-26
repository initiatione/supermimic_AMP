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

## 实现范围

- V1 从两只脚的 site 向上遍历到公共祖先，按碰撞掩码与排除表选择左右腿几何对。球、胶囊用线段距离，盒体使用分离轴下界、内接胶囊及对侧线段的 8 点采样。每步代价为 `dt × weight × clamp(1 − gap/margin, 0, 3)`，在延迟恢复阶段乘恢复系数。只在 Actor 目标扣除折扣加权代价。Critic 目标和 AMP 奖励定义不变。新增机型需先支持现有 AMP 任务和左右脚 site，校准阈值。暂不支持腿部 mesh 或全身间距屏障。
- V2 以地形列、难度三档、主要速度指令方向和恢复阶段分组。训练环境提供终止次数和步数，每步衰减 0.999。利用已有想象轨迹计算生存风险和延迟恢复占比，取较大值，每轮衰减 0.99。按 Beta 后验抽样，把每步终止率换算为视野内风险。优先级为 0.01 + 0.65 × 仿真风险 + 0.35 × 想象风险。采样在原有的正常与恢复分组内完成，保留命令时长和训练集限制。设为 0.5 时各组约一半均匀抽样，另一半按候选起点的场景优先级有放回采样。此设计复用已访问的训练场景，对未见地形没有独立筛查能力。环境重置、地形升级和 WM 数据采样保持原规则。
- V3 联合上述两项。V3-Speed 额外降低后期 WM 更新次数。记录 TensorBoard 的 `Train/clearance_cost`、`Train/scene_predicted_risk`、`Train/scene_bins_seen` 和 `Train/wm_batches`。场景计数仅统计近期有训练数据的分组。

## 验证与选型

`python -m unittest discover -s supermimic/tests -v` 可检查参数、梯度、采样隔离和超时。CPU 短程验证仅检查训练接线。按 MuJoCo 原始 XML 和全部 WalkandRun、Recovery 帧计算左右腿最小间距，G1 在 5 cm、T800 在 3 cm 下共 19,986 帧阈值分类与 mj_geomDistance 一致。盒体距离为近似值，未覆盖策略生成的全部姿态。

首轮使用种子 42，在相同物理场景和初始状态下分别比较等交互量、等墙钟时间的策略。每 1000 轮检查实际地形暴露和开销。按地形等权汇总 20 秒行走存活率、速度 RMSE、自碰撞步占比，以及 5 秒内连续 1 秒满足该机型相对地面高度与直立要求的起立率。失败计入分母，超时与重置后帧分开处理。固定评估入口当前绑定 G1 Flat，Rough 需要独立的物理评估。不能用想象回报或判别器分数替代评估。待确认困难场景收益和训练代价后再扩至多个种子。
