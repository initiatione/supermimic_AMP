# SuperMimic 训练性能验证

## 迁移来源

对照 [PartyMimic b883605](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/src/partymimic) 的实现，保留本项目的 T800 奖励、终止条件、动作尺度、优化器参数分组和权重衰减。许可见 [PartyMimic.MIT](../supermimic/licenses/PartyMimic.MIT)。

| 上游实现 | 本地实现 | 适配 |
|---|---|---|
| train.py 的 policy_step 和 critic_fit | core/fast.py、core/task_model.py | Actor 保留末步 bootstrap 的梯度，Critic 拟合数据脱离计算图。Rough 同一步复用 context |
| objective.py 的 loop_cumprod | core/imagination.py | 开启图捕获且 continuation 需要梯度时逐步相乘，保留零点梯度 |
| optim.py 的 MuonAdam | core/optimizers.py | 用设备标量更新 Muon 学习率，支持旧优化器状态恢复。使用 PyTorch 内部的 Muon 正交化和尺度函数，升级 PyTorch 后应重跑测试 |
| train.py 的分区捕获 | train_fast.py、core/cuda_graph.py | 每个 WM minibatch 重放一次，Actor 和 Critic 独立捕获。Critic 的 Python 归一化计数在图外推进，日志保留所有 WM 更新的均值 |

本地另外实现了多步编译、按有效 batch 预分配微批输出、按需省略动作副本和分阶段计时。单步编译仍是默认设置。多步编译可能增加冷启动时间及显存用量。多步长度也控制激活检查点的分段长度。

## 复现

使用已配置的 mjlab 环境，在仓库根目录运行。为每次测试选择新输出目录。下面两组短跑分别测量细分耗时和图回放。两者均使用 1 轮 WM 预训练，随后跳过 5 次更新并统计 20 次更新。训练脚本每次更新记录一次日志，包含同步开销。短跑只用于验证性能与执行路径。

```bash
python -m unittest discover -s supermimic/tests

python -m supermimic.benchmarks.training --output runs/p0_profile --microbatches 1024 -- \
  --task EngineAI-T800-AMP-Rough --num-envs 512 --batch-size 4096 --horizon 48 \
  --utd 0.2 --compile-chunk 2 --profile-stages

python -m supermimic.benchmarks.training --output runs/p0_graph --microbatches 1024 -- \
  --task EngineAI-T800-AMP-Rough --num-envs 512 --batch-size 4096 --horizon 48 \
  --utd 0.2 --compile-chunk 2 --cuda-graphs
```

用相同参数去掉 `--cuda-graphs` 和 `--profile-stages` 得到对照。比较编译粒度时单独替换 `--compile-chunk 1`、`2` 或 `4`。测试显存上限时单独替换 `--microbatches 2048`。不同微批可能改变随机噪声与样本对应关系。固定种子也不能保证训练轨迹相同。

## 指标口径

- 每个子目录的 `benchmark.json` 保存命令、区间总更新数除以总耗时、平均墙钟毫秒数及各段计时中位数。检查同级日志中的 `graph_wm`、`graph_actor`、`graph_critic`。请求图回放时，测量窗口内任一区域未捕获都会使基准失败。
- `--profile-stages` 仅用于关闭 CUDA Graph 的 CUDA 运行。WM 前向、反向、裁剪、Adam、Muon 及 Actor 前向、反向、优化器时间均按每轮更新累加，以毫秒记录。Actor 前向包含想象、FK 和奖励。各子项已包含在主阶段耗时内。
- `peak_allocated_mib` 与 `peak_reserved_mib` 是 PyTorch 进程内累计峰值，包含启动阶段。Warp、显示服务等额外显存以系统监测为准。
- 训练时也可通过 scripts/train.py 的 `--supermimic.compile-chunk`、`--supermimic.cuda-graphs` 和 `--supermimic.profile-stages` 配置。显式 CUDA Graph 与 reduce-overhead 模式互斥。

## T800 Rough 实测

RTX 5080 Laptop 16 GB，mjlab 环境，PyTorch 2.15.0+cu132，BF16，Muon，seed 42。512 个仿真环境，UTD 0.2，Actor batch 4096，Horizon 48。每轮采集 2560 条真实转移，世界模型执行 10 次 batch 2048 的 8 步更新。所有对照均从随机初始化开始。共运行至 update 14，排除 1 次 WM 预训练和 5 次训练更新，统计 update 7–14。每组独立进程，表中单轮耗时为平均墙钟时间，Actor 和 WM 为 CUDA Event 中位数。峰值仅计 PyTorch 已分配显存。

| 代码 | 编译步数 | 微批 | 分区图 | 单轮 ms | 更新/s | Actor ms | WM ms | 峰值 MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 修改前工作区 | 1 | 1024 | 关 | 1055.1 | 0.948 | 482.7 | 320.4 | 4360 |
| 本次 | 1 | 1024 | 关 | 960.5 | 1.041 | 398.8 | 318.3 | 4091 |
| 本次 | 2 | 1024 | 关 | 929.4 | 1.076 | 362.4 | 321.6 | 3600 |
| 本次 | 2 | 1024 | 开 | 893.3 | 1.119 | 331.0 | 318.3 | 3967 |
| 本次 | 2 | 2048 | 关 | 880.4 | 1.136 | 312.3 | 322.1 | 5235 |
| 本次 | 2 | 2048 | 开 | 848.4 | 1.179 | 294.9 | 312.7 | 5609 |

两组分区图在测量窗口内的三个捕获标记均为 1。各组最终 Critic 归一化计数均为 2,609,152，即 13 × 49 × 4096。另一次细分计时运行使用两步编译、2048 微批、关闭图回放，排除首次编译后共 9 次更新。WM 每轮中位数 321.7 ms，其中前向 75.0 ms、反向 157.4 ms、Muon 87.5 ms、Adam 0.8 ms、梯度裁剪 1.3 ms。各项独立取中位数。

与修改前对比，最快组合的更新吞吐提高约 24.4%，单轮耗时下降约 19.6%。单独在两步编译、2048 微批上开启分区图的吞吐增益约 3.8%。这些数据来自短跑，不能推断收敛速度、起立成功率或地形泛化能力。为避免影响其他 GPU 和任务，保留默认单步编译与关闭图回放的配置。

下面的参数可追加到现有 `scripts/train.py EngineAI-T800-AMP-Rough` 命令中。保留现有训练的环境数、UTD、有效 batch、想象长度和预训练轮数。显存不足时可先将微批降至 1024。

```text
--supermimic.actor-microbatch=2048 --supermimic.compile-chunk=2 --supermimic.cuda-graphs=True
```

## 世界模型批量 Muon 实验

`--wm-batch-muon` 按设备、数据类型和形状分组，仅合并世界模型中有梯度的同形权重。每个矩阵独立归一化并保留各自的动量。Newton–Schulz 迭代使用 BF16 批量矩阵乘，设备学习率路径通过 addcmul 更新参数。Actor 和 Critic 的优化器沿用原路径。默认关闭，scripts/train.py 对应参数为 `--supermimic.wm-batch-muon=True`。

两组均使用上表的 2048 微批、两步编译、分区图、512 环境、Horizon 48 及有效 batch 4096。各自从随机初始化运行至 update 26，排除 1 次 WM 预训练和 5 次更新，统计 update 7–26。两组均完成 25 次 Actor 更新，测量段内三张图均处于回放状态。

| WM 优化器 | 平均单轮 ms | 单轮标准差 ms | WM 中位数 ms | 更新/s | PyTorch 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| 逐矩阵 | 848.72 | 11.10 | 312.14 | 1.1783 | 5609 |
| 批量 | 845.05 | 10.40 | 309.80 | 1.1834 | 5609 |

单次对照的吞吐差为 0.43%，每组仅 20 次连续更新，尚不能确认稳定收益。单独对两个 2048 × 2048 权重使用固定随机梯度，各预热 5 次后交替执行 100 次图回放，最终参数最大绝对差约 1.86e-9。该误差只描述固定梯度测试。

```bash
python -m supermimic.benchmarks.training --skip 5 --measure 20 --microbatches 2048 \
  --output runs/muon_batch -- --task EngineAI-T800-AMP-Rough --num-envs 512 \
  --batch-size 4096 --horizon 48 --utd 0.2 --compile-chunk 2 --cuda-graphs --wm-batch-muon
```

复现对照时替换输出目录并使用 `--no-wm-batch-muon`。

## 环境采集与显存

默认路径复用每步任务元数据以及打包后的前后物理状态。世界模型更新结束后立即释放采样窗口，训练图全部捕获后清理一次预热缓存，给 Warp 留出显存。旧基准中 PyTorch 已分配峰值约 5609 MiB，本次相同训练尺寸下约 5149 MiB。系统还要为 Warp、显示服务和其他进程分配显存。

两个实验开关均默认关闭，可分别测试。

- `--collection-graphs` 捕获策略归一化、推理及世界模型统计更新。统计量使用设备端计数，终止帧按掩码排除。探索噪声、采样器与 Replay 写入仍在图外。
- `--physics-graph` 复用 mjlab 的单步 Warp 图，每个子步单独重放传感器更新图。仅支持内置关节位置控制和已检查的传感器更新方式。每个控制周期写入一次位置目标，物理引擎在每个子步继续计算伺服力。终止、奖励、重置、地形感知和观测更新按 mjlab 1.2 的顺序在图外执行。参见 [mjlab 许可](../supermimic/licenses/mjlab.Apache-2.0)。

曾尝试将整个控制周期的四次 Warp 求解捕获为一张图，在 16 GB 显卡上回放时显存不足。已移除该实现。分区路径也曾遇到内存不足，缩短采样窗口生命周期后重新测试。显存紧张时优先使用 1024 微批。

```bash
python -m supermimic.benchmarks.physics
python -m supermimic.benchmarks.training --skip 5 --measure 20 --microbatches 2048 \
  --output runs/collection_split -- --task EngineAI-T800-AMP-Rough --num-envs 512 \
  --batch-size 4096 --horizon 48 --utd 0.2 --compile-chunk 2 --cuda-graphs \
  --collection-graphs --physics-graph
```

物理回归测试在 32 个环境中复用同一初始状态和动作序列，对照 5 个无地面接触的控制周期。动作、时间、接触历史和足端计时要求完全一致。位置、速度及加速度的绝对容差分别为 1e-5、1e-4 和 1e-2。另在两批共 10 个指定环境上强制超时，校验终止快照、episode 编号及重置后步数。该测试没有验证长时间接触轨迹的一致性。

### 采集对照结果

使用 512 环境、Actor batch 4096、Horizon 48、微批 2048、两步编译、训练端三张图及逐矩阵 Muon。四个独立进程按双开、全关、仅策略与统计、仅传感器的顺序运行。各组测量 update 7–26，共 80 次更新。每组均完成 25 次 Actor 更新并保存 checkpoint，所请求的图在测量区间均处于捕获状态。最终 Actor、WM 输入及 Critic 归一化计数分别为 99328、74752、5017600。

| 采集端新增图 | 采集中位数 ms | WM 中位数 ms | 平均单轮 ms | 更新/s | PyTorch 已分配峰值 MiB |
|---|---:|---:|---:|---:|---:|
| 全关 | 191.2 | 331.2 | 897.8 | 1.114 | 5149 |
| 仅策略与统计 | 177.1 | 317.0 | 868.0 | 1.152 | 5149 |
| 仅传感器 | 180.1 | 314.6 | 858.5 | 1.165 | 5149 |
| 同时开启 | 198.5 | 358.1 | 953.8 | 1.048 | 5149 |

同期 WM 中位数在 314.6 至 358.1 ms 之间变化。各组只测一轮，无法把墙钟差异全部归因于采集图。这四组没有超过此前 848.4 ms 的最好短跑成绩。保留默认采集方式，允许分别启用实验路径。
