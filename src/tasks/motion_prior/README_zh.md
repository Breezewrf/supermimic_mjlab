# 未来两秒全身姿态与接触预测

本目录包含独立的监督学习流程：缓存准备、数据划分、MLP、训练恢复、评估与绘图。
无需启动仿真器或加载策略 checkpoint；数据来自已导出的 MotionBrick 全身关节状态。
此处的“全身姿态”指全部关节角；root 状态用于输入。

## 输入与输出

默认输入为 10 帧、50 Hz 的历史，包含当前帧及过去 9 帧，不使用未来帧。
每帧特征依次为：

```text
q[J], qdot[J], root_heading_linear_velocity[3],
root_body_angular_velocity[3], body_gravity[3], root_height[1]
```

29DoF 每帧 68 维，加文件名解析的三维 command，共 `10*68+3=683` 维。
不输入世界水平位置和绝对 yaw。世界竖直角速度与机身角速度不可混用。
线速度使用 heading 坐标，角速度及重力方向使用机身坐标；高度相对导出时的 ground_z。
特征构造可复用 `prepare.state_features()`，关节顺序以 checkpoint 的 joint_names 为准。

共享 MLP 为 `683 → 512 → 256 → 256`，SiLU 激活，随后分别输出：

| 输出 | 默认形状（B 为 batch） | 含义 |
|---|---|---|
| `joint_pos` | `[B,20,29]` | 未来 0.1、0.2、…、2.0 秒全部关节位置，rad |
| `contact_probability` | `[B,20,2]` | 对应时刻左右脚的接触概率，脚顺序 L/R |
| `time` | `[B,2]` | 左右脚各自下一次触地剩余时间，秒，范围 [0,2] |
| `target_probability` | `[B,2]` | 2 秒内是否有有效接触目标，区别于逐时刻接触概率 |
| `joint_vel`（可选） | `[B,20,29]` | 开启 `--predict-velocity` 后的关节速度，rad/s |

默认共 624 个输出；可选速度头增加 580 个输出。训练 forward 返回 logits，
调用 `model.predict()` 返回 sigmoid 概率。姿态以当前 q 加可学习残差输出。

行走时 time 指严格晚于当前帧的下一次触地，当前处于支撑并不自动赋值 0。
**已确认静止时，左右 target_probability 标签均为 1，time 标签均为 0**，
未来姿态及接触序列来自对应的站立参考数据。静止要求 command 为零、实际 root
线速度低于 0.05 m/s、机身角速度低于 0.1 rad/s，且双脚接触。
因此只有零指令、但仍在运动的状态不自动视为静止。
模型输出是回归/概率估计，标签的精确 0/1 不意味着网络数值输出也精确达到端点。

没有事件的 time 数值仅作为占位；应同时读取 target_probability，不能将占位 0 当作触地。

## Phase 条件化版本

此版本保留 10 帧历史与期望 command 输入，只加入时间/身体部位加权和 phase；不增加
FK、姿态差分或新的 velocity 奖励。`--predict-velocity` 仍默认关闭。

同脚相邻触地定义 `phase=(t-TD)/(next_TD-TD)`，离地对应实际支撑比例，不固定为 0.5；
左右脚独立，不固定周期为 0.6 秒。只接受恰有一个离地事件、周期 0.3～3.0 秒且事件可靠的
区间，不跨异常事件拼接周期。边界和异常区间不监督 phase；区间内保留质量/穿地 mask。
移动帧目标为 `[sin(2*pi*phase),cos(2*pi*phase)]`，确认静止目标为 `[0,0]`，移动但标签
无效的帧关闭监督。零向量没有相位角，应同时查看向量范数；标签仍是运动学候选值。

模型模式通过 `--phase-mode none|auxiliary|conditioned` 选择，默认 `none`：

- `none` 保留旧网络。
- `auxiliary` 增加 phase 监督头，姿态/接触头只读取原特征 h。
- `conditioned` 的姿态/接触头读取 h 与预测 phase，训练和推理都不输入真实 phase。

Phase head 为 `hidden → 128 → 84`，默认输出 `gait_phase_vec[B,21,2,2]`，覆盖当前及未来
0.1～2.0 秒。默认 h 为 256 维，conditioned 的姿态/接触头输入为 340 维；触地时间和目标
存在概率头保持读取 h。姿态/接触损失允许经过 phase 分支反传。在线无需额外接触输入或时钟。

新训练默认 locomotion 损失：前 0.6 秒权重 3，其余权重 1，按权重和归一化；腿/腰/臂
先组内平均，再以 0.6/0.15/0.25 组合。原接触、时间、目标概率损失仍分别乘 0.5/0.5/0.1。
Phase 向量 MSE 默认乘 0.1，当前时刻权重 1，其余沿用时间权重。
`--loss-preset legacy` 恢复原均匀姿态损失，`--phase-weight` 设置 phase 系数。
`--loss-config PATH` 支持 LossConfig JSON，例如：

```json
{"short_horizon_s": 0.6, "short_weight": 3.0, "body_weights": [0.6, 0.15, 0.25], "phase_weight": 0.1}
```

### 数据与标签检查

Phase 使用独立缓存 schema 2，原缓存不覆盖：

```bash
.venv/bin/python -m src.tasks.motion_prior.prepare --phase
.venv/bin/python -m src.tasks.motion_prior.phase \
  --cache outputs/motion_prior/cache_phase --plot
```

新增 `gait_phase.npy[T,2]`、`gait_phase_valid.npy[T,2]`。`diagnostics/phase_report.json`
记录各 command 的覆盖率、周期接受/拒绝原因及周期/支撑比例统计，`--plot` 保存接触/phase
对照图。可先用 `prepare --phase --limit 16 --output 独立目录` 检查小样本；为确保静止
片段入选，数量可能略超 16 段。

### 初始化与训练

```bash
.venv/bin/python -m src.tasks.motion_prior.train \
  --cache outputs/motion_prior/cache_phase \
  --output outputs/motion_prior/phase_conditioned \
  --phase-mode conditioned --phase-weight 0.1 \
  --init-checkpoint outputs/motion_prior/train_100k/best.pt \
  --epochs 10 --batch-size 4096 --eval-every-epochs 1 --device cuda:0
```

初始化拷贝主干、归一化和已有输出头；扩展的姿态/接触头新增 phase 列置零，初始姿态
预测保持原函数；phase head 新初始化。优化器与预算重建。初始化要求同源数据、有序 clip
集、command 分组划分、关节顺序、主干和时间网格一致；旧 checkpoint 缺少内嵌数据身份时，
需要其 `cache/metadata.json` 可读。不允许把子集缓存当作原全量缓存迁移。

完整续训使用 `--resume`，自动恢复 phase 模式和损失配置，结构/目标不允许静默变化；已有
优化器与预算参数规则不变。新 checkpoint 使用 version 2，保存 loss_config、phase_schema、
数据身份，加载器同时支持旧 version 1。旧 checkpoint 缺少 loss_config 时按原损失恢复。

对照实验保持初始化、划分、损失、采样量一致，只改变 `none/auxiliary/conditioned` 和输出目录。

### 评估、回放与 velocity 集成

```bash
.venv/bin/python -m src.tasks.motion_prior.evaluate \
  --checkpoint outputs/motion_prior/phase_conditioned/best.pt \
  --cache outputs/motion_prior/cache_phase --split test
.venv/bin/python -m src.tasks.motion_prior.visualize \
  --predictions outputs/motion_prior/phase_conditioned/evaluation_test/predictions.npz
```

新增指标包括短期/分组姿态误差、phase 圆周误差（cycles，0.01 对应 3.6 度）、左右脚和各
时刻误差、静止向量范数、有效覆盖率、相邻窗口对齐时刻的向量 MSE，以及 0.1 秒网格接触
切换 F1。跨窗口一致性仅评估，不加入损失。评估还置零 phase、在 batch 内循环错配 phase，
报告姿态预测变化和 MAE，用于判断是否依赖 phase；这不是有真值的反事实动作评估。
`selection_score` 使用保存的实际损失配置，仅用于相同配置内选 best，不跨损失配置排名。
训练日志增加 phase head 总梯度范数、姿态头 phase 输入列梯度范数，不是独立损失梯度分解。

训练、评估、回放和 velocity prior 加载共用模型构造入口。新 prior 可直接传入 velocity 的
`--motion-prior-checkpoint`，内部预测 phase 后返回前六组姿态；部署 Actor 和现有奖励调度
不变。Velocity 运行组件中的 `phase` 是目标执行步数，与 `gait_phase_vec` 不同。

## 一、准备全量缓存

从仓库根目录执行：

```bash
.venv/bin/python -m src.tasks.motion_prior.prepare

# 中断后继续，源文件或质量参数改变时要求新目录。
.venv/bin/python -m src.tasks.motion_prior.prepare --resume
```

默认源目录 `outputs/motionbrick_joint_states_combined`，默认缓存
`outputs/motion_prior/cache`。也可用 `--dataset`、`--output` 指定位置。
`--limit 128` 均匀选取代表片段，并额外确保零指令及低速斜移片段入选，因此数量可能略大于 128。

缓存使用可 mmap 的 `.npy` 数组，不重复存储每个样本的历史和未来窗口，也不在每个 batch
重新解压 NPZ。保留所有源片段；质量问题屏蔽相应标签，不删除关节轨迹：

- 接触序列：屏蔽 contact_ambiguous、penetration，以及疑似异常事件附近的标签。
- 同脚相邻触地间隔短于 `--min-stride-s 0.3`：标记相邻两次事件，不跳到再下一次事件补目标。
- 间隔超过 `--max-stride-s 3.0`：区间内的接触与时间标签暂不监督。
- 姿态及可选关节速度继续使用源数据。

metadata.json 记录来源指纹、每段帧范围、质量统计和完成状态。每 25 段先 flush 数组、
再提交完成标记；中断时尚未提交的片段会重做。缓存不修改原始导出数据。

## 二、训练

```bash
.venv/bin/python -m src.tasks.motion_prior.train \
  --cache outputs/motion_prior/cache \
  --output outputs/motion_prior/train_epochs \
  --epochs 10 --batch-size 4096 --eval-every-epochs 1
```

默认 device=auto，有 CUDA 时使用 cuda:0，否则 CPU。可显式指定 `--device cpu` 或 `cuda:0`。
CPU 默认使用 4 个 PyTorch 线程，`--threads` 可调整。不会自动安装依赖或启动外部任务。

### Epoch 定义与训练预算

训练时长现在默认使用 `--epochs 10`，也可指定小数，例如 `--epochs 0.5`。
由于采样有放回、并额外采样静止片段，这里是**等效采样 epoch**：

```text
N_train = 所有训练片段中有完整历史和未来的窗口起点总数
epoch = 累计采样数 / N_train
target_steps = ceil(epochs * N_train / batch_size)
```

当前全量缓存、默认 history/horizon 和 seed=42 对应 `N_train=11,455,212`。
因此相同 epochs、不同 batch 的总采样量近似相同；保持完整 batch，最后最多超出
`batch_size-1` 次采样。这里不保证每个窗口都被无重复遍历，原来的均衡/静止采样保持不变。
默认 10 epochs 是新的时长默认值，不再表示旧默认的 10,000 步。

| batch size | 40 epochs 对应更新数 |
|---:|---:|
| 4096 | 111,868 |
| 8192 | 55,934 |
| 16384 | 27,967 |

原来的 `100000 步 × batch 4096` 约为 35.76 epochs。
`--steps` 保留兼容，与 `--epochs` 互斥，内部 step 仍用于优化器、TensorBoard 横轴和 checkpoint。
`--eval-every-epochs 1` 在每次跨越整 epoch 后验证，支持小数间隔，最终 batch 也会验证。
epoch 模式默认每 1 epoch 验证；旧 step 模式默认每 500 步验证。
可以显式用 `--eval-every` 指定步数间隔，但不能与 `--eval-every-epochs` 同时使用。

按完整 clip/command 分组固定划分训练、验证、测试，约 80/10/10；同一个 command 的多个
片段始终进入同一集合。唯一零指令片段固定放在训练集，其评估明确标为训练诊断，
不能当作独立静止泛化结果。只用训练片段计算并冻结归一化统计。

采样先均匀选训练 clip，再均匀选有完整历史和未来的当前帧；约 5% 的采样槽位
额外从零指令片段抽取。历史不越过 clip 起点，未来 2 秒不越过终点。

旧版及 `--loss-preset legacy`（phase 关闭）的损失为；新版默认加权定义见前面的 Phase 章节：

```text
L = pose_Huber
  + 0.25 * optional_velocity_Huber
  + 0.50 * contact_BCE
  + 0.50 * normalized_time_Huber
  + 0.10 * target_probability_BCE
```

位置和速度按训练集标准差归一化，标准差下限分别为 0.05 rad、0.2 rad/s；
时间除以预测范围；分类和时间损失按有效标签数归一化，空 mask 的损失为 0。
pose/velocity 使用全部关节，评估另行拆分腿、腰、手臂。
AdamW 默认学习率 3e-4、weight decay=1e-4，梯度范数裁剪至 1。

输出包括 `run.json`、`split.json`、`metrics.jsonl`、`last.pt` 和 `best.pt`。
best 按独立验证集上同一定义的综合损失选择，测试集不参与选择。

### TensorBoard

训练默认开启 TensorBoard，事件文件写入实验目录的 `tensorboard/`。
`--log-every 50` 控制训练窗口记录间隔，验证间隔可按上述 epoch 或 step 配置。
可用 `--no-tensorboard` 关闭事件记录，JSONL 日志仍保留。
依赖位于项目的 `logging` 可选依赖组中；当前环境已安装，无需另装 TensorFlow。

```bash
.venv/bin/python -m tensorboard.main \
  --logdir outputs/motion_prior/train_epochs/tensorboard \
  --host 127.0.0.1 --port 6006
```

浏览器打开 http://127.0.0.1:6006 ，建议使用 Step 作为横轴：

| 标签 | 内容 |
|---|---|
| `train/loss`、`train/position`、`train/contact`、`train/time` | 每个记录窗口内的平均训练损失 |
| `train/target_probability`、`train/velocity` | 目标概率与可选速度损失；速度头未开启时后者为 0 |
| `train/grad_norm`、`train/grad_norm_max` | 裁剪前梯度范数的窗口均值、最大值 |
| `train/lr`、`train/samples_seen` | 学习率和累计采样数 |
| `train/sampling_passes_equivalent` | 累计采样数 / 训练集可用锚点数；有放回采样，不等于完整 epoch |
| `train/epoch`、`validation/epoch` | 当前等效 epoch；TensorBoard 横轴仍是 optimizer step |
| `validation/selection_score`、`validation/losses/*` | 固定验证集上的综合损失与各损失项 |
| `validation/pose_mae_rad`、`validation/copy_current_pose_mae_rad` | 姿态误差与保持当前姿态的基线 |
| `validation/contact/*`、`validation/target_probability/*` | 接触序列和接触目标有效性的分类指标 |
| `validation/time_mae_ms`、`validation/time/*` | 触地时间总体及左右脚误差 |
| `validation/horizon/*`、`validation/joints/*` | 0.1～2.0 秒各时距、各关节误差 |
| `train_snapshot/*` | 原 metrics.jsonl 中验证时刻最后一个训练 batch 的快照 |

训练窗口均值保存在 `train_metrics.jsonl`；验证和历史单批次快照继续写入 `metrics.jsonl`。
旧训练没有窗口日志时，不能恢复不存在的逐步损失或窗口平均值，因此历史 `train_snapshot`
与新增的 `train` 分开显示。回填保留原 optimizer step，事件墙钟时间表示导入时间。

无需继续训练也可以导入已有 JSONL：

```bash
.venv/bin/python -m src.tasks.motion_prior.tensorboard --run outputs/motion_prior/train_epochs
```

导入及恢复训练时，会清除旧事件在 TensorBoard 中的显示，再按 JSONL 重建历史，
重复步骤采用最后记录；从旧 checkpoint 恢复时，只重建其步数以内的历史。
此操作不删除 JSONL 或旧事件文件。不要在同一个实验仍在训练时另行启动回填命令。
事件文件与恢复时的衔接已有测试覆盖。

继续训练时保持 cache、模型、batch、seed 和优化器参数一致；`--epochs` 是累计总 epoch，
不是额外增加的 epoch：

```bash
.venv/bin/python -m src.tasks.motion_prior.train \
  --cache outputs/motion_prior/cache --output outputs/motion_prior/train_epochs \
  --epochs 20 --batch-size 4096 --eval-every-epochs 1 \
  --resume outputs/motion_prior/train_epochs/last.pt
```

checkpoint 保存归一化、模型配置、关节顺序、数据划分、来源指纹、优化器、步数及随机数状态，
并增加 samples_seen、epoch 和 training_budget。旧 checkpoint 没有这些字段时，根据
`step*batch_size/N_train` 恢复进度，可以用 `--epochs` 继续旧的 step 模式实验。
新预算必须大于已经完成的进度。恢复训练不改变原 batch size 限制。
更改模型/数据/优化器配置时选择新实验目录。小型 CPU 测试验证了恢复与连续训练的参数逐元素一致。

## 三、独立测试与绘图

```bash
.venv/bin/python -m src.tasks.motion_prior.evaluate \
  --checkpoint outputs/motion_prior/train_epochs/best.pt --split test

.venv/bin/python -m src.tasks.motion_prior.visualize \
  --predictions outputs/motion_prior/train_epochs/evaluation_test/predictions.npz
```

评估默认输出到 checkpoint 同目录的 `evaluation_test/`；重复评估使用新的 `--output`。
默认最多 4,096 个确定性样本；`--max-samples 0` 遍历该 split 的全部评估锚点。
报告实际样本数、有效标签比例、每个关节/身体部位/未来时刻及各 clip 的误差，
触地时间 MAE 和接触分类指标，同时比较“未来姿态始终保持当前 q”的基线。
时间误差只在有有效接触目标时计算，完整观察范围内的无事件样本参与目标概率监督。

`metrics.json` 与 `predictions.npz` 来自同一次评估，后者保存 8 个分散选取的样本及其目标、
mask、command、全局缓存帧索引。用 `--example 0..7` 查看其他预测。
图中接触曲线仍是运动学候选标签，接触 F1 不代表动力学接触准确率。

### MuJoCo 对比播放

`play.py` 使用原生 MuJoCo 窗口播放同一预测窗口的参考动作和 MLP 输出：

```bash
.venv/bin/python -m src.tasks.motion_prior.play \
  --checkpoint outputs/motion_prior/train_epochs_40/best.pt \
  --clip locomotion_vx_1_vy_0 --start-time 2 --speed 0.5 --loop
```

灰色为参考，蓝色为预测；默认并排，添加 `--overlay` 可半透明重叠对比。
脚底圆点由接触标签/概率着色：绿=接触，红=摆动，参考标签无效时为灰色。
圆点不表示 MuJoCo 测得的接触力。窗口显示锚点、未来时间、关节误差和左右脚下一次触地时间。
参考时间标为 masked/none 时，该事件没有有效监督目标。

| 按键 | 操作 |
|---|---|
| Space | 暂停/继续 |
| 左右箭头 | 暂停并前后单步，每步 1/50 秒 |
| R | 回到当前两秒窗口的起点 |
| N / P | 当前 clip 的锚点向后/向前移动两秒，重新预测 |

每个锚点只使用其当前及过去的历史做一次预测，随后播完整个两秒序列。
显示时将 0.1 秒间隔的预测关节角线性插值到 50 Hz，t=0 的关节角来自当前观测。
0～0.1 秒的接触显示沿用第一个预测概率，因为网络没有输出 t=0 的接触概率。
播放到末尾默认暂停；`--loop` 重复同一个预测窗口，不会偷偷滚动预测来掩盖远期误差。
`--start-time` 会裁剪到同时有完整历史与未来的有效范围。不传 --clip 时选择首个测试片段。
终端摘要会标明片段所属 train/validation/test，以及本次加载的 checkpoint 步数。
训练中保存的权重更新后，重启播放器即可加载新版本。

**这是运动学验证。当前网络只预测关节角，两台机器人都借用同一条参考未来 root 轨迹，
并将水平位置平移到锚点附近。参考 root 不参与 MLP 未来预测输入。**
脚部位置误差、左右脚摆动、关节配合及预测接触与姿态是否一致可以通过播放检查；
该播放没有执行控制器或推进物理，不能据此证明预测动作能够稳定站立或行走。

不打开图形窗口也可以验证全部 101 个 MuJoCo 姿态，并保存本次窗口：

```bash
.venv/bin/python -m src.tasks.motion_prior.play \
  --checkpoint outputs/motion_prior/train_epochs_40/best.pt \
  --clip locomotion_vx_-0.2_vy_-0.2 --headless \
  --save outputs/motion_prior/play_review/slow_walk.npz
```

导出 NPZ 包含 50 Hz 的预测/参考关节角、共用 root、接触概率/标签和有效 mask；
同名 JSON 包含 checkpoint、锚点、来源片段、误差、左右触地时间和显示假设。
图形播放需要在有桌面显示权限的环境执行；MLP 默认使用 CPU 推理。
本次已用真实 checkpoint 完成无窗口验证与 6 秒原生窗口播放，3 项测试覆盖固定锚点
单次推理、未来帧对应、插值、MuJoCo 关节顺序、root 对齐和接触标记。

## 推理接口

```python
import torch
from src.tasks.motion_prior.evaluate import load_model

model, checkpoint = load_model("outputs/motion_prior/train_epochs/best.pt", "cpu")
# history: [B,10,68]，原始物理量，按上述特征顺序；command: [B,3]。
with torch.no_grad():
  prediction = model.predict(history, command)
q_future = prediction["joint_pos"]
contact_future = prediction["contact_probability"]
left_right_time = prediction["time"]
```

此接口不依赖动作库或仿真器。部署时需要提供同定义的状态特征；本实现不接入 actor/reward。

## 测试

```bash
.venv/bin/python -B -m unittest src.tasks.motion_prior.tests.test_budget src.tasks.motion_prior.tests.test_pipeline src.tasks.motion_prior.tests.test_tensorboard -v
```

覆盖因果窗口与边界、静止正标签及零时间、零指令运动状态、command 分组划分、
训练集归一化、异常事件屏蔽、heading 不变性、全部输出/可选速度头、空 mask、
模型保存恢复、缓存恢复及来源变更拒绝，以及优化器恢复与连续训练的一致性。

## 本次实现验证

已为 4,951 段、14,857,951 帧准备全量缓存（约 3.97 GiB）。质量标记包含 187 个过短
同脚触地间隔及 84 个超过 3 秒的间隔，原始关节轨迹仍参与姿态监督。

实际短训练保存在 `outputs/motion_prior/full_smoke/`：CPU、4 线程、batch=256，
先运行 500 步，再从 last.pt 恢复到累计 600 步。划分为训练 3,961 段、验证 495 段、
测试 495 段。该次 CPU 短训练时沙箱内 CUDA 不可见；后续已在沙箱外验证 GPU 正式训练，见下节。

独立测试报告 `outputs/motion_prior/full_smoke/test_report/metrics.json` 使用 4,096 个
确定性采样点，来自全部 495 个测试片段：

| 指标 | 结果 |
|---|---:|
| 全身关节位置 MAE | 0.0563 rad |
| 保持当前姿态基线 MAE | 0.1184 rad |
| 接触序列 F1 | 0.909 |
| 下一次触地时间 MAE | 116.9 ms |
| 未来 0.1 / 0.5 / 1.0 / 2.0 秒的姿态 MAE | 0.0297 / 0.0531 / 0.0569 / 0.0710 rad |

这是短训练的接口与学习能力验证，不是收敛或物理可执行性结论。
唯一静止片段的训练诊断时间 MAE 为约 79 ms；其监督目标为 0，但连续回归输出并未精确为 0。
接触与目标有效性分类在该静止诊断上均正确，不将此结果作为独立泛化指标。

`test_report/predictions.npz` 与报告来自同一次评估；`predictions.png` 展示其中第 3 号样本，
可通过上述绘图模块切换其他样本。新流程 8 项测试加现有提取器 8 项测试共 16 项通过，
Ruff 与 git diff --check 通过。完整训练可直接使用前述默认训练命令。

## 首轮 GPU 正式训练

GPU 为 NVIDIA GeForce RTX 4090 Laptop GPU（16 GiB）。沙箱外已验证 CUDA；
沿用 `outputs/motion_prior/train/` 中的第 5,000 步 checkpoint，恢复至累计 10,000 步。
batch=1024、lr=3e-4、weight decay=1e-4、seed=42，模型和划分不变；每 500 步用
2,048 个固定验证样本评估。最佳和最后 checkpoint 均为第 10,000 步。

```bash
.venv/bin/python -m src.tasks.motion_prior.train \
  --cache outputs/motion_prior/cache --output outputs/motion_prior/train \
  --steps 10000 --batch-size 1024 --eval-every 500 --validation-samples 2048 \
  --device cuda:0 --threads 4 --resume outputs/motion_prior/train/last.pt
```

以上是本次已执行的恢复命令；继续训练需将累计 --steps 改为大于 10,000。
沙箱内 GPU 不可见时，应在具有 GPU 访问权限的运行环境执行。

独立测试报告位于 `outputs/motion_prior/train/test_report_10000/metrics.json`，
使用 495 个留出片段中的 4,096 个确定性采样点：

| 指标 | 结果 |
|---|---:|
| 全身关节位置 MAE | 0.03955 rad |
| 保持当前姿态基线 MAE | 0.11838 rad |
| 接触序列 F1 | 0.9516 |
| 下一次触地时间 MAE | 86.55 ms |
| 未来 0.1 / 0.5 / 1.0 / 2.0 秒姿态 MAE | 0.02065 / 0.03500 / 0.04022 / 0.05008 rad |

`training_curves.png` 对应 metrics.jsonl 中的验证过程；`test_report_10000/predictions.png`
对应同目录 predictions.npz 的第 3 号样本。静止训练诊断时间 MAE 约 41.8 ms，其标签仍为 0。
这是首轮正式训练结果，尚不表示物理可执行性，接触指标依然以运动学候选标签为参照。

## 收敛检查与 TensorBoard 续训

为检查后段趋势，在相同配置下从 10,000 步继续至 20,000 步，并启用实时 TensorBoard。
已有 0～10,000 步验证指标和训练快照已回填；窗口训练指标从 10,050 步开始记录。

| 验证指标（固定 2,048 点） | 10,000 步 | 20,000 步 |
|---|---:|---:|
| 姿态 MAE / rad | 0.04006 | 0.03849 |
| 综合选择损失 | 0.13020 | 0.12031 |
| 接触 F1 | 0.9496 | 0.9539 |
| 触地时间 MAE / ms | 85.95 | 84.53 |

后 10,000 步姿态误差仍改善约 3.94%，最后 5,000 步改善约 1.60%，表明接近平台但仍在学习。
当前训练按累计步数停止，没有自动早停或学习率衰减，不能仅凭到达 20,000 步声称完全收敛。
应结合固定验证集的多次评估、远期误差、不同关节/指令表现判断；随机梯度不为零本身也不证明未收敛。
当前 best.pt、last.pt 已更新为第 20,000 步；test_report_10000 保留为上一阶段测试记录。
