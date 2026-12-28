# G1 速度追踪控制器

输入 `(vx, vy, wz)`，输出关节位置控制动作。本文用 **G1 29DoF · MotionBrick180 · Command 4D P16 · 全身姿态奖励** 作为复现基线。
控制频率 50 Hz。前进和侧移速度使用机器人仅保留 yaw 的朝向坐标系，单位 m/s。偏航角速度取世界系 z 分量，单位 rad/s。

| 目标 | 从这里开始 |
| --- | --- |
| 只有速度策略，想看效果 | [播放与评估](#播放与评估) |
| 从预训练模型复现 | [准备训练输入](#准备训练输入) → [生成两张表](#生成两张表) → [启动联合训练](#启动联合训练) |
| 理解策略怎么学 | [算法框架](#算法框架) · [训练与梯度](#训练与梯度) · [奖励与相位](#奖励与相位) |
| 比较其他配置或接续训练 | [训练模式](#训练模式) · [日志与续训](#日志与续训) · [常见问题](#常见问题) |

## 算法框架

```mermaid
flowchart TD
  subgraph policy["策略 · 实线为数据流"]
    R["未来 10 帧参考特征"] --> M["Motion encoder"]
    C["速度指令"] --> G["步态表 → 周期与支撑比例"]
    G --> P["相位时钟 → sin / cos"]
    C --> V["Velocity encoder"]
    P --> V
    H["最近 10 帧本体观测"] --> V
    H --> D["共享 decoder"]
    M -->|动作任务| D
    V -->|速度任务| D
    M -.->|参考指令的 latent MSE| V
    D --> A["29 维动作 → PD 目标"]
  end
  A --> S["MuJoCo 采集"]
  S --> B["Motion / Velocity 两个 replay"]
  B -->|8 步监督| W["共享 world model"]
  B -->|起始状态与历史| I["32 步可微 rollout"]
  W --> I
  A --> I
  I --> L["任务奖励与各自 critic 的末端价值"]
  T["姿态表 · 指令和相位查表"] --> L
  G --> L
```

**播放路径**只需要速度指令、本体历史、速度编码器和解码器。启用步态表的策略还会用内嵌的表推进相位。
实际足接触用于训练监督和奖励。播放时无需 motion library、未来参考帧、外部姿态表、critic 或 world model。

**训练路径**中，预训练动作策略提供解码器和潜变量监督。动作库提供 motion tracking 目标、部分速度指令和部分 reset 姿态。
两张统计表提供随指令变化的姿态和步态目标。表不替代动作库，也不需要额外的 MLP motion prior checkpoint。

| 模块 | G1 29DoF 基线输入与输出 |
| --- | --- |
| 每帧本体观测 | 相对关节角 29 + 关节速度 29 + 局部角速度 3 + 投影重力 3 + 上一执行动作 29 = 93 |
| 速度编码器 | 缩放指令 3 + 相位 2 + 历史 930 = 935，经过两层 256 和 `tanh` 得到 32 维 latent |
| 共享解码器 | latent 32 + 历史 930 = 962，输出 29 维归一化动作，经缩放和默认姿态偏置转换成 PD 目标 |
| 速度 critic | 状态、去 yaw 朝向、指令、上一动作、仿真 context 和相位，共 138 维，输出一个价值 |
| 无步态表的策略 | 去掉两维相位，速度编码器输入 933 维，速度 critic 输入 136 维 |

指令按 `[2.0, 1.32, 3.35]` 逐轴相除。Actor 不直接读取 root 线速度。每个控制动作保持 4 个 0.005 s 的物理子步。
实现见 [VelocityActor](../src/tasks/supermimic/models/velocity_policy.py) 和 [VelocityEnv](../src/tasks/supermimic/velocity_env.py)。

## 准备训练输入

以下命令均在仓库根目录执行。先按 [README 环境说明](../README.md#environment) 运行 `uv sync`。
大规模动作库、导出数据、训练权重和生成的表需要另行准备。已有两张表时可跳过导出和制表。

| 用途 | 基线默认路径 |
| --- | --- |
| 预训练动作策略 | `outputs/supermimic/bones_seed_10k_womoanorib/policy_best.pt` |
| 预训练世界模型 | `outputs/supermimic/bones_seed_10k_womoanorib/world_model_best.pt` |
| 联合训练动作库 | `src/assets/motions/g1/MotionBrick_180/npz/manifest.json` 及其引用的 NPZ |
| 离线制表数据 | `outputs/motionbrick_joint_states_combined/manifest.json` 和 `clips/*.npz` |
| 姿态表 | `outputs/variable_posture/command/posture_4d_p16_waist_pitch_std_0.4.pt` |
| 步态表 | `outputs/variable_posture/command/gait_phase.pt` |

如果只想确认文件是否齐全，在启动训练前运行下面的检查。它只读文件路径，不分配 GPU 内存。

```bash
for file in \
  outputs/supermimic/bones_seed_10k_womoanorib/policy_best.pt \
  outputs/supermimic/bones_seed_10k_womoanorib/world_model_best.pt \
  src/assets/motions/g1/MotionBrick_180/npz/manifest.json \
  outputs/variable_posture/command/gait_phase.pt \
  outputs/variable_posture/command/posture_4d_p16_waist_pitch_std_0.4.pt
do
  if test -s "$file"; then echo "OK  $file"; else echo "缺少  $file"; fi
done
```

### 第一步 · 准备兼容的动作策略和世界模型

基线用 BONES-SEED 训练 10,000 轮得到的策略和世界模型初始化。换路径时在训练命令中同时指定
`--actor-checkpoint PATH` 和 `--world-checkpoint PATH`。用同一机器人、同一训练配置下的配套权重。

从头准备时，按 [BONES-SEED 训练示例](../README.md#train-on-bones-seed) 准备数据和训练参数，
把 `--motion-anchor-ori-b` 替换为 `--no-motion-anchor-ori-b --no-relative-orientation`，
并把输出目录改为 `outputs/supermimic/bones_seed_10k_womoanorib`。保留 `--reference-dim 2680`。
这 2680 维是 motion encoder 的参考特征，与共享解码器的本体历史分开。
两种额外朝向观测都必须关闭。99 维 actor 的解码器无法直接用于 93 维历史。

### 第二步 · 区分两种 manifest

- **训练动作库**是 schema 1、50 Hz、四元数顺序 `wxyz` 的 SuperMimic 数据。启动脚本对 `motionbrick180` 使用 manifest 中全部去重的 NPZ，采用 compact 存储。
- **制表数据**是带足接触事件的关节状态导出。它的 `clips` 是按名称索引的字典。每段有 `command` 和 `file`，文件含关节角、接触、事件和帧率等字段。直接将训练动作库传给 `--dataset` 会失败。

已有 MotionBrick_180 的 `npz/` 和同级 `commands.json` 时，运行仓库自带的[关节状态和接触事件导出器](motionbrick_joint_states_zh.md)。

```bash
.venv/bin/python scripts/data/extract_motionbrick_states.py --contact-method combined --workers 4
```

中断后在同一导出命令末尾加 `--resume`。此版本只为恒定速度指令片段制表。
本地基线的训练库有 4,952 段，其中 4,951 段用于制表。分段转向片段仍可用于动作追踪。
这些数字用于核对同一版数据，其他版本以各自 manifest 和导出摘要为准。

## 生成两张表

### 第三步 · 按指令和步态相位统计

`command` 用片段的标称指令作索引。两个提取脚本都默认使用 `measured`，复现时需显式选择 `command`。
以下命令会写入各自的默认输出路径。保留其他版本时传入新的 `--output PATH`。

```bash
.venv/bin/python scripts/data/extract_gait_phase.py \
  --dataset outputs/motionbrick_joint_states_combined --velocity-key command

.venv/bin/python scripts/data/extract_variable_posture.py \
  --dataset outputs/motionbrick_joint_states_combined --velocity-key command \
  --phase-bins 16 --waist-pitch-std 0.4
```

在 `outputs/variable_posture/command/` 下应看到 `gait_phase.pt`、`posture_4d_p16_waist_pitch_std_0.4.pt` 和各自的 `.summary.json`。
P16 表示一个完整步态周期划分为 16 个相位格。基线 `q_mean` 和 `q_std` 的形状为
`[29, 19, 9, 16, 29]`，依次对应前向、侧向、偏航、相位和关节。速度网格有 4,951 个有数据的格点和 8 个填充格。

`--waist-pitch-std 0.4` 在制表时将所有速度和相位的 `waist_pitch_joint` 标准差设为 0.4 rad，
保留关节均值和其他关节的统计值。省略时生成原始表 `posture_4d_p16.pt`。
训练时 `--variable-posture-min-std 0.1` 只设置全局下限，腰部 pitch 仍使用 0.4 rad。

## 启动联合训练

以下命令使用全身姿态奖励。首次运行可在最后一行追加 `--dry-run`，核对动作数量、路径、权重、课程步数和展开的命令。
预检不会启动仿真，也不保证权重可加载。新训练要求输出目录尚不存在。已有同名结果时，换用新目录并同步修改后续路径。

```bash
bash scripts/velocity/train_velocity_comparison.sh motionbrick180 online cuda:0 \
  outputs/velocity/g1-29dof/gait/motionbrick180_command_vp4d_p16_minstd0.1_gait1.0_wp0.4 \
  --stand-still-reference unitree --stand-still-weight -1.0 --self-collisions \
  --iterations 5000 --curriculum-steps 5000 \
  --variable-posture-table outputs/variable_posture/command/posture_4d_p16_waist_pitch_std_0.4.pt \
  --variable-posture-weight 1.0 --variable-posture-min-std 0.1 \
  --gait-phase-table outputs/variable_posture/command/gait_phase.pt --feet-gait-weight 1.0
```

启动时应看到 `motion=2,048` 与 `velocity=2,048`、在线更新世界模型、预热 500 次。
在输出目录的 `config.json` 核对实际配置。脚本传入 seed 0，开启 TensorBoard，关闭编译。

| 计数 | 本次设置 | 何时变化 |
| --- | ---: | --- |
| `--iterations` | 5000 | 总训练轮数，包含预热，控制学习率调度 |
| `--warmup-updates` | 500 | 初始 latent 对齐更新次数 |
| `--curriculum-steps` | 5000 | 采集控制步，含初始采集，不乘环境数 |
| `--checkpoint-interval` | 1000 | 按训练轮数保存轻量权重，结束时也保存 |

启动先采集 32 个控制步，随后每两轮更新采集 5 步。因此指令范围扩展和训练结束发生在不同时间。

## 播放与评估

### 交互播放

```bash
.venv/bin/python scripts/play_velocity.py \
  --checkpoint outputs/velocity/g1-29dof/gait/motionbrick180_command_vp4d_p16_minstd0.1_gait1.0_wp0.4/velocity_policy_iteration_005000.pt \
  --device cuda:0 --command 0.2 0 0
```

窗口中用 `W/S` 增减前向速度，`A/D` 增减侧向速度，`Q/E` 增减 yaw rate，空格清零。
默认启用鼠标外力：双击机器人身体选中，再按住 `Ctrl` 拖拽，对真实物理仿真施加扰动。
`--no-perturbations` 可关闭。松开拖拽、跌倒重置及退出时会清除外力，headless 模式不启用。
`--command 0.5 0 0.2` 设置初始指令。有窗口播放默认持续运行直到关闭窗口。
`--steps N` 可显式限制播放步数。`--headless` 使用相同策略与物理环境执行无窗口检查，
默认运行 1000 步，也可用 `--steps` 调整。
播放默认关闭跌倒 termination，拖倒后继续执行。`--termination` 可启用跌倒后自动回到站姿。

### 阶跃评估

```bash
.venv/bin/python scripts/evaluate_velocity.py \
  --checkpoint outputs/velocity/g1-29dof/gait/motionbrick180_command_vp4d_p16_minstd0.1_gait1.0_wp0.4/velocity_policy_iteration_005000.pt \
  --device cuda:0 --num-envs 64 --trials 4 \
  --output outputs/velocity/g1-29dof/gait/motionbrick180_command_vp4d_p16_minstd0.1_gait1.0_wp0.4/evaluation.json
```

默认包含站立、前后移动、侧移、原地转向和组合指令共 9 种条件。
每次从站立开始，运行 5 秒，以最后 2 秒的平均速度误差计算稳态误差。
报告跌倒率、成功试验的相对稳态误差中位数、平移/转动误差、位移和动作变化。
零指令不计算相对误差。跌倒试验保留记录，其稳态分数为 `null`。
四次试验采用相同的确定性初始条件，适合检查重复性。评估时关闭域随机化、传感器和 reset 噪声。

`--full-grid` 运行三个命令平面的 `3×(15×15−1)=672` 个非零条件，另外测试站立。
每个轴将负区间和正区间分别划分为 7 段以精确包含零。前向速度轴的正负两侧步长不同。
共享轴上的点保留为不同平面的测试。默认不对显示或 JSON 的误差做 0.9 截断。
`--duration` 和 `--steady-seconds` 只用于调试缩短评估。

默认九组指令不含 `0.2 0 0`。低速排查可在播放命令末尾添加 `--headless --steps 600`，对应 12 秒。
终端的 `measured_velocity` 是最后一帧读数。比较策略时应统一初始条件、指令和统计窗口，
同时检查平移误差、航向漂移、左右肩摆幅和躯干倾角，避免把瞬时速度当作稳态均值。

## 训练与梯度

以下描述基线的 `joint + online` 路径。算法参考 [SuperMimic 论文 §4.5 和附录 B](supermimic.pdf)。
本仓库额外提供 latent 预热、指令课程、步态表、姿态表和接触预测。

### 从采集到策略更新

1. **采集**。一个 MuJoCo 仿真实例内，半数环境跟踪动作，半数环境跟踪指令。两路分别写 replay，记录实际执行动作、转移和 reset 前状态。
2. **拟合动力学**。每轮取 10 个 batch，每个 batch 共 2048 个窗口，两路各半。用记录动作做 8 步自回归预测，监督状态变化和启用的接触预测头。Motion termination 只使用 motion 标签。
3. **预热速度编码器**。速度环境使用参考指令，历史来自当前策略实际控制的机器人。冻结 motion encoder、共享 decoder 和共享观测统计，速度编码器拟合 motion latent。两个 critic 在预热期不拟合价值。
4. **联合更新**。从两路 replay 取起点，每轮共 4096 条 32 步想象轨迹，覆盖 0.64 秒。Motion 回报更新 motion encoder 和共享 decoder。Velocity 回报更新 velocity encoder，保留参考来源样本的 latent 对齐。
5. **拟合价值**。两个任务各有一个 critic 和归一化统计，分别用 GAE/λ-return 拟合，默认每轮 5 个 epoch、每个 epoch 4 个 minibatch。折扣因子为 0.99，GAE λ 为 0.95。

### 速度目标

令 $p_t$ 为预测转移后的跌倒概率，$S_t=\prod_{k<t}(1-p_k)$ 为到达第 $t$ 步的存活概率。
$h_t$ 是本体历史，$c_t$ 是速度指令，$e_t$ 是相位编码。速度编码器输出 $z_t^v=E_v(h_t,c_t,e_t)$。
动作编码器根据参考特征输出 $z_t^m$。联合训练时最小化

$$
L_v=-\mathbb E\left[\sum_{t=0}^{H-1}\gamma^t S_t r_t+
\gamma^H S_H V_v(x_H)\right]
+0.1\,\mathbb E_{\mathrm{ref}}\left[\frac{\lVert z_t^v-\mathrm{stopgrad}(z_t^m)\rVert^2}{32}\right].
$$

$x_H$ 包含末端特权状态、指令、相位、上一动作和仿真 context。预热仅优化对齐 MSE，随机指令没有匹配的参考 latent。
策略更新期间固定 world model 和 critic 的参数，保留它们对输入的梯度。联合训练的速度分支同样固定 decoder 参数，
梯度仍经过 decoder 传回速度编码器。这样两个任务可以共用动作表示，各自估计回报。

### 三种独立的采样

| 采样对象 | 联合训练的规则 |
| --- | --- |
| 任务 | 环境固定分成 motion 和 velocity 两半 |
| 速度指令 | 预热后每次重采样有 50% 概率来自参考动作，另 50% 随机采样，随机分支有 10% 概率置零 |
| 速度环境初始姿态 | 50% 默认站姿、50% 参考姿态。抽样独立于指令来源，参考帧不必相同 |

各环境每 3～8 秒独立重采样。参考指令沿 clip 推进，先按每帧朝向转换速度，再用中心 25 帧平均，边界复制端点。
当前动作和奖励使用当前指令，下一步才切换新指令。切换时保留观测历史。
默认 episode 长 10 秒，首次超时错开。超时是截断，跌倒则由 root 高度低于 0.35 m 或倾角超过 70° 判定。
想象轨迹使用相同物理量的平滑终止概率。

| 随机指令范围 | 前进 m/s | 侧移 m/s | 偏航 rad/s |
| --- | --- | --- | --- |
| 课程开始 | [−0.5, 1.0] | [−0.5, 0.5] | [−1, 1] |
| 课程扩展后 | [−1.5, 2.0] | [−1.32, 1.32] | [−3.35, 3.35] |

代码入口包括 [指令调度](../src/tasks/supermimic/mdp/velocity_commands.py)、[训练器](../src/tasks/supermimic/rl/velocity_training.py)
和 [可微 rollout](../src/tasks/supermimic/rl/velocity_imagination.py)。

## 奖励与相位

### 如何用两张表

| 表 | 输入 | 查表结果 | 使用位置 |
| --- | --- | --- | --- |
| [Gait phase](../src/tasks/supermimic/mdp/gait_phase.py) | 当前三维指令 | 周期 $T$ 与支撑占比 $d$ | 训练和推理的相位时钟、训练的足接触奖励 |
| [Variable posture](../src/tasks/supermimic/mdp/variable_posture.py) | 当前三维指令，4D 表另加相位 | 各关节角的均值与标准差 | 真实仿真与想象轨迹的姿态奖励 |

**Command 与 measured** 决定离线建表时如何定位速度。前者用标称指令，后者使用片段实测平均速度。
在线查表均使用当前指令。速度坐标超出表域时夹到边界，在网格内做三线性插值。
姿态表的第四维做周期插值，最后一格与第一格相连。

**相位**。从同一只脚的连续着地事件估计步态周期，默认保留 0.3～3.0 秒的完整步幅。
4D 姿态表以左脚着地为相位零点，没有有效周期的片段把整段姿态统计复制到所有相位。
训练 reset 时随机初始化相位，播放从零开始。每个控制步执行

$$
\phi_{t+1}=(\phi_t+0.02/T(c_t))\bmod 1,\qquad
e_t=(\sin(2\pi\phi_t),\cos(2\pi\phi_t)).
$$

相位由时钟推进，脚接触提供奖励监督。站立时相位编码置零，足接触奖励关闭。
左右脚默认相位偏移为 $(0,0.5)$。设 $b_i$ 为脚 $i$ 的目标支撑状态，$p_i$ 为接触比例或预测概率。

$$
b_i=\mathbf{1}[(\phi_t+o_i)\bmod 1 < d(c_t)],\qquad
r_{gait}=\frac{1}{2}\sum_i[b_i p_i+(1-b_i)(1-p_i)].
$$

仿真读取每个控制步内物理子步的足接触比例。想象轨迹使用世界模型的足接触预测头，允许梯度传到动作。

**全身姿态**。给定当前指令、相位和动作执行后的关节角 $q$，先按关节标准差归一化，再对全身误差取平均并计算一次指数。

$$
r_{posture}=\exp\left[-\frac{1}{29}\sum_{j=1}^{29}
\left(\frac{q_j-\mu_j(c_t,\phi_t)}{\max(\sigma_j(c_t,\phi_t),0.1)}\right)^2\right].
$$

基线只有一个全身姿态权重。较大的标准差会减弱对该关节的约束。若少数关节偏差过大，整项得分也会下降。
共享 decoder 和 latent 对齐能促进动作协调，但相同速度仍可能对应不同姿态和步幅。

### 基线奖励明细

下表列出加权后、乘时间步长前的值。每个控制步对各项求和并乘一次 `0.02`。
定义 $u$ 为躯干向上轴在 heading 系的表示，$\omega$ 为同坐标系下的躯干角速度。

| 项目 | 基线计算 |
| --- | --- |
| `linear_tracking` | `2 * exp(-sum(error_xy²) / 0.5²)` |
| `yaw_tracking` | `2 * exp(-error_wz² / 0.5)` |
| `action_smoothness` | `-0.3 * sum((action - previous_action)²)` |
| `joint_limit` | `-2 * sum(limit_excess)` |
| `torso_sideways` | `-4 * u_y²`，只惩罚侧倾 |
| `torso_angular_velocity` | `-0.05 * (ω_x² + ω_y²)`，惩罚横滚与俯仰角速度 |
| `stand_still` | 站立指令下 `-1 * sum((q - default_q)²)`，本例选 Unitree |
| `self_collisions` | `-1 * C`，C 为超过阈值的物理子步数 |
| `variable_posture` | `1.0 * r_posture` |
| `feet_gait` | `1.0 * r_gait`，站立时为零 |

站立条件同时要求平移指令范数不超过 0.1 m/s、偏航指令绝对值不超过 0.1 rad/s。
`--stand-still-reference motionbrick` 改用固定动作姿态，来源为零速片段第 1617 帧。
参考选项只影响站立奖励，观测和 PD 基准不变。见 [解析奖励](../src/tasks/supermimic/mdp/velocity.py)。

### 自碰撞与预测代价

<details>
<summary>展开查看碰撞过滤、物理阈值与预测头的训练方式</summary>

碰撞只作用于 `.*_collision` 几何，视觉 mesh 不参与。脚部保留 `condim=3`，其余碰撞几何
使用 `condim=1`。开启时 `contype=conaffinity=1`，地面碰撞继续生效。

默认排除以下身体对，参考 Unitree 的 G1 XML，并对应本仓库的身体命名：

| 变体 | 排除对 |
| --- | --- |
| 29DoF | 左／右 `elbow_link` 与同侧 `wrist_pitch_link` |
| 23DoF | 左／右 `elbow_link` 与同侧 `wrist_roll_rubber_hand` |
| 两种变体 | `pelvis` 与左／右 `hip_roll_link` |

MuJoCo 原有的同刚体和父子刚体碰撞过滤仍生效。排除对集中定义于
[`self_collision_excludes()`](../src/tasks/supermimic/config/robot_cfg.py)，需要增加指定身体对时
修改该函数。实际列表写入 checkpoint 的 `simulation.self_collision_excludes`，恢复和播放时
严格核对，避免使用不同的碰撞规则。训练中 motion/velocity 两半环境采用同一套碰撞物理设置。

真实代价沿用 Unitree 的力阈值子步计数口径：每个 `0.005 s` 物理子步检测机器人自身接触，
若任意自碰撞力的范数超过 `10 N`，该子步记为 1。每个控制步共 4 个子步，代价 `C_t` 为
`0～4`，奖励为 `self_collision_weight * C_t * 0.02`。默认权重 `-1`，可通过
`--self-collision-weight` 或 velocity JSON 的 `self_collision_weight` 设置为非正有限值。
这里使用 `maxforce` 选择最强接触，避免 Unitree 的 `reduce="none"`、单 slot 随机保留接触时
漏掉超过阈值的接触。接触历史在 reset 时清空，标签在 reset 前写入两类 replay。

Imagination 没有真实接触力，因此开启自碰撞的 world model 增加一个
`MLP(128,128) → 1` 代价预测头，输入为与动力学相同的归一化状态、动作和 context 特征。
以真实 `C_t/4` 为 soft label，使用 masked BCE 与动力学损失一起训练，
在想象轨迹中用 `4 * sigmoid(logit)` 估计代价。策略更新时固定预测头参数，但保留其对
状态和动作的输入梯度，使碰撞惩罚能够传回 velocity encoder。该预测不读取未来参考，
也不作为 Actor 的额外输入。共享 decoder 仍只通过 motion tracking 更新。

真实惩罚和预测代价的口径一致，但预测值不保证等于真实计数。它是新增的学习模型，
应同时检查 `loss/world_model/self_collision` 和真实 `reward/velocity/self_collisions_per_second`。
`velocity_diagnostics.json` 另记录各窗口真实输入上的 `self_collision_cost_mae`，单位为每控制步
的碰撞子步数。这是 replay 内预测诊断，不代表 held-out 泛化。
开启自碰撞会改变动力学。新 run 允许从无自碰撞的 motion policy/world model 初始化，
仅新增碰撞预测头，其余权重严格匹配，并记录 `initialization_collision_transfer`。
这种迁移要求在线更新 world model。从旧无自碰撞 world checkpoint 初始化时不能同时指定
`--freeze-world-model`。已经适配且含预测头的新 world checkpoint 才可冻结使用。

</details>

## 训练模式

[对照脚本](../scripts/velocity/train_velocity_comparison.sh) 的位置参数是 `DATASET MODE DEVICE OUTPUT`。
数据集决定 joint 阶段的参考库，模式控制世界模型是否更新，`--stage` 控制策略训练范围。

| 模式 | 参考动作 | 速度回报更新 | 世界模型 |
| --- | --- | --- | --- |
| `online --stage joint` | 需要，motion 和 velocity 各半 | 速度编码器。解码器由 motion 分支训练 | 在线更新 |
| `frozen --stage joint` | 同上 | 同上 | 固定参数和归一化统计 |
| `online --stage velocity` | 无，所有环境执行速度任务 | 速度编码器和共享解码器 | 在线更新 |

`--stage velocity` 使用默认站姿、随机和站立指令，关闭 latent 对齐和预热。
对照脚本仍要求填写数据集位置参数，但跳过动作库加载。默认仍从预训练权重初始化。可独立传入已生成的两张表。
此模式使用 4096 个环境、2048 条策略轨迹和 1024 个世界模型窗口。
底层 [train_velocity.py](../scripts/train_velocity.py) 还提供 `--stage motion` 和 `--stage warmup` 以单独训练相应阶段。

| 需要的对照 | 基于联合训练命令的改法 |
| --- | --- |
| 3D 姿态 + 步态 | 制表时去掉 `--phase-bins 16`，保留 `--waist-pitch-std 0.4`，训练时使用 `posture_3d_waist_pitch_std_0.4.pt` |
| Measured 4D | 两个提取命令都用 `--velocity-key measured`，训练改用 `measured/` 下的文件 |
| 有相位输入，关闭足接触奖励 | 保留步态表，设置 `--feet-gait-weight 0` |
| 无相位输入 | 移除步态表和足接触权重，姿态表改用 3D 或一起移除 |
| 不使用姿态奖励 | 同时移除姿态表、姿态权重和标准差参数 |
| 更换参考库 | `lafan` 选择 walk/run/sprint，`bones` 选择 3 段基础动作和[审核清单](../scripts/velocity/manifest_reviewed.json)中的 12 段动作，`motionbrick180` 使用全部条目 |

**入口默认值**。直接运行 Python 默认开启自碰撞、站立权重为 0。对照脚本默认关闭自碰撞、站立权重为 −1。
两者在新训练中默认使用 MotionBrick 站姿。传入姿态表时默认姿态权重为 1、标准差下限为 0.05。
传入步态表时默认足接触权重为 0.5。复现基线时请保留完整命令中的显式参数。

## 日志与续训

| 输出 | 用途 |
| --- | --- |
| `config.json`、`simulator.log` | 设置与初始化排查 |
| `metrics.jsonl`、TensorBoard | 逐轮指标和趋势 |
| `velocity_policy_iteration_005000.pt`、`velocity_policy_last.pt` | 速度策略播放与评估 |
| `motion_policy_iteration_*.pt`、`world_model_iteration_*.pt` | 分组件的轻量权重。仅速度训练不导出 motion policy |
| `last.pt` | 完整续训状态，包含优化器、replay、调度状态、随机数状态和启用的表，文件较大 |

**先看真实速度误差和跌倒率，再看奖励。** `error/velocity/planar_velocity_m_per_s` 和
`error/velocity/yaw_rate_rad_per_s` 来自仿真。已完成 episode 的误差按实际步数求平均，再对 episode 等权平均。
`reward/velocity/*_per_second` 按最大 episode 时长归一化，早期跌倒会影响数值。
`objective/velocity/return` 包含想象轨迹的折扣回报与末端价值，不能代替真实回放评估。
另可检查 `loss/velocity/latent_alignment_mse` 与 `failure/velocity/episode_fraction`。

在原目录续训到总计 10,000 轮，直接使用完整 checkpoint。启用过的表随 checkpoint 恢复，不要重复传入表路径。

```bash
.venv/bin/python scripts/train_velocity.py \
  --resume outputs/velocity/g1-29dof/gait/motionbrick180_command_vp4d_p16_minstd0.1_gait1.0_wp0.4/last.pt \
  --device cuda:0 --iterations 10000 --tensorboard
```

省略 `--output` 使用 checkpoint 所在目录。`--iterations` 是总轮数。恢复后仿真重新开始 episode，新的历史不会与旧 replay 跨 episode 拼接。
可通过 `--command-hold-seconds MIN MAX` 调整下次重采样间隔。课程门槛与碰撞设置需要和保存值一致。

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| `Initialization requires a matching robot and proprioceptive decoder` | 检查机器人、93 维历史以及 decoder 首层输入 962。确保两种参考朝向观测都关闭 |
| 4D 表要求步态表 | `--phase-bins 16` 需要相位。训练时同时指定 `--gait-phase-table` |
| 冻结模型时缺少接触头 | 先用 online 适配。冻结前需要与自碰撞和足接触配置匹配的 world checkpoint |
| 找不到 `catkin_pkg` 或导入了 ROS 的 `scripts` | 对该命令使用 `env -u PYTHONPATH`，避免系统路径覆盖仓库模块 |
| 输出目录已存在 | 新训练更换目录，续训使用该目录的 `last.pt`。复制来的轻量策略所在目录也算已存在 |
| 训练与预期的默认参数不同 | 检查 launcher 展开命令、`config.json` 和 [VelocityConfig](../src/tasks/supermimic/config/velocity_cfg.py)，分别核对入口默认值和显式参数 |

### 代码回归检查

```bash
env -u PYTHONPATH .venv/bin/python -B -m unittest \
  tests.test_motionbrick_states tests.test_variable_posture tests.test_gait_phase tests.test_velocity_playback \
  tests.test_velocity tests.test_velocity_training tests.test_self_collision
```
