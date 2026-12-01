# MotionBrick 全身关节状态与接触事件提取

脚本直接读取已转换的 NPZ，保存**所有关节**的位置和速度，包括双腿、腰、双臂和手腕。
接触附近的状态可用于后续姿态先验研究；本步骤不训练 MLP，也不修改 actor 或 reward。

## 运行

从仓库根目录执行。使用现有 Python 环境，无需 GPU、渲染器或策略 checkpoint。
CPU MuJoCo 仅用于抽样校验运动学，主体处理使用 NumPy。

```bash
# 默认：全部恒定指令 locomotion 文件，组合判据，4 个 CPU 进程。
.venv/bin/python scripts/data/extract_motionbrick_states.py --workers 4

# 中断后继续。输入文件、XML、commands.json 和标签参数必须与此前一致。
.venv/bin/python scripts/data/extract_motionbrick_states.py --workers 4 --resume

# 小样本，使用独立目录。
.venv/bin/python scripts/data/extract_motionbrick_states.py \
  --output outputs/motionbrick_joint_states_combined_sample --workers 1 \
  --clips locomotion_vx_0_vy_0 locomotion_vx_1_vy_0 \
  locomotion_vx_1_vy_0_yaw_rate_0.5
```

可通过 `--input-dir`、`--commands-json`、`--model-xml` 选择其他来源。
输入目录须包含转换器生成的 `manifest.json`，其模型指纹必须与各 NPZ 一致。
速度从文件名解析，并与 commands.json 的唯一指令段核对：无 yaw_rate 后缀时为 0。
分段转身等不能解析为恒定速度的文件列入 `skipped_nonconstant_clips`，不静默赋予零指令。
`--clips` 接受准确的文件 stem，`--limit N` 适合快速检查。

默认输出：

```text
outputs/motionbrick_joint_states_combined/
  config.json                  # 来源、XML/compiled 模型指纹、球形几何、标签参数
  kinematics_validation.json   # 抽样 root/foot 位姿与 CPU MuJoCo 的误差
  manifest.json                # 每个 clip 的统计、文件路径、完成状态
  summary.json                 # 总帧数、事件数和诊断项
  clips/<motion_name>.npz      # 逐帧状态与事件，单文件原子写入
  diagnostics/comparison.json  # 运行对比脚本后生成：每段动作的新旧标签变化
  diagnostics/contact_comparison.png
```

输出目录存在时必须明确传入 `--resume`；不覆盖已有 clip。
恢复会比较参数指纹、源文件绝对路径、大小和 mtime_ns，读取已完成文件中的元数据后跳过。
这属于轻量恢复检查，不是逐字节完整性校验。每 25 个 clip 刷新 manifest；中断时未写入
manifest 的完整 NPZ 也可恢复。临时文件不作为完成结果。改变阈值时使用新输出目录。
同一个输出目录只启动一个导出命令。

当前默认 `--contact-method combined`，schema_version 为 2。
最初的 schema 1 高度标签仍保存在 `outputs/motionbrick_joint_states/`，不覆盖或混写。
如需单独试验旧高度规则，使用 `--contact-method height`，默认输出到
`outputs/motionbrick_joint_states_height_v2/`。schema 1 的输出不能用当前脚本直接续写。

## 文件字段

下表中 `T` 为帧数、`J` 为源文件全部关节数（当前数据为 29）、`E` 为事件数、
`I` 为接触区间数，脚顺序固定为 `[left, right]`，每脚球形几何按 XML 顺序保存。
`joint_names` 对应每个关节列，保留 NPZ 原始顺序，不重新排序或只截取前 12 维。

| 字段 | 形状 | 含义 |
|---|---|---|
| `joint_pos` / `joint_vel` | `[T,J]` | 全身关节位置 rad、速度 rad/s，FP32 |
| `joint_names` | `[J]` | 全部关节名称 |
| `frame_id` / `time_s` | `[T]` | 原始 NPZ 帧号、秒；time_s 为 FP64 |
| `fps` / `quaternion_order` | 标量 | NPZ 帧率、`wxyz` |
| `command` | `[T,3]` | 期望 `[vx,vy,yaw_rate]`，m/s、m/s、rad/s |
| `root_pose` | `[T,7]` | 世界坐标 xyz + wxyz，m；四元数归一化 |
| `root_velocity` | `[T,6]` | root link 世界线速度 + 世界角速度 |
| `measured_velocity` | `[T,3]` | heading 坐标平面实际速度 + 世界 omega_z，匹配现有 velocity 定义 |
| `foot_point_height` | `[T,2,4]` | 四个球形几何底端相对地面的高度，m |
| `foot_point_velocity` | `[T,2,4,3]` | 球心世界速度，m/s；不等同于滚动球面材料点速度 |
| `foot_height` | `[T,2]` | 每脚四个球底高度的最小值 |
| `contact` | `[T,2]` bool | 滞回与去抖后的运动学接触标签 |
| `contact_ambiguous` | `[T,2]` bool | 当前高度与标签不明确一致，包括滞回带及未确认切换 |
| `penetration` | `[T,2]` bool | 最低脚底高度低于负的 penetration-depth |
| `slip` / `foot_slip_speed` | `[T,2]` | 接触期间的滑移标记、低位球心最小水平速度 m/s |
| `event_frame` / `event_foot` | `[E]` | 事件所在原始帧、脚编号 0/1 |
| `event_kind` | `[E]` | `+1` 触地、`-1` 离地 |
| `event_joint_pos` / `event_joint_vel` | `[E,J]` | 事件时刻的**全身**关节状态，可直接使用 |
| `event_root_pose` / `event_root_velocity` | `[E,7]` / `[E,6]` | 事件时刻 root 状态 |
| `event_window_frame` / `event_window_valid` | `[E,W]` | 对称窗口帧索引和有效 mask；越界索引为 -1 |
| `contact_intervals` | `[I,3]` | `[foot,start,stop)`，stop 不包含在区间内 |
| `contact_interval_bounded` | `[I,2]` bool | 起点是否观测到触地、终点是否观测到离地 |
| `metadata_json` | 字符串标量 | 源文件签名、原 CSV 来源和该 clip 统计 |

组合判据还保存以下诊断字段：

| 字段 | 形状 | 含义 |
|---|---|---|
| `foot_height_smoothed` | `[T,2]` | 平滑后的最低脚底高度，m |
| `foot_height_velocity` | `[T,2]` | 平滑高度的时间导数，m/s |
| `foot_relative_height` | `[T,2]` | 相对各脚低位基线的高度，m |
| `foot_height_baseline` | `[2]` | 平滑高度的 10% 分位数，m |
| `foot_relative_enter_height` / `foot_relative_leave_height` | `[2]` | 各脚实际采用的相对高度阈值，m |
| `foot_speed_smoothed` | `[T,2]` | 平滑后的低位球心水平速度，m/s |
| `foot_speed_enter` / `foot_speed_leave` | `[2]` | 各脚实际采用的水平速度阈值，m/s |
| `foot_settle_vertical_speed` | `[2]` | 各脚实际采用的竖直速度容差，m/s |
| `contact_support_evidence` / `contact_swing_evidence` | `[T,2]` bool | 当前帧满足的接触/摆动条件，区别于去抖后标签 |

没有真实执行的动作、关节力矩或接触力标签。源 NPZ 不提供这些量，导出器也不合成它们。
若需仓库的完整 state 布局，可按以下顺序拼接：

```python
state = np.concatenate([
    data["root_pose"], data["joint_pos"],
    data["root_velocity"], data["joint_vel"],
], axis=-1)  # [T, 13 + 2*J]，29DoF 为 71 维
```

## 组合判据（当前默认）

高度、低位几何点的水平速度先进行 5 帧居中均值平滑，边界复制；
对平滑高度求中心差分，得到高度变化率。该步骤用于离线标签，使用了相邻未来帧。
10% 高度分位数作为每脚的低位基线；这属于平地动作的相对运动描述，不估计真实地面高度。
世界坐标原始高度和原有几何速度始终保留。

令 `A=max(Q95(height)-Q10(height),0)`，相对高度进入/退出阈值分别是
`max(0.008,0.35*A)`、`max(0.012,0.65*A)`，单位 m。
对平滑水平速度取 `v20=Q20(speed)`、`v90=Q90(speed)`，速度阈值为：

```text
speed_enter = max(0.12, min(3*v20, 0.25*v90))
speed_leave = max(0.25, min(6*v20, 0.50*v90))
```

低速动作保留明确的速度阈值；较快动作可容纳非零支撑速度。
上界约束避免把整个摆动速度段也吸收到“支撑噪声”中。
竖直速度容差取 `max(0.04,Q90(abs(height_velocity)))`，分位数仅在
“低水平速度且相对高度较低”的候选帧上计算，没有候选帧则用 0.04 m/s。

进入接触需要同时满足：水平速度低于进入阈值、相对高度低于进入阈值、
高度变化率绝对值不超过容差，以及原始平滑高度不超过 0.08 m。
以下任一证据可开始摆动：水平速度高于退出阈值、相对高度高于退出阈值、
绝对高度超过 0.08 m，或“上升速度至少 0.02 m/s、水平速度超过进入阈值、
相对高度超过 0.002 m”同时成立。

接触和摆动之间仍要求 3 帧连续证据，并将事件回标至候选首帧。
证据不足时保持前一状态，不强制左右交替、也不强制每个非零 command 都出现事件。
`contact_ambiguous` 表示当前帧没有支持当前最终标签的直接证据。

参数均可通过脚本 `--help` 调整，实际值记录在 config.json 和各 clip 的诊断数组中。
所有 4,951 个恒定指令片段均使用同一套规则，不事先排除原来那 430 段。
分段转身文件仍需单独定义 command，暂不纳入本次导出。

组合规则也是运动学候选标签，不保证动力学支撑成立；滑动、低速腾空和滚动接触仍需回放确认。
不应仅凭“恢复出更多事件”就认定新标签更准确。

## 原高度规则与共享参数

脚底球形几何的局部中心和半径从指定 XML 读取。由 NPZ 记录的 ankle body 位姿计算
世界位置，球底高度为 `center_z - radius - ground_z`，点速度为 `v + omega × offset`。

默认参数是可调整的初始判据，并非人工验证后的真实接触标签：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--ground-z` | 0 m | 地面世界高度，不对每个文件自动减去最低点 |
| `--enter-height` | 0.008 m | 高度规则的进入阈值；也是两种方法选取低位球心的高度带宽 |
| `--leave-height` | 0.018 m | 接触时，高度达到此值可开始离地 |
| `--min-frames` | 3 | 候选切换连续满足 3 帧后确认，事件回标至首个候选帧 |
| `--window-s` | 0.2 s | 事件前后各 0.2 秒；50 Hz 下 W=21 |
| `--penetration-depth` | 0.03 m | 超过 3 cm 的穿地标记，不删除原始帧 |
| `--slip-speed` | 0.3 m/s | 滑移诊断阈值，不直接把滑动接触改成腾空 |

窗口中间一列是事件帧。文件边界之外的帧仅标为无效，不跨 clip 拼接。
**使用窗口索引前必须应用 valid mask**，否则 NumPy 的 -1 会索引到最后一帧。

初始处已接地不会虚构 touchdown；文件结束时未确认的切换维持此前标签。
静止动作即使没有事件，也保留全段状态与接触区间。
事件时间分辨率由 NPZ 帧率决定，50 Hz 为 20 ms；并未恢复原始连续接触时刻。

诊断字段 `always_both_contact`、`no_transitions_with_nonzero_command` 用于找出值得复查的
片段，不能单凭它们判定动作损坏。低抬脚、滑动、穿地、滚动接触都会影响高度判据。
因此原始高度/速度及所有关节状态始终保存，便于重标或提取其他姿态窗口。

## 读取触地状态与窗口

```python
import numpy as np

with np.load("outputs/motionbrick_joint_states_combined/clips/locomotion_vx_1_vy_0.npz",
             allow_pickle=False) as data:
    touchdown = data["event_kind"] == 1
    q = data["event_joint_pos"][touchdown]       # [触地事件数,29]
    qd = data["event_joint_vel"][touchdown]
    feet = data["event_foot"][touchdown]
    event = np.flatnonzero(touchdown)[0]
    valid = data["event_window_valid"][event]
    frames = data["event_window_frame"][event, valid]
    q_window = data["joint_pos"][frames]        # 所有关节的接触附近序列
```

后续训练应按完整 clip 划分数据集；如果目标是评估未见指令，进一步按 command 分组。
对称窗口可以作为监督目标或可视化材料，未来帧不应混入在线预测器的历史输入。

## 原高度规则导出结果（2026-12-01，保留作对照）

使用上述默认阈值完成 4,951 个恒定指令 locomotion 文件、14,857,951 帧的导出，
每帧 29 个关节；压缩 NPZ 合计约 5.75 GiB。几何标签得到 505,655 次触地、
508,485 次离地。一个分段转身文件单独列入跳过清单。

431 个片段在此判据下始终双脚接地，其中 430 个为非零指令；完整名单在 summary.json，
应结合原始高度曲线和机器人播放复查，不能将其直接当成正确接触时序。
`diagnostics/contact_examples.png` 展示静止、低速斜移、前进和转向的标签及关节曲线。

4 项单元测试覆盖指令解析、去抖回标、边界窗口、旋转几何、全身关节保留与恢复检查；
真实数据已验证 4 段小样本和多进程断点续跑，全量结果另外等距抽查 12 段，关节位置、
速度与源 NPZ 逐元素一致，事件状态及窗口索引检查通过，记录在 verification.json。

## 对比和复查

```bash
.venv/bin/python scripts/data/compare_motionbrick_contacts.py --plot
```

该命令要求新旧导出具有相同的 clip 集合且全部完成。逐个片段验证接触切换与事件索引一致，
抽样检查全身状态、root、command、原始脚底几何数据未变化，事件状态和窗口索引对应正确。
同时导出全部 clip 的标签变化比例、触地数量、双脚腾空比例、模糊标签比例，
以及旧的无切换片段中哪些现在出现候选触地。
诊断图包括静止、低速斜移、正常前进、快速前进、侧移和转向六种情况的
相对高度、水平速度、高度变化率与新旧接触状态。

## 组合判据全量试验结果

4,951 段、14,857,951 帧均已完成组合判据导出，压缩 NPZ 约 6.26 GiB。
候选触地 714,290 次、离地 719,462 次；原高度规则对应的触地数为 505,655 次。
旧规则下 430 段非零指令且无接触切换的动作，现在均出现候选触地。
这表示规则恢复了其周期结构，不表示这些事件已通过人工或接触力验证。

`locomotion_vx_-0.2_vy_-0.2` 的左右脚候选触地分别为 46、45 次；
正常前进 `vx=1,vy=0` 为 64、64 次；`vx=2,vy=0` 为 96、97 次。
零指令静止片段仍为全程双脚接地，无新增事件。
全部脚-帧标签中新旧差异比例为 28.75%，它不是准确率指标。

8 项单元测试通过；全部 4,951 个文件的事件索引与接触切换一致，
另外抽查 12 段全身关节状态、root、command 和原始几何信号，均与旧导出逐元素一致。
新事件对应的全身状态和窗口索引检查通过；3 段真实数据的多进程恢复检查通过。
对比结果保存在组合输出目录的 `diagnostics/` 下，后续回放应优先检查标签变化较大的片段。
