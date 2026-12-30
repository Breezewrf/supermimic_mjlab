# 回放跌倒恢复（Playback Fall Recovery）

[English](FallRecovery.md)

SuperMimic 回放内置了一套**默认开启、物理连续的跌倒恢复模块**（`PlaybackRecovery`，位于 `src/tasks/supermimic/rl/recovery.py`）。使用 `scripts/play_supermimic.py` 进行常规 checkpoint 回放时会自动启用，全过程**不重置物理状态、不瞬移机器人**。

该方案不需要单独训练起身策略，而是复用同一个运动跟踪策略（`policy_best.pt`），通过多阶段状态机与参考轨迹热切换实现安全、平稳的跌倒恢复：

```
正常跟踪 ─(检测到摔倒)─▶ Damping 阻尼模式 ─(落地稳住)─▶ 软刚度 PD 预摆位 (Prepose)
                               ▲                                │
                               │ (失败 / 卡住)                   ├── 仰卧 (fwd_z > 0.30) ──▶ 仰卧翻身 ──(俯卧)──┐
                               │                                │                                             ▼
                               └────────────────────────────────┴── 侧卧 / 俯卧 ────────────────────────▶ 俯卧起身
                                                                                                              │
                                                                                                  (站稳保持)  │
                                                                                                              ▼
                                                                                                   平滑桥接回归原动作
```

---

## 使用方式

使用 `scripts/play_supermimic.py` 加载 `--checkpoint`（且未启用 `--termination` 或 `--world-model`）时，fall recovery **默认开启**：

```bash
python scripts/play_supermimic.py \
  --device cuda:0 \
  --checkpoint checkpoints/best/policy_best.pt \
  --motion-dir src/assets/motions/g1/lafan1_npz \
  --clips walk1_subject1 \
  --loop
```

常用控制参数：

- `--no-recovery`：关闭自动跌倒恢复。
- `--start-prone`：以俯卧姿态（`z = 0.26 m`）初始化，直接测试起身流程。
- `--push <N>`：在 `t = 2.0 s` 时对骨盆施加持续 `0.2 s` 的世界 X 向推力（单位 N，例如 `--push -850` 或 `--push 850`）。
- 原生 viewer 默认开启鼠标外力扰动（双击机器人刚体后按住 Ctrl 拖拽即可推倒）。

恢复过程中的关键事件（`damping`、`rollover`、`getup`、`resume`、`resume_speed_m_s`、`hold_drift_m`、`pelvis_z`）会实时打印并写入输出 JSON 报告的 `recovery_events` 字段。

---

## 方法详解

### 1. 独立恢复动作库（`src/assets/recovery/g1_recovery.npz`）

`PlaybackRecovery` 默认直接加载仓库内置的独立恢复动作文件 `src/assets/recovery/g1_recovery.npz`（约 311 KiB，包含 22 个精简片段共 2,902 帧），无需本地准备完整的 LAFAN1 目录即可开箱使用，并自动适配 `g1_29dof` 与 `g1_23dof`。若该文件不存在，会自动回退到从 LAFAN1 目录实时提取。

修改 `MAX_RISE_SPEED` 或 `CLIPS` 后，可用导出脚本重新生成：

```bash
python scripts/data/export_recovery_bank.py
```

离线提取流程（`scripts/data/export_recovery_bank.py` / `PlaybackRecovery.__init__`）从 LAFAN1 加载 4 条起身动作（`CLIPS`：`fallAndGetUp1_subject1`、`fallAndGetUp1_subject5`、`fallAndGetUp2_subject3`、`fallAndGetUp3_subject1`），并分别构建两棵 KD-Tree：

1. **俯卧起身库（`rises()`，`self.tree`）**：
   - 提取由低位（`z < 0.36 m`）过渡到持续直立（`z > 0.69 m` 且 `R[2,2] > 0.8` 持续 ≥ 25 帧 / 0.5 s）的起身片段。
   - **跑动过滤**：剔除起身过程及站起后 0.5 s 内最大水平速度超过 `MAX_RISE_SPEED`（`0.7 m/s`）的片段，彻底避免起身后伴随跑动/冲刺。
   - **仰卧直起过滤**：要求起身过程必须经过背面朝上/俯卧支撑姿态（`min(R[:, 2, 0]) < -0.35`），剔除依赖猛甩躯干冲量的仰卧直起动作，只保留手膝撑起的稳定俯卧起身。
   - **末段减速制动与静止保持（`finish()`）**：在站立帧前 `LEAD = 30` 帧（0.6 s）做时间减速、水平 XY 刹车归零并平滑过渡到默认站姿 `standing(pose, default_q)`（`z = 0.757 m`，仅保留 yaw），随后原地静止保持 `HOLD = 65` 帧（1.3 s）。
2. **独立仰卧翻身库（`rollovers()`，`self.roll_tree`）**：
   - 单独提取所有低速（`<= 0.8 m/s`）的 `仰卧 (z < 0.35 m, fwd_z > 0.45) → 俯卧 (z < 0.45 m, fwd_z < -0.50)` 翻身片段，左右翻身方向均衡。
   - 将翻身与起身解耦后，既消除了相位累积误差，也能复用那些“翻身很稳但后续起立带跑动”的优质翻身段。
3. **足底贴地修正与速度重建（`ground()`、`reference()`）**：
   - 通过 `G1Kinematics` 计算左右脚踝各 4 个足底碰撞球（`*_foot{1..4}_collision`）的最低点离地间隙，经高斯平滑修正根部高度 `z`，再重新微分求得 6 个完整的 SuperMimic 参考张量。
4. **航向不变姿态检索特征（`features()`）**：
   - 使用骨盆/躯干局部 Z 轴（权重 `3`、`2`）、骨盆高度 `z`（`5`）、关节位置（`0.45`）、骨盆局部角速度（`0.09`）和关节速度（`0.025`）构建 `cKDTree`，天然对水平位置和 yaw 航向不变。

### 2. 在线恢复状态机（`update()` 与 `step()`）

每步控制周期（`STEP_DT = 0.02 s`，50 Hz）按如下流程执行：

1. **摔倒检测与滞回保护**：
   - 判定条件：`z < 0.56 m` 且（低于当前参考高度 `> 0.25 m` 或直立度偏差 `> 0.8`）。
   - 连续满足 `DAMPING_TRIGGER` 帧（0.08 s）立即切入 **damping mode**，截断 loco policy 输出，防止空中或落地瞬间剧烈蹬腿。
   - 加入滞回保护：一旦进入 damping，除非恢复直立（`z > 0.65 m` 且 `tilt > 0.75`）或进入恢复流程，否则不会因落地弹跳瞬间切回 loco policy。
2. **Damping 阻尼模式**：
   - 在 `step()` 中临时覆盖 MuJoCo position actuator 参数（在 `finally:` 中无条件恢复原值）：
     - 将刚度 `kp` 降至 `DAMPING_KP_SCALE`（8%）并指向默认中立姿态 `default_joint_pos`，既保持落地柔顺卸力，又避免手脚在重力下压扭到奇怪角度；
     - 将阻尼 `kd` 放大 `DAMPING_SCALE`（`8.0`）倍，并设单关节最低下限 `DAMPING_MIN_KD`（`8.0 N·m·s/rad`）兜底肩/肘/腕/踝等小关节。
   - 至少维持 `DAMPING_MIN_STEPS` 帧，且等待机器人落地减速（`vz > -0.4 m/s` 且 `vxy < 1.5 m/s`，最长不超过 `DAMPING_MAX_STEPS` 帧）。
3. **软刚度 PD 平滑预摆位（`prepose`）**：
   - 落地稳住后检测骨盆前向轴世界 Z 分量（`fwd_z = 2 * (x*z - w*y)`）：
     - **背面朝下（仰卧，`fwd_z > 0.30`）**：在 `roll_tree` 中匹配最接近的翻身起始帧；
     - **侧卧或俯卧（`fwd_z <= 0.30`）**：在 `tree` 中匹配最接近的俯卧起身起始帧。
   - 在 `PREPOSE_STEPS` 帧内按五次多项式 `smooth(u)` 同步平滑过渡 `kp`（`DAMPING_KP_SCALE → 1.0`）、`kd`（阻尼值 → `1.0x`）以及关节目标（`q_settled → q_ref[0]`），消除交接给策略瞬间的刚度与关节角跳变。
4. **两阶段执行（仰卧翻身 → 俯卧起身）与重试**：
   - **翻身阶段**：将翻身片段按当前位置和 `torso_link` yaw 刚性对齐后，通过 `PlaybackView` 热替换当前 clip。一旦检测到翻至俯卧（`fwd_z < -0.35` 且 `z < 0.55 m`），立即按当前实际姿态重新匹配并无缝切入俯卧起身。
   - **俯卧起身阶段**：跟踪起身参考，当 `frame >= upright + 25` 且连续 15 帧（0.3 s）满足站稳判据（`z > 0.67 m`、`tilt > 0.8`、`|ω| < 2 rad/s`、`vxy < 0.45 m/s`）时进入回归。
   - **提前重试与越界保护**：若参考已到 `upright` 而机器人仍倒地（`z < 0.45 m` 或 `tilt < 0.4`），或翻身/起身超时，会先柔和切回 damping → prepose 再重试；damping/prepose 期间自动钳位 `env.frame_id <= length - 3`，且 `PlaybackView.get_frame()` 对索引做边界钳位，防止误触 `motion_end` 重置或 CUDA 索引越界。
5. **平滑回归原动作（`rejoin()`）**：
   - 在原动作 `[resume - 25, resume + 51)` 窗口内（钳位 `<= length - 2`）寻找关节角 L2 最近的帧 `j`。
   - 生成 `BRIDGE = 25` 帧（0.5 s）带足底贴地修正的过渡轨迹，从原地默认站姿平滑加速接回原动作，并按当前机器人 XY 和**实际** `torso_link` yaw 对齐后恢复正常回放。

---

## 参数速查表与调参指南

以下参数位于 `src/tasks/supermimic/rl/recovery.py` 顶部（控制频率 50 Hz，**1 step = 0.02 s**，5 steps = 0.10 s）：

| 参数 | 含义 | 当前值 | 推荐范围 | 调大 / 调小的效果 |
| --- | --- | :---: | :---: | --- |
| `MAX_RISE_SPEED` | 过滤起身参考库的水平速度上限（m/s） | `0.7` | `0.6 ~ 0.9` | **调小**：只留最原地静止的起身，漂移更小，但库里动作变少；**调大**：姿态覆盖更全，但可能混入起身后带前冲步的动作 |
| `DAMPING_TRIGGER` | 连续检测到摔倒多少帧切入 damping | `4`（0.08 s） | `3 ~ 6` | **调小**：反应更快、更早截断 loco 蹬腿，但剧烈动作可能误触；**调大**：防误触更稳，但倒地初期可能多蹬 1～2 帧 |
| `DAMPING_MIN_STEPS` | damping 最少维持帧数 | `25`（0.50 s） | `25 ~ 60` | **调大**：落地后停顿更久、更从容；**调小**：更快开始翻身/起身（`25` = 0.5 s 紧凑，`50` = 1.0 s 从容） |
| `DAMPING_MAX_STEPS` | 等待落地减速的最大帧数上限 | `100`（2.0 s） | `65 ~ 250` | 只有机器人持续被拖着滑动时才会触及上限；设为 `DAMPING_MIN_STEPS + 40~100` 即可，避免卡死 |
| `PREPOSE_STEPS` | damping → 起身起始姿的平滑预摆位帧数 | `50`（1.0 s） | `10 ~ 50` | **调大**：关节从落地姿摆到起身起始姿更慢更柔和、力矩更小；**调小**：切换更干脆（`10` = 0.2 s 干脆，`20~50` = 非常柔和） |
| `DAMPING_SCALE` | 阻尼模式下原始 `kd` 的放大倍数 | `8.0` | `5.0 ~ 10.0` | **调大**：大关节（髋/膝/腰）更“黏”、抑制甩动更强；超过 `12` 可能显得发僵 |
| `DAMPING_MIN_KD` | 所有关节阻尼下限（N·m·s/rad） | `8.0` | `5.0 ~ 12.0` | 专门兜底肩/肘/腕/踝等原本 `kd` 很小（0.9～1.8）的小关节，防止手臂和脚踝乱晃 |
| `DAMPING_KP_SCALE` | 阻尼模式下指向 `default_joint_pos` 的软回中刚度比例 | `0.08`（8%） | `0.05 ~ 0.15` | **调大**：手脚更接近自然中立姿、不容易压扭；**调小**（趋近 `0`）：更像纯断电卸力，但落地久了四肢容易被重力压歪 |

### 按现象快速调参

- **摔倒后腿还是会蹬一下才软下来** → `DAMPING_TRIGGER` 降到 `3`（0.06 s）。
- **落地后四肢还是有点扭/塌** → `DAMPING_KP_SCALE` 提到 `0.12`，或 `DAMPING_MIN_KD` 提到 `10.0`。
- **落地时机器人像硬块一样弹一下、不够柔顺** → `DAMPING_KP_SCALE` 降到 `0.04 ~ 0.05`，`DAMPING_SCALE` 降到 `5.0 ~ 6.0`。
- **从躺着切到开始起身那一瞬间动作偏猛** → `PREPOSE_STEPS` 调大到 `20 ~ 50`。
- **倒地后等太久才起来 / 想更干脆** → `DAMPING_MIN_STEPS` 调小到 `25 ~ 35`。

---

## 15 组压测演进对比

### 压测条件与推力扰动设计

所有迭代均在 `g1_29dof` 真实 MuJoCo 物理环境下，使用 `checkpoints/best/policy_best.pt` 回放 `walk1_subject1` 进行固定压测（`terminate_on_failure=False`，50 Hz；单次摔倒场景跑 700 步 / 14 s，双次推倒场景跑 900 步 / 18 s，共 **15 组场景、16 次摔倒**）：

- **4 组倒地初始姿态**（骨盆高度 `z = 0.26 m`，关节为 `default_joint_pos`，初始速度为 0）：
  - `start_prone`（俯卧，pitch +90°）、`start_supine`（仰卧，pitch -90°）、`start_left_side`（左侧卧，roll +90°）、`start_right_side`（右侧卧，roll -90°）。
- **10 组单次推力扰动**（对骨盆施加持续 `0.20 s` / 10 个控制步的世界系水平推力）：
  - `t = 2.0 s`（第 `100..109` 步）：`-850 N X`、`+850 N X`、`-1200 N X`、`+1200 N X`、`+850 N Y`、`-850 N Y`、`(+600, +600) N XY`（斜向合力约 849 N）、`(-600, -600) N XY`（斜向合力约 849 N）。
  - `t = 5.0 s`（第 `250..259` 步）：`-850 N X`、`+850 N Y`。
- **1 组连续双次推力扰动**（同一 clip 内连续摔倒 2 次）：
  - `t = 2.0 s`（第 `100..109` 步）施加 `-850 N X`，起身回归后于 `t = 8.0 s`（第 `400..409` 步）再次施加 `+850 N X`。

### 各阶段演进对比

| 阶段 | 总成功率 | 一次起身成功率 | 平均起身耗时 `t_rec` | 平均站稳漂移 `hold_drift_m` | 回归后二次摔倒 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 初始基线（仅过滤跑动起身） | 15/15 (100%) | 7/16 (43.8%) | 3.47 s | 0.55 m | 0/15 |
| + 落地减速触发 / 提前重试 / 实际朝向对齐 | 15/15 (100%) | 8/16 (50.0%) | 2.90 s | 0.37 m | 0/15 |
| + Damping 模式（0.50 s）+ 软刚度预摆位（0.20 s） | 15/15 (100%) | 11/16 (68.8%) | 2.99 s | 0.26 m | 0/15 |
| + 剔除仰卧直起（9 段经俯卧起身） | 15/15 (100%) | 12/16 (75.0%) | 3.38 s | **0.07 m** | 0/15 |
| **+ 独立仰卧翻身阶段（13 段翻身 + 9 段起身）** | **15/15 (100%)** | **15/16 (93.8%)** | 3.42 s | **0.09 m** | **0/15** |

*注：上表对比均在 `DAMPING_MIN_STEPS = 25`（0.50 s）、`PREPOSE_STEPS = 10`（0.20 s）的统一配置下测得；若调大 `PREPOSE_STEPS`（如 `50` / 1.0 s），会增加约 0.8 s 过渡时间以换取更柔和的预摆位力矩。*

---

## 适用范围与限制

- **仅用于单环境回放**：需要 `--num-envs 1`，且不能与 `--termination` 或 `--world-model` 同时使用；不参与训练和批量 headless 评测。
- **依赖策略的起身跟踪能力**：由于复用跟踪策略，checkpoint 训练数据需包含起身/接地动作分布才能稳定起立。
- **G1 形态相关常量**：高度阈值（`0.56 / 0.67 / 0.757 m`）和足底碰撞球命名（`*_foot{1..4}_collision`）针对 G1 机器人配置。
