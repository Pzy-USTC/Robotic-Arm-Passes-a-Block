# 组会汇报：从 ACT 训练到 RUA 式原语控制（Piper 抓橙块放银板 → 递物）

## 一、背景与平台

- 硬件：AgileX Piper 六轴机械臂 + 腕部 D435i（USB2，640×480@30fps），主控 Jetson Orin（29G 内存、sm_87、LeRobot v0.7.0）。
- 任务：桌面抓取橙色方块 → 放到银色板上；进一步尝试把方块递到人手上。

## 二、第一阶段：ACT 端到端策略

1. 数据：自录 `orange_cube_to_silver`，26 条示教、15503 帧、30fps，图像经 `H_fixed.npy` 单应 warp。
2. 训练：ACT（chunk_size=100、use_vae），Orin 开 MAXN 功率模式 + bf16 混合精度：训练速度 1.05→2.09 step/s，20000 步约 2.6 小时。
3. 部署踩坑与修复：
   - 观测单位错配（`observation.state` 是总线 raw 计数，部署时误喂弧度）→ 模型根本夹不住；改回 raw + 统一 30Hz 后能夹；
   - 开环 chunk 边界跳变 → 引入 temporal ensemble：晃动消失但夹爪渐进开口被平均 → 「只抓不放」；
   - 最终用标准开环 chunk + 匹配速度跑通一次完整「抓→运→放」，但重复性差；
   - 复盘发现：示教抓取姿态 z 轴倾 27°、夹爪闭合轴下倾约 25°。

## 三、第二阶段：RUA 式最小原语 + 几何闭环

### 3.1 为什么用原语而不用端到端 VLA
- 3B 级 VLA 在 Orin 上可跑但吃数据，且本任务真正难的是**精确几何对准与夹取**而非语义；端到端把两件事耦在一起，误差不可解释、不可修。
- RUA 接口设计的「倒 U 型规律」：接口过窄（去掉 move_pose 成功率 61.3%→41.2%）或过宽（自由编程 51%→24.45%）都不行；最优是**最小完备接口**（ground/move_pose/move_delta/set_gripper/finish）。我们照搬这套设计原则。
- **语义-像素解耦**（RUA 中 27B 主模型只输出自然语言 query，像素由冻结的 MolmoPoint 定位，带来 +21.5 个点）：我们让 VLM 只输出「要哪个物体/下一步原语」的短 JSON，像素由独立模块解析，VLM 永不输出坐标/关节角——防幻觉，也缩短输出（3B 短 JSON ~5s/次，一次长计划 24s 还被截断）。

### 3.2 原语定义与 agent 循环（`piper_rua_agent.py`）
- `ground(query)`：语义 query → 颜色掩码 → 3D 位置。橙色走深度顶面中心（3.3），银色板走 2D+可达区裁剪：只保留投影后落在 X∈[0.15,0.55]、|Y|≤0.28 的掩码像素求中心；blob 贴画面边缘时告警，精修时沿用旧锚点。
- `move_pose(target, height)`：把**指尖中心**移到锚点 XY、离桌 height：`link6_xy = anchor_xy − TOOL_OFF_xy`，z = `TABLE_Z + height`；工作空间边界检查 → IK（种子=当前关节，位置+姿态加权，位置 err>5mm 拒绝）→ `slow_move`（0.3 rad/s）→ 跟踪误差 >0.10 rad 中止。
- `move_delta(dx,dy,dz)`：当前 EE 位置加增量，同样 IK/限速/校验。
- `servo(target, height, iters)`：look-move-look 3D 伺服（3.4）。
- `set_gripper(open|close)`：发 GripperCtrl；`close` 后读实测开口 `live_grip`，<12mm 判空合并抛 `empty_grasp` 中止（不抬臂，方块留在原地）。
- `finish()`：结束回 home，保持当前夹爪目标（握着东西回去不掉）。
- VLM 循环：每步把腕部图像 + 任务文本 + 已完成原语列表 + 锚点 XY + 夹爪状态喂给 Qwen2.5-VL-3B，要求只输出一个 JSON 原语（max_new_tokens=48，确定性解码）；解析失败/不在白名单 → 回退 `SCRIPTED` 下一步。`--scripted` 直接按固定原语序列跑。
- 安全与生命周期：启动检查使能（3s 倒计时）→ 回 home → 夹爪复位 0.038 → 走到 OBS 观察位 → 执行；异常/空合 → 慢速回 home 保持使能悬停。

### 3.3 视觉 grounding：从 2D 质心到深度顶面 3D
- 橙色掩码：HSV（H 4–26，S≥110，V≥90），最大连通域（面积≥300）；银色板：HSV（H 85–125，S 25–120，V 70–150，V≤150 排除偏亮墙面）。
- **深度顶面中心**（`vision_geo.top_face_center`）：D435i color+depth 同开（USB2 实测 30fps 可），`rs.align(color)` 对齐 → 掩码像素带深度反投影成相机系 3D → 乘手眼外参到 base 系 → 取 z 的 95 分位 `z_t`，筛 `|z−z_t|≤6mm` 的最高水平带（顶面，侧面被剔）→ 求 3D 均值得顶面中心 (x,y,z_top)。腐蚀 2px 防深度渗边。合成立方体测试 XY 误差 2.0–2.1mm（2D 质心+投桌面平面为 6–10mm 且随视角变）。
- 兜底：深度不可用时退回 2D 质心反投影（像素→射线与桌面平面求交）并减固定质心偏差 (8,−3)mm；`--no-depth` 强制 2D 基线。

### 3.4 look-move-look 3D 伺服与抓取执行
- `servo`：在方块上方 0.26m 重新抓帧 → 深度顶面中心量方块 → 与当前目标比误差 `(ex,ey)`（<3mm 收敛）→ 误差限幅 ±2cm 加到目标 → `move_to` 上方 → 最多 3 轮。实测 0.5mm 直接收敛。
- 抓取姿态 `R_GRASP`（来自示教）：从 26 条示教中自动挑出各条的「抓取帧」——判据是实测夹爪开口（`observation.state` 末维）连续 12 帧稳在 0.030–0.040 m 且之前处于张开平台（>0.045），并在该帧附近能检出橙块（边缘 0.1 s 窗口内最近的有效橙色掩码）→ 取这些帧（25 条有效）关节角做 URDF FK 得旋转矩阵 → 平均后经 SVD 投影回 SO(3) 得 `R_GRASP`（z 轴倾 26.9°、闭合轴 y 下倾约 25°，即示教本身是斜着下爪）；IK 以位置权 1、姿态权 0.35 使用它，实测姿态误差 2.3°。
- 抓取高度：初始取示教抓取帧 FK 的 link6 z 均值（base 系 0.1285 m，≈TABLE_Z+0.1415）→ `GRASP_H = 0.140`；后续按深度实测方块高度（33mm）与空合调试改为 0.132（指尖落方块中下部）。
- 说明：示教数据只提供「怎么抓（姿态）和抓多深（高度）」的统计先验，以及早期「从示教反推手眼」的一次尝试（后被 AprilTag 标定取代）；下降/合爪/抬升/平移/下放的原语序列是脚本写的，grounding 是 HSV+深度，IK/坐标来自 URDF 与 AprilTag 标定，均不依赖示教。
- 指尖偏置补偿：`TOOL_OFF = 0.1358 · R_GRASP[:,2] = (0.0614, −0.0026, −0.1211) m`（link6 原点→手指 joint7/8 中心的 URDF 几何），`move_pose` 把锚点反补到 link6 目标。
- 完整脚本化序列：ground 橙块 → ground 银板 → 上方 0.30 → servo 0.26 → **张开 0.075** → 下降 0.132 → 合爪（空合保护）→ 抬 0.30 → 银板上方 0.30 → 下放 0.17 → 张开 → 抬 0.30 → finish。
- 关键教训：抓空排查中 2D 质心偏差（三视角互差 6–8mm）、斜视视差（投影差 1.4cm）都真实存在，但**决定性 bug 是下降前漏了 `set_gripper open`**（夹爪停在 0.038 只比方块宽 3mm，一合就刮走方块）；修后一次成功 `live_grip=0.0346`，`--no-depth` 的 2D 版也能抓到，3D 定位把余量从 ~1cm 压到 ~2–3mm。

### 3.5 几何层
- FK/IK：官方 `piper_description.urdf` 解析 joint1..6；FK 与 piper_sdk（dh_is_offset=0x01）平均差 0.10mm；IK 阻尼最小二乘（数值雅可比，位置权 1/姿态权 0.35，关节限位截断），闭环 0.007mm。
- 眼在手上标定（`calib_handeye.py`，AprilTag 36h11、0.10m）：机械臂走 15 个 ±0.08–0.13 rad 位姿、9 个检出 → `solvePnP(IPPE_SQUARE)` rms 0.41px → `cv2.calibrateHandEye` 5 方法按「板在 base 系位姿跨帧散布」选优（DANIILIDIS 7.6mm）→ torch 联合优化 `T_link6_cam`+板位姿，重投影 8.46→2.21px；现场标签中心反投影验证 XY 3.8mm。
- 坐标转换：`T_base_cam(q) = FK(q) @ T_link6_cam`；像素→平面用射线与水平面求交，`eye.project` 做反向核对。

## 四、第三阶段：递物到人手的原型

- 手部检测：MediaPipe HandLandmarker（tasks API + `hand_landmarker.task`），21 关键点；掌心（landmark 9）像素 + 关键点深度最小值（前景）→ 深度反投影 + 手眼外参得掌心 3D。
- 流程：多视角扫找方块 → 深度抓取（live_grip 确认）→ 举着方块巡视角找手 → 掌心上方位（+7cm）停 1.2s → 松手 → 抬升 → 回 home。
- 迭代：掌心深度中位数→最小值；找手加 look-around 且找不到时逐级抬臂（j2 后仰 / j5 抬高，最多 4 级）；修掉 `move_tip` 把指尖高度当 link6 高度导致的 12cm 放低 bug。

## 五、当前状态、局限与下一步

- 已完成：ACT 训练与部署问题闭环；RUA 式原语执行层、手眼标定、深度定位、3D 伺服、空合保护；「抓块→放银板」稳定；「抓块→找手→送手上方→松手」原型可跑。
- 局限：grounding 目前是硬编码 HSV 颜色掩码（只能认橙色方块、银色板），抓取高度是按本方块 33mm 高定的常量，换物体需改；递物是开环定点投放（无手部姿态/松手时机推理、无接触/力矩反馈、无柔顺控制，手在动接不住）；腕部相机近距盲区；VLM 分步决策循环尚未完整实跑；深度反推桌面 z 与标定板 z 有 ~15mm 系统差待对齐。
- 下一步：
  1. **物体泛化（抓橙块之外的东西）**：执行层（IK、手眼标定、深度顶面定位、servo、空合保护）本身是物体无关的；把 grounding 从颜色掩码换成深度前景分割（深度图减桌面平面 → 取凸起物块 → 深度 3D 中心）或加检测器；抓取高度由深度测出的顶面 z 动态计算（取物体中部），不再用固定 `GRASP_H`；语义选物交给 VLM（给它候选块/框，由模型选目标）；
  2. VLM 驱动全流程验证；
  3. 接近减速 + 接触检测 + 阻抗控制做真正递物；
  4. 恢复相机到示教位，或用方块贴 AprilTag 一次性标定 TCP 与深度偏差。

## 附：关键文件（Orin `~/piper_pickup_deploy/mycode/`）

- `piper_ik.py`（URDF FK/IK）、`vision_geo.py`（像素↔base、深度顶面 3D）、`eye_in_hand.npz`（AprilTag 标定外参）
- `piper_rua_agent.py`（五原语 agent：ground/move_pose/servo/set_gripper/finish；`--scripted` 跑全流程，`--no-depth` 回 2D 基线）
- `handover.py`（抓块 + MediaPipe 找手 + 递物）
- `grasp_probe.py`（偏移试抓）、`search_cube.py`（巡视角找方块）、`calib_handeye.py`（AprilTag 标定）
- `vlm_bench.py`（Qwen2.5-VL-3B 基准）
