# 架构说明：六层职责与单向数据流

## 一、六层职责

| 层 | 目录 | 职责 | 输出契约 |
| --- | --- | --- | --- |
| 第 1 层 采集与多路感知 | `perception/` | 取帧、提坐标、打单调时间戳；严禁做任何业务决策 | `ObservationPacket` |
| 第 2 层 世界与状态估计 | `world/` | 滤波去抖、延迟补偿、平台与绳梯归属、人怪相对坐标 | `WorldState` |
| 第 3 层 离线构图与在线规划 | `planner/` | 离线编译地图与六类有向边（含 ↓+跳 下跳）；在线纯函数 A* | 地图 JSON / `RoutePlan` |
| 第 4 层 行为决策 | `brain/` | 同一时刻只允许一个模块掌权：Safety > Event > Combat > Patrol | 目标点 / `KeyRequest` |
| 第 5 层 运动执行 | `motion/` | 把 `RouteStep` 一步步走稳，异常动作兜底 | `KeyRequest(priority=NAV)` |
| 第 6 层 键鼠仲裁与硬件驱动 | `input/` | 优先级仲裁、原子差量发包、急停全松 | `desired_keys` → 硬件 |

层间约束：

- `world/ planner/ motion/ brain/` 严禁 import 任何截图库与硬件 IO 库。
- 只有 `perception/` 接触画面，只有 `input/` 接触键鼠，其余层只依赖 `contracts.py`。
- 人物定位源码基线以 adapter 形式被 `perception/` 消费，其内部命名不得进入本工程契约。

## 二、单向数据流

```text
画面 / 采集卡 / WGC
        ↓
perception   ObservationPacket（带单调 ts）
        ↓
world        WorldState（wx / wy / vx / vy / eff_x / plat_id / rope_id / monsters）
        ↓
brain        选定唯一意图（Safety / Event / Combat / Patrol）→ 目标点
        ↓
planner      RoutePlan / RouteStep（纯函数，无 IO）
        ↓
motion       Navigator 消费 RouteStep → KeyRequest(priority=NAV)
        ↓
input        CommandArbiter 合成 desired_keys → InputService 差量发包 → Transport 硬件
```

- 禁止逆流：下游不得回写上游状态，层与层只通过 `contracts.py` 的结构体传递数据。
- UI 旁路只读：引擎按 10~15Hz 打包不可变 `UIStateSnapshot`，UI 只读消费；UI 指令走异步队列回引擎，UI 线程严禁直接调用 `Navigator` / `StateEstimator` / `InputService`。

## 三、T5.1 安全锁与外部接管（Safety / OverrideGuard）

- **Safety 只产出 `KeyRequest(priority=SAFETY)`**：`active=True` 表示接管停手
  （死亡 / 测谎弹窗 / 掉线 / 血条被遮挡）；`active=False + request!=None`
  表示吃药这类**不掌权**动作，由 `BrainDecision.safety_request` 单独提交，
  掌权者不变，避免每次吃药都触发 Navigator 重置。
- **OverrideGuard 只走 `CommandArbiter` 的 OVERRIDE(90) 互斥租约**：
  `brain/override_guard.py` 不持有 `InputService`、不碰硬件；键盘/鼠标/点击
  全部经仲裁器唯一出口。租约 TTL 夹紧 500~30000ms，心跳续期，看门狗
  30ms 检查 TTL / 仲裁器租约丢失 / owner 断开，任一发生立即全松并恢复 bot。
- **接管期间 bot 完全停手**：`BotRuntime` 检测到租约后跳过 Brain/Navigator，
  只 tick 仲裁器；租约结束必须调用 `Navigator.reset_transient_state_on_resume(now)`
  并重置 Brain，禁止续走旧 `RouteStep`。
- **状态栏优雅降级**：`perception/status_bar.py` 快通道 10Hz HSV 填充率，
  ROI 未配置时在底部带自动探测 HP/MP **成对**薄横条；从未读到过颜色条时
  `available=False`（静默），只有「读到过、随后双条消失」才判 `occluded=True`
  并由 Safety 宽限后停手。OCR 慢通道在独立线程、可注入，缺失不影响快通道。
- `ObservationPacket.status_bar` / `alerts` 由第 1 层写入，第 2 层只做透传
  （`WorldState.status_bar / alerts`），第 4 层 Safety 消费，不参与滤波与平台归属。

## 四、T5.2 断线重连与异常弹窗（ReconnectGuard）

- `brain/reconnect.py` 是 Safety 的子模块，**最先调度**：`disconnected` /
  `login_screen` 需连续 `confirm_frames`（默认 2 帧）确认才激活，单帧误检自动清零。
- 激活后先 `stop_hold_sec` 全松（经仲裁器 SAFETY 空键），再按
  `safety_profile.reconnect.steps` 执行登录步骤；每步的
  `keys / hold_sec / wait_sec / timeout_sec` 全部配置化，步骤之间保持全松。
- `auto_reconnect=false`（默认，先安全停机）或步骤为空时只做安全停手；
  完成模板标定与登录步骤键位后把 `auto_reconnect` 置 true 即启用登录流程。
  步骤超时/完成超时进入 `failed` 安全停机，等告警稳定消失后才恢复。
  公告弹窗（`notice_popup`）走独立的短按键节流，不触发登录流程。
- 模板缺失时第 1 层不会产生对应告警，本模块永不触发；重连完成交还 Patrol 时
  由 `handover_from` 触发 `Navigator.reset_transient_state_on_resume(now)`。
- Safety 的通用 `stop_alerts` 会跳过 ReconnectGuard 负责的告警，
  避免单帧模板误检绕过「两帧确认」。

## 五、T5.3 地图事件（Event）

- `brain/event.py` 是第 4 层 Event，优先级 `Safety(80) > Event(70) > Combat(50) > Patrol`；
  只产出 `KeyRequest(priority=EVENT)`，不碰 `InputService`。
- **红点避人**：`WorldState.red_dots`（小地图世界坐标）在半径内持续
  `trigger_sec` 后全松停手 `pause_sec`，带冷却；`action="channel"` 按蓝图
  预留，仅回退 pause 并标记 `channel_reserved`，不擅自换线。
- **解符文**：`WorldState.rune_pos` 由第 1 层 `perception/rune.py` 的小地图模板
  检测提供（`vision_profile.rune`）；模板缺失时 `rune_pos=None`，事件自然降级。
  靠近且冷却就绪、连续确认后按配置键一次。
- **掉落拾取**：YOLO 通过 `vision_profile.drop_class_ids` 把掉落类别分流到
  `ObservationPacket.drops`（默认空 = 不识别）；Event 只认
  `event_profile.drops.valuable_class_ids / valuable_names` 显式声明的高价值掉落，
  要求框位未桥接、未过期、在人物脚底附近，短暂拾取后立即交还。
- 第 2 层对 `red_dots / rune_pos / drops / yolo_player / cv_player` 只做透传，
  不参与滤波与平台归属。Event 结束交还 Patrol 时同样触发
  `Navigator.reset_transient_state_on_resume(now)`。

## 六、T5.4 异常看门狗（Watchdog）

- `brain/watchdog.py` 的 `SafetyWatchdog` 注入 Safety：
  **软卡死**用「当前位置附近 `area_px × area_px` 小框」计时，持续
  `window_sec` 且期间重规划 ≥ `replan_threshold` 才触发；随后按 SAFETY
  优先级执行 `escape_hold_sec` 的随机方向+跳跃脱困，冷却后重试，
  超过 `max_escapes` 按 `on_exhausted` 安全停机并告警。任何一步完成
  （`note_progress`）都会重置小框与重规划计数。
- **收益兜底**：有 EXP OCR 时以 EXP 增长作为击杀信号；没有 EXP 时退化为
  「长时间无战斗施法」提醒。只产生告警，不夺权。
- **心跳兜底**：`HeartbeatWatchdog` 在独立线程检查 `BotRuntime.tick()` 是否
  长期未回调；超时通过 `CommandArbiter.emergency_stop()`（特权边界）急停。
  另一个兜底是 `snapshot.ready` 长期为 False（`state_not_ready_sec`），
  同样走急停，防感知半死不活时继续发键。
- 所有时间窗、面积、次数、键位与策略来自 `config/watchdog_profile.json`；
  `--no-watchdog` 可整体关闭，`Safety.reset()` / 急停会清空看门狗状态。

## 七、T6.1 UI 控制面板与指令通道

- **单向指令通道**：`ui_tools/commands.py` 的 `CommandInbox` 是唯一 UI→Engine 入口。
  UI 线程只 `post()`（有界队列，满时丢最旧并计数，绝不阻塞）；
  `BotRuntime.tick()` 在**暂停判断之前** `drain()`，因此急停后 UI 的 `resume`
  仍能送达。指令处理与主循环同在感知线程，单消费者串行执行。
- **UI 只写配置、不碰引擎**：`ui_tools/config_io.py` 用临时文件 + `os.replace`
  原子写 JSON；保存后由面板 `post` 一条 `reload_*` 指令，运行时在 tick 内重读。
- **热重载边界**：打怪/技能（`reload_combat`）、安全阈值（`reload_safety`）、
  事件（`reload_event`）、航点（`reload_waypoints`）、禁用边
  （`reload_edge_blacklist`）即时生效；YOLO 模型、采集卡、状态栏 ROI、告警模板、
  硬件串口/接管端口只在下次启动生效，面板上明确标注。
- **禁用危险边**：`config/edge_blacklist.json` 按 `map_id` 存
  `[action, src_plat_id, dst_plat_id, rope_id]`；`PathPlanner.set_disabled_edges()`
  注入后 A* 直接跳过这些边。拓扑画布右键可添加/删除航点、切换边禁用状态。
- **人工测键**：`test_keys` / `release_all` 指令仍通过 `CommandArbiter` 发包，
  `test_keys` 用 SAFETY 优先级压住 NAV/COMBAT，持续 0.08~0.5s 后自动全松；
  暂停/急停会取消未完成的测键；暂停中测键会临时解开仲裁器暂停，结束即恢复。
- **暂停原因可见**：`BotRuntime.runtime_state()`（paused / pause_reason /
  last_error / last_exception / last_traceback / last_alarm）经
  `UIStateSnapshot.runtime` 透传到面板；暂停时显示中文原因，恢复后 1.5s
  仍未解除会提示“恢复未生效”。主循环异常会保留真实异常类型与消息，
  控制台同时打印完整 Traceback，不再只剩一句“主循环异常”。
- **恢复重置宽限**：`pause()` / `emergency_stop()` / `resume()` 都会清空
  `_ready_at`，避免恢复后沿用暂停前的 `state_not_ready` 旧起点而立刻再次急停。
- **省流开关**：关闭后 HUD 不再向引擎拉取采集帧，也不绘制视觉叠加层；
  感知与主循环不受影响。

## 八、T6.2 物理半自动标定

- **采样在 runtime 主循环内**：`ui_tools/calibration.py` 是纯逻辑状态机，
  `BotRuntime.tick` 以 60Hz 采样 `packet.ts / raw_wx / raw_wy`；UI 仍只读
  12Hz 快照（`snapshot.runtime.calibration`），不新增采集线程、不在 UI 线程采样。
- **控制权**：`start_calibration` 自动暂停机器人，临时解开仲裁器暂停并在标定
  窗口内提交方向/jump 键；结束/取消/急停/恢复都会全松并恢复仲裁器暂停态，
  runtime 保持暂停，等用户预览结果后手动恢复。
- **标定项**：跑速与 `obs_lag`（复用 `measure_physics.analyse`）、跳跃
  `gravity = 8H/T²` / `jump_vy0 = -4H/T`、`safe_margin` 按标定移速缩放。
  `feet_offset` 无可靠观测量，由 UI 手动确认；`measurement_step_px` 取当前地图刻度。
- **结果应用**：UI 只把结果合并写入 `physics_profile.json`（原子写），再 post
  `reload_physics`。runtime 全量重建 `StateEstimator / Navigator /
  CharacterActions / Patrol / PathPlanner`，保留当前航点、清空旧路线并保持暂停；
  `StateEstimator.reload_physics` 会保留当前地图的 `measurement_step_px=map` 覆盖。
- **safe_margin 边界**：本轮只写入 profile，不改变已验收的 Navigator 平走钳位逻辑。

## 九、T6.3 Buff 安全窗口与击退守卫

- **Buff 是 Brain 的非掌权动作**：不新增优先级，不改变
  `Safety > Event > Combat > Patrol`。`BrainDecision.buff` 只会在 Combat 判定
  交还 Patrol 后出现；`Safety/Event/Combat` 掌权时绝不补 Buff。
- **安全窗口**：`brain/buff.py` 要求 Navigator `IDLE/SETTLE`、无绳梯、有平台、
  `vx/vy` 连续稳定 N 帧；阈值全部来自 `config/buff_profile.json`。
- **执行与回写**：runtime 用 `NAV` 优先级经 `CommandArbiter` 发键，Buff 期间
  不驱动 Navigator；开始和结束都调用
  `Navigator.reset_transient_state_on_resume(now)`。
  `BuffManager` 区分 `pending / complete / fail`：**只有走完 `cast_lock` 才计为
  已续杯**；被 Combat/Safety/Event 抢占则 `fail()`，按 `retry_delay_sec`
  短冷却后回到安全窗口重试。
- **击退守卫**：`motion/knockback.py` 检测位置/速度突变（排除合法
  `JUMP/DROP/CLIMB/ROPE` 步骤），进入 `guard_sec` 窗口；期间不判到达、
  不重规划、不补 Buff。守卫结束且稳定后，runtime 会**再次**
  `Navigator.reset_transient_state_on_resume(now)` 再恢复巡逻。
- **UI**：Buff/击退配置放在「打怪与技能」Tab 的滚动区，保存后原子写
  `buff_profile.json` 并 post `reload_buff` 热重载；顶栏导航态可显示
  `BUFF / KNOCKBACK`。
