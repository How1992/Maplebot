"""跨层数据契约：第 1~6 层唯一共享的结构定义。

命名红线：只允许使用本文件中的名称；禁止引入 InputDriver / TrackerResult /
MainViewResult 等参考实现命名。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# KeyRequest.priority 取值：数值越大优先级越高
EMERGENCY = 100
OVERRIDE = 90
SAFETY = 80
EVENT = 70
COMBAT = 50
NAV = 20


@dataclass
class MinimapView:
    """第 1 层小地图视口段：内画布框 + 卷轴逆解结果（供回放排错）。

    - ``scroll_offset_x/y``：视口左上角在完整 Canvas 上的偏移（显示比例后的像素）。
    - ``matched_x/y``：该轴 offset 是否已确定（模板匹配成功，或该轴根本不滚动）；
      offset==0 是合法匹配结果，不能用「offset 为 0」反推「没匹配上」。
    - ``match_score`` / ``match_reason``：匹配得分与判定原因（matched / no_scroll /
      consensus_pending / fallback_geometry / canvas_unavailable / no_geometry）。
    - ``dot``：人物黄点在内画布里的亚像素位置（源码 ``subpixel_pos`` 口径），
      仅供预览按源码画「小地图框 + 黄点圈」，不参与世界坐标换算。
    """

    inner_box: tuple[int, int, int, int] | None = None
    scroll_offset_x: float = 0.0
    scroll_offset_y: float = 0.0
    matched_x: bool = False
    matched_y: bool = False
    match_score: float = 0.0
    match_reason: str = ""
    dot: tuple[float, float] | None = None


@dataclass
class VisionView:
    """第 1 层视觉段（T4.1）：YOLO 批次元数据 + 帧间桥接状态。

    - ``frame_id``：本帧序号（视觉适配层内单调递增，仅用于批次配对，不对外承诺连续性）；
    - ``batch_ts`` / ``batch_frame_id``：本帧挂载的推理结果**所属那一帧**的取帧时刻与序号。
      异步推理必然晚于取帧，攻击判定的新鲜度只认这两个值，不认本帧 ``ts``；
    - ``camera_dx / camera_dy``：批次帧 → 本帧的累计相机位移（帧像素，以画面内容位移表示，
      框位直接叠加该值即可对齐到本帧）；
    - ``flow_inlier_ratio``：本帧光流内点率；
    - ``bridged``：框位是否经过光流桥接（渲染连续性，不代表真实模型命中）；
    - ``usable_for_attack``：本帧几何是否可用于攻击判定（真实模型命中 + 桥接可信）；
    - ``reset_reason``：本帧触发的重置原因（空串表示未重置）。

    渲染连续性与攻击判定严格解耦：``bridged=True`` 只说明框位被位移过，
    是否新鲜一律看 ``batch_ts``；重置帧（镜头大跳变 / 内点率过低 / 切图 / 瞬移 /
    过期批次）一律 ``usable_for_attack=False``。
    """

    frame_id: int = 0
    batch_ts: float | None = None
    batch_frame_id: int | None = None
    camera_dx: float = 0.0
    camera_dy: float = 0.0
    flow_inlier_ratio: float = 0.0
    bridged: bool = False
    usable_for_attack: bool = False
    reset_reason: str = ""


@dataclass(frozen=True)
class StatusBar:
    """第 1 层底部状态栏读数（T5.1）。

    - 快通道：HSV 颜色条填充率（10Hz，近零延迟），给 Safety 吃药判定；
    - 慢通道：可选 OCR（0.5~1Hz，后台线程）取精确百分比与 EXP 整数；
    - ``occluded`` 只表示「曾经读到过颜色条、本帧突然两条都消失」，
      用于区分「血条被弹窗遮挡」与「状态栏从未配置好」——后者必须优雅降级，
      绝不能让 Safety 误停手。
    """

    ts: float
    hp_pct: float | None = None
    mp_pct: float | None = None
    exp_pct: float | None = None
    exp_int: int | None = None
    available: bool = False
    occluded: bool = False
    source: str = ""  # hsv / hsv+ocr / unavailable


@dataclass
class ObservationPacket:
    """第 1 层输出：一帧内的全部原始观测，不含任何业务决策。

    ``rune_pos`` 只放符文专用检测结果；普通传送门蓝圈一律走 ``portals``，
    不得混入 ``rune_pos``（避免误触发解符文）。

    ``monsters`` / ``yolo_player`` 的字典字段由第 1 层视觉适配层填充（T4.1）：
    ``cls / name / score / bbox=(x1,y1,x2,y2) / cx / cy / obs_ts / frame_id /
    bridged / state``，玩家另有 ``facing``（left/right/center）与 ``feet``。
    """

    ts: float
    raw_wx: float | None
    raw_wy: float | None
    red_dots: list[tuple[float, float]] = field(default_factory=list)
    rune_pos: tuple[float, float] | None = None
    monsters: list[dict[str, Any]] = field(default_factory=list)
    drops: list[dict[str, Any]] = field(default_factory=list)
    yolo_player: dict[str, Any] | None = None
    cv_player: dict[str, Any] | None = None
    alerts: list[str] = field(default_factory=list)
    minimap_view: MinimapView | None = None
    portals: list[tuple[float, float]] = field(default_factory=list)
    vision: VisionView | None = None
    status_bar: StatusBar | None = None
    # CV 失配诊断（vendor 名牌诊断 top reason 摘要，供锚点丢失脱困日志复核）。
    cv_miss_reason: str = ""


@dataclass
class WorldState:
    """第 2 层输出：可直接用于决策的干净世界状态。

    ``status_bar`` / ``alerts`` / ``red_dots`` / ``rune_pos`` / ``drops`` /
    ``yolo_player`` / ``cv_player`` 是第 1 层观测的透传字段：它们不参与滤波与
    平台归属，只供第 4 层 Safety / Event 消费，保持「决策层只看 WorldState」的单一入口。
    """

    wx: float
    wy: float
    vx: float
    vy: float
    eff_x: float
    plat_id: int | None
    rope_id: int | None
    monsters: list[dict[str, Any]] = field(default_factory=list)
    status_bar: StatusBar | None = None
    alerts: tuple[str, ...] = ()
    red_dots: tuple[tuple[float, float], ...] = ()
    rune_pos: tuple[float, float] | None = None
    drops: tuple[dict[str, Any], ...] = ()
    yolo_player: dict[str, Any] | None = None
    cv_player: dict[str, Any] | None = None
    # 第 2 层守卫只读快照：由 MonsterFusion 生成，含守卫元数据与屏幕/世界坐标。
    active_guards: list[dict[str, Any]] = field(default_factory=list)
    # 屏幕人物锚点诊断：cv / yolo / world_predicted / rooted / none。
    anchor_source: str = "none"
    anchor_lost_sec: float = 0.0
    cv_miss_reason: str = ""


@dataclass(frozen=True)
class RopeStage:
    """ROPE_CHAIN 中的一根绳阶段参数（按文档板块五「双绳侧跳映射条件」）。

    - ``catch_y``：进入该绳时预计抓到的脚底高度；
    - ``launch_y``：离开该绳起跳时的脚底高度（中间绳=侧跳下一根绳；末绳=跳向目标平台）；
    - ``launch_dir``：离开该绳时的水平方向（+1 右 / -1 左）；
    - ``entry_vertical`` / ``entry_dir``：仅首根绳使用——从平台抓绳是原地跳+上（垂直），
      还是带方向助跑/斜跳抓绳。
    """

    rope_id: int
    x: float
    y_top: float
    y_bottom: float
    catch_y: float
    launch_y: float
    launch_dir: int
    entry_vertical: bool = False
    entry_dir: int = 0

    def to_dict(self) -> dict:
        return {
            "rope_id": self.rope_id,
            "x": self.x,
            "y_top": self.y_top,
            "y_bottom": self.y_bottom,
            "catch_y": self.catch_y,
            "launch_y": self.launch_y,
            "launch_dir": self.launch_dir,
            "entry_vertical": self.entry_vertical,
            "entry_dir": self.entry_dir,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RopeStage":
        return cls(
            rope_id=int(data["rope_id"]),
            x=float(data["x"]),
            y_top=float(data["y_top"]),
            y_bottom=float(data["y_bottom"]),
            catch_y=float(data["catch_y"]),
            launch_y=float(data["launch_y"]),
            launch_dir=int(data.get("launch_dir", 0)),
            entry_vertical=bool(data.get("entry_vertical", False)),
            entry_dir=int(data.get("entry_dir", 0)),
        )


@dataclass
class RouteStep:
    """第 3 层输出的一条有向边及其执行参数。"""

    action: str  # WALK / JUMP / DROP / DOWN_JUMP / CLIMB / CLIMB_DOWN / ROPE_GRAB / ROPE_CHAIN
    src_plat_id: int | None
    dst_plat_id: int | None
    src_x: float
    src_y: float
    dst_x: float
    dst_y: float
    takeoff_range: tuple[float, float] | None = None
    land_x_range: tuple[float, float] | None = None
    launch_span: float | None = None
    rope_id: int | None = None
    is_static: bool = True
    cost: float = 0.0
    chain: tuple[RopeStage, ...] = ()


@dataclass
class RoutePlan:
    """第 3 层输出：按执行顺序排列的路线。"""

    steps: list[RouteStep] = field(default_factory=list)


@dataclass
class KeyRequest:
    """上层提交给第 6 层的按键请求，ttl 单位为秒。"""

    keys: tuple[str, ...]
    priority: int
    ttl: float


@dataclass(frozen=True)
class UIStateSnapshot:
    """引擎发往 UI 的只读快照，UI 侧不得回写。

    ``detections`` 是第 1 层**原始**检测（未经第 2 层 MOT 与新鲜度门控），
    与 ``WorldState.monsters``（融合后的目标）语义不同，不要混用。
    """

    ts: float
    control_owner: str  # Safety / Event / Combat / Patrol / Override / Emergency
    pressed_keys: tuple[str, ...]
    world: WorldState
    route: RoutePlan | None
    nav_state: str  # IDLE / ALIGN / EXEC / CRESTING / SETTLE / REPLAN
    perf: dict[str, float]  # minimap_ms / yolo_ms / cv_ms / obs_lag
    alerts: tuple[str, ...]
    map_id: int | None
    ready: bool = False  # StateEstimator 是否已同时拿到 X+Y 观测
    measurement_step_px: float | None = None  # 当前生效的量化刻度
    vision: VisionView | None = None
    detections: tuple[dict[str, Any], ...] = ()
    yolo_player: dict[str, Any] | None = None
    cv_player: dict[str, Any] | None = None
    # 预览叠加用：小地图内画布框 + 黄点（源码 preview 画 MINIMAP 框与黄点圈）。
    minimap_view: MinimapView | None = None
    frame_size: tuple[int, int] | None = None  # 采集帧 (width, height)，预览面板换算用
    combat: dict[str, Any] | None = None  # Brain/Combat 运行态：reason / skill / cast_locked / cooldowns
    status_bar: StatusBar | None = None  # 第 1 层血蓝条读数（T5.1）
    override: dict[str, Any] | None = None  # OverrideGuard 接管态：active / lease_ms / commands / rejected
    runtime: dict[str, Any] | None = None  # 运行时诊断：paused / pause_reason / last_error / last_alarm
    shm: dict[str, Any] | None = None  # T7.1 LKVM 共享内存输出状态：enabled / active / name / seq / last_error
