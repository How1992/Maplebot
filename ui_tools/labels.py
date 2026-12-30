"""UI 中文文案映射：内部契约仍用英文枚举，展示层统一翻译。"""

from __future__ import annotations

OWNER_TEXT = {
    "Safety": "安全锁",
    "Event": "地图事件",
    "Guard": "守卫处置",
    "Combat": "打怪",
    "Patrol": "巡逻",
    "Override": "外部接管",
    "Emergency": "急停/暂停",
    "Idle": "空闲",
    "Paused": "暂停",
}

ACTION_TEXT = {
    "WALK": "行走",
    "JUMP": "跳跃",
    "DROP": "下落",
    "DOWN_JUMP": "下跳",
    "CLIMB": "上爬",
    "CLIMB_DOWN": "下爬",
    "ROPE_GRAB": "抓绳",
    "ROPE_CHAIN": "绳链侧跳",
    "TELEPORT": "向上瞬移",
}

SKILL_MODE_TEXT = {
    "single_only": "单体",
    "aoe_only": "仅群攻",
    "coexist": "通用",
}
SKILL_MODE_VALUE = {value: key for key, value in SKILL_MODE_TEXT.items()}

GUARD_STATE_TEXT = {
    "IDLE": "空闲",
    "CONFIRMING": "确认守卫",
    "ENGAGING_KILL": "击杀守卫",
    "EVADING": "规避守卫",
    "ALERT_PAUSED": "守卫停手",
    "CLEARING": "清除确认",
}

GUARD_STRATEGY_TEXT = {
    "kill_priority": "优先击杀",
    "evade": "规避",
    "alert_pause": "停手告警",
}
GUARD_STRATEGY_VALUE = {value: key for key, value in GUARD_STRATEGY_TEXT.items()}

GUARD_TIMEOUT_ACTION_TEXT = {
    "evade": "降级规避",
    "alert_pause": "降级停手",
    "resume_patrol": "恢复巡逻",
}
GUARD_TIMEOUT_ACTION_VALUE = {
    value: key for key, value in GUARD_TIMEOUT_ACTION_TEXT.items()
}

ACTIVE_CLEAR_PHASE_TEXT = {
    "IDLE": "待命",
    "press_attack": "普通攻击",
    "wait_gap_1": "间隔等待",
    "press_inventory_open": "打开背包",
    "wait_gap_2": "间隔等待",
    "press_inventory_close": "关闭背包",
    "CLOSE_INVENTORY": "关闭背包收尾",
    # 旧版全局工作流阶段
    "NAV_TO_TARGET": "导航到目标",
    "OPEN_INVENTORY": "打开背包",
    "SELECT_TAB_ETC": "切换背包页签",
    "DROP_ITEM": "丢弃物品",
    "WAIT_BOX": "等待目标出现",
    "BREAK_BOX": "攻击至目标消失",
    "HANDOVER_KILL": "移交击杀",
    # 7 种 clear_steps 步骤类型
    "move_to": "移动到目标",
    "press_key": "按键",
    "wait_template": "等待模板出现",
    "click_template": "点击模板",
    "drag_item_drop": "拖拽丢弃物品",
    "attack_until_gone": "攻击至消失",
    "wait": "等待",
}

CALIB_PHASE_TEXT = {
    "idle": "空闲",
    "prepare": "准备",
    "walk_baseline": "跑速基线",
    "walk_run": "跑速采样",
    "walk_tail": "跑速收尾",
    "jump_baseline": "跳跃基线",
    "jump_press": "起跳",
    "jump_air": "空中",
    "done": "完成",
    "failed": "失败",
    "cancelled": "已取消",
}

BUFF_PHASE_TEXT = {
    "press": "按键中",
    "cast": "硬直中",
    "idle": "空闲",
}

RESULT_LABELS = {
    "walk_speed": "跑速",
    "obs_lag": "观测延迟",
    "gravity": "重力",
    "jump_vy0": "起跳初速",
    "safe_margin": "安全边距",
    "measurement_step_px": "量化刻度",
}

FACING_TEXT = {"left": "左", "right": "右", "center": "中"}

NAV_STATE_TEXT = {
    "IDLE": "空闲",
    "ALIGN": "对齐",
    "EXEC": "执行",
    "CRESTING": "翻越",
    "SETTLE": "稳定",
    "REPLAN": "重规划",
    "COMBAT": "打怪",
    "BUFF": "补 Buff",
    "KNOCKBACK": "击退恢复",
    "SAFETY": "安全停手",
    "EVENT": "事件停手",
}


def nav_state_label(value: str) -> str:
    return NAV_STATE_TEXT.get(str(value).upper(), str(value))


def facing_label(value: str) -> str:
    return FACING_TEXT.get(str(value), str(value))


def owner_label(value: str) -> str:
    return OWNER_TEXT.get(str(value), str(value))


def action_label(value: str) -> str:
    return ACTION_TEXT.get(str(value), str(value))


def skill_mode_label(value: str) -> str:
    return SKILL_MODE_TEXT.get(str(value), str(value))


def skill_mode_value(value: str) -> str:
    text = str(value).strip()
    return SKILL_MODE_VALUE.get(text, text)


def guard_state_label(value: str) -> str:
    text = str(value or "").strip()
    return GUARD_STATE_TEXT.get(text.upper(), text)


def guard_strategy_label(value: str) -> str:
    text = str(value or "").strip()
    lowered = text.lower()
    return GUARD_STRATEGY_TEXT.get(lowered, text)


def guard_strategy_value(value: str) -> str:
    text = str(value or "").strip()
    lowered = text.lower()
    return GUARD_STRATEGY_VALUE.get(text, lowered)


def guard_timeout_action_label(value: str) -> str:
    text = str(value or "").strip()
    lowered = text.lower()
    return GUARD_TIMEOUT_ACTION_TEXT.get(lowered, text)


def guard_timeout_action_value(value: str) -> str:
    text = str(value or "").strip()
    lowered = text.lower()
    return GUARD_TIMEOUT_ACTION_VALUE.get(text, lowered)


def active_clear_phase_label(value: str) -> str:
    text = str(value or "").strip()
    return ACTIVE_CLEAR_PHASE_TEXT.get(text, ACTIVE_CLEAR_PHASE_TEXT.get(text.lower(), text))


def calib_phase_label(value: str) -> str:
    return CALIB_PHASE_TEXT.get(str(value), str(value))


def buff_phase_label(value: str) -> str:
    return BUFF_PHASE_TEXT.get(str(value), str(value))


# 感知快照超过该秒数没有更新即视为停滞：采集泵退出/截帧卡死时 UI 仍会
# 反复读到同一份旧快照，必须显式告警，避免误判成“连接正常”。
SNAPSHOT_STALE_SEC = 2.0


def snapshot_stale_text(seconds: float) -> str:
    return f"感知快照停滞 {max(0.0, float(seconds)):.1f}s（采集/感知线程可能已停止）"


# ---------------------------------------------------------------------------
# 顶栏「连接」摘要（T7.1）：共享内存出帧 + Override 接管端口
# ---------------------------------------------------------------------------

LINK_LEVEL_OK = "ok"
LINK_LEVEL_WARN = "warn"
LINK_LEVEL_OFF = "off"
LINK_LEVEL_ERROR = "error"


def link_status_parts(
    shm: dict | None, override: dict | None
) -> list[tuple[str, str]]:
    """返回 [(文案, 级别)]；级别由 UI 映射成自己的配色。

    - 共享内存只能确认「本端是否已开始写入」，读取端是否已连接由协议单向性决定，
      无法从写入侧探测，因此文案用「本端就绪」而不是「已连接/出帧中」；
    - 外部接管端口能确认 owner 是否已连接（NDJSON 心跳/租约）。
    """
    parts: list[tuple[str, str]] = []
    shm_info = dict(shm or {})
    if not shm_info:
        parts.append(("共享内存 未启用", LINK_LEVEL_OFF))
    elif not shm_info.get("enabled", True):
        parts.append(("共享内存 已关闭", LINK_LEVEL_OFF))
    elif not shm_info.get("active"):
        parts.append(("共享内存 启动失败", LINK_LEVEL_ERROR))
    elif shm_info.get("last_error"):
        parts.append(("共享内存 本端有错误", LINK_LEVEL_WARN))
    else:
        seq = int(shm_info.get("seq") or 0)
        publishes = int(shm_info.get("publishes") or 0)
        if publishes <= 0 and seq <= 0:
            parts.append(("共享内存 本端就绪（等待首帧）", LINK_LEVEL_WARN))
        else:
            # 共享内存是单向写入协议，无法判断外部软件是否已对接；
            # 这里只表述本端已就绪/写入，不再让用户误以为“出帧中 = 已连接”。
            parts.append((f"共享内存 本端就绪 seq={seq}", LINK_LEVEL_OK))

    override_info = dict(override or {})
    if not override_info:
        parts.append(("外部接管 未启用", LINK_LEVEL_OFF))
    elif not override_info.get("enabled", True):
        parts.append(("外部接管 已关闭", LINK_LEVEL_OFF))
    elif (
        override_info.get("owner_connected")
        or override_info.get("lease_active")
        or override_info.get("active")
    ):
        lease_ms = float(override_info.get("lease_ms") or 0.0)
        suffix = f" 租约{lease_ms / 1000.0:.1f}s" if lease_ms > 0.0 else ""
        parts.append((f"外部接管 已连接{suffix}", LINK_LEVEL_OK))
    elif override_info.get("listening"):
        port = override_info.get("port")
        suffix = f" :{int(port)}" if port else ""
        parts.append((f"外部接管 监听中{suffix}", LINK_LEVEL_WARN))
    else:
        parts.append(("外部接管 监听失败", LINK_LEVEL_ERROR))
    return parts
