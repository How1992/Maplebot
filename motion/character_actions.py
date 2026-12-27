"""第 5 层动作原语：只把「想按哪些键」翻译成 ``KeyRequest``。

铁律（《开发任务蓝图》T3.4 / 三-1）：
- 本模块**不持有** ``InputService``，也不 import ``input.*``；它只生成带 ``NAV`` 优先级的
  ``KeyRequest``，由 ``Navigator`` 提交给第 6 层 ``CommandArbiter``。
- 无时间、无 IO、无截图：``ttl`` 只是随请求带上的有效期，什么时候发包由仲裁器决定。
- 键名与第 6 层完全一致：``left / right / up / down / alt(跳)``。

``KeyRequest.keys`` 语义是「期望按住的完整集合」，所以每个原语都返回**完整集合**，
不是增量——仲裁器与 InputService 都按集合差量同步。
"""

from __future__ import annotations

import json

from pathlib import Path

from contracts import NAV, KeyRequest

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"

# 键名（与 input/transport_hid.py 的 _HID_KEYS 一致）。
KEY_LEFT = "left"
KEY_RIGHT = "right"
KEY_UP = "up"
KEY_DOWN = "down"
KEY_JUMP = "alt"

_REQUIRED_KEYS = ("key_ttl_sec",)


def load_action_params(path: Path | str | None = None) -> dict:
    """从 ``physics_profile.json`` 的 ``navigator`` 段读取动作层需要的参数。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("navigator")
    if not isinstance(section, dict):
        raise ValueError("physics_profile 缺少 navigator 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"navigator 缺少字段: {missing}")
    return dict(section)


class CharacterActions:
    """把「方向 / 跳 / 爬」翻成 ``KeyRequest``；不做任何时序判断。"""

    def __init__(
        self,
        ttl: float | None = None,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        valid_keys: frozenset[str] | None = None,
    ) -> None:
        if ttl is None:
            source = params if params is not None else load_action_params(profile_path)
            ttl = float(source["key_ttl_sec"])
        self._ttl = float(ttl)
        # 可选键位白名单（由组合根注入 input.keymap.CANONICAL_KEYS，避免 motion 依赖 input 层）。
        self._valid_keys = frozenset(valid_keys) if valid_keys is not None else None

    @property
    def ttl(self) -> float:
        return self._ttl

    # ---- 原语 -----------------------------------------------------------

    def release(self) -> KeyRequest:
        """全松（仍走 NAV 优先级，不是急停）。"""
        return KeyRequest(keys=(), priority=NAV, ttl=self._ttl)

    def walk(self, direction: int) -> KeyRequest:
        """按住方向键；``direction`` 取 +1 右 / -1 左 / 0 松。"""
        if direction > 0:
            return KeyRequest(keys=(KEY_RIGHT,), priority=NAV, ttl=self._ttl)
        if direction < 0:
            return KeyRequest(keys=(KEY_LEFT,), priority=NAV, ttl=self._ttl)
        return self.release()

    def walk_and_jump(self, direction: int) -> KeyRequest:
        """方向键与跳同时按住：惯性边靠它吃满助跑速度。"""
        keys: tuple[str, ...] = (KEY_JUMP,)
        if direction > 0:
            keys = (KEY_RIGHT, KEY_JUMP)
        elif direction < 0:
            keys = (KEY_LEFT, KEY_JUMP)
        return KeyRequest(keys=keys, priority=NAV, ttl=self._ttl)

    def jump(self, direction: int = 0) -> KeyRequest:
        """原地跳（方向可选，同样用于脱困反拉跳）。"""
        keys: tuple[str, ...] = (KEY_JUMP,)
        if direction > 0:
            keys = (KEY_RIGHT, KEY_JUMP)
        elif direction < 0:
            keys = (KEY_LEFT, KEY_JUMP)
        return KeyRequest(keys=keys, priority=NAV, ttl=self._ttl)

    def climb(self, up: bool) -> KeyRequest:
        """贴绳/爬梯：只按上或下，不带方向键。"""
        return KeyRequest(keys=(KEY_UP if up else KEY_DOWN,), priority=NAV, ttl=self._ttl)

    def down(self) -> KeyRequest:
        """只按住下：``↓ + 跳`` 下跳必须先单独按 ↓ 再叠跳。"""
        return KeyRequest(keys=(KEY_DOWN,), priority=NAV, ttl=self._ttl)

    def down_jump(self) -> KeyRequest:
        """下跳：↓ 与跳同时按住（调用方保证 ↓ 已提前按住 ``down_hold_sec``）。"""
        return KeyRequest(keys=(KEY_DOWN, KEY_JUMP), priority=NAV, ttl=self._ttl)

    def grab(self, direction: int = 0) -> KeyRequest:
        """空中扫抓：按上；``direction`` 非 0 时同时按住方向继续靠近绳轴。"""
        keys: tuple[str, ...] = (KEY_UP,)
        if direction > 0:
            keys = (KEY_RIGHT, KEY_UP)
        elif direction < 0:
            keys = (KEY_LEFT, KEY_UP)
        return KeyRequest(keys=keys, priority=NAV, ttl=self._ttl)

    def jump_and_grab(self, direction: int = 0) -> KeyRequest:
        """起跳抓绳：跳 + 上同时按住；跨缺口抓绳时同时按住方向。"""
        keys: tuple[str, ...] = (KEY_JUMP, KEY_UP)
        if direction > 0:
            keys = (KEY_RIGHT, KEY_JUMP, KEY_UP)
        elif direction < 0:
            keys = (KEY_LEFT, KEY_JUMP, KEY_UP)
        return KeyRequest(keys=keys, priority=NAV, ttl=self._ttl)

    def jump_and_climb(self) -> KeyRequest:
        """原地跳抓（绳轴在平台正上方时用）：跳 + 上，绝不带方向键。

        闭环实测：带方向键起跳会在空中横移 40~60px 直接越过绳轴，
        在有限的可抓高度带（~0.25s）内错过绳子；原地垂直跳 + 上则 100% 命中。
        """
        return KeyRequest(keys=(KEY_JUMP, KEY_UP), priority=NAV, ttl=self._ttl)

    def climb_jump(self, direction: int) -> KeyRequest:
        """卡绳脱困：跳 + 方向（跳发射后必须进 STUCK_JUMP_WAIT 保护窗）。"""
        return self.jump(direction)

    def direction_only(self, direction: int = 0, vertical: int = 0) -> KeyRequest:
        """只按住方向键（不含瞬移键）：瞬移方向前置/向上后置时序使用。"""
        keys: list[str] = []
        if direction > 0:
            keys.append(KEY_RIGHT)
        elif direction < 0:
            keys.append(KEY_LEFT)
        if vertical < 0:
            keys.append(KEY_UP)
        elif vertical > 0:
            keys.append(KEY_DOWN)
        return KeyRequest(keys=tuple(keys), priority=NAV, ttl=self._ttl)

    def teleport(self, key: str, direction: int = 0, vertical: int = 0) -> KeyRequest:
        """瞬移：方向键 + 瞬移键的完整键集合（``priority=NAV``）。

        - 水平：``direction=+1/-1`` 对应 right/left；
        - 垂直：``vertical=-1/+1`` 对应 up/down（优先校验 ``key`` 合法）。
        """
        name = str(key or "").strip().lower()
        if not name:
            raise ValueError("瞬移键不能为空")
        if self._valid_keys is not None and name not in self._valid_keys:
            raise ValueError(f"未知瞬移键位: {name}")
        keys: list[str] = []
        if direction > 0:
            keys.append(KEY_RIGHT)
        elif direction < 0:
            keys.append(KEY_LEFT)
        if vertical < 0:
            keys.append(KEY_UP)
        elif vertical > 0:
            keys.append(KEY_DOWN)
        if name not in keys:
            keys.append(name)
        return KeyRequest(keys=tuple(keys), priority=NAV, ttl=self._ttl)
