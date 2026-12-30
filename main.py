# -*- coding: utf-8 -*-
"""斗财主提示助手 · 主程序。

运行后：
- 后台每 0.6 秒自动识别一次手牌和桌面出牌
- 悬浮窗实时显示：手牌、建议、上家出牌、已出过的牌、外面还剩什么牌
- 快捷键：F8 立即分析 / F9 清空记录 / F10 退出
"""

import json
import os
import threading
import time
from collections import Counter

import tkinter as tk
from tkinter import ttk

import keyboard

from neural import NeuralAdvisor
from cards import parse_combo
from vision import (DEFAULT_CFG, ICON_DIR, RANK_NAMES, RANKS, TABLE_DIR, BOTTOM_DIR, IconStore,
                    TemplateStore, grab_screen, minimize_console, recognize_buttons,
                    recognize_hand, recognize_roles, recognize_table_zoned,
                    recognize_timer, recognize_bottom)

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
TEMPLATE_DIR = os.path.join(HERE, "templates")

FULL_DECK = []
for _r in range(3, 16):
    FULL_DECK += [_r] * 4
FULL_DECK += [16, 17]


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def rank_text(rank):
    return RANK_NAMES.get(rank, "?")


def hand_text(hand):
    return " ".join(rank_text(r) for r in sorted(hand)) if hand else "（未识别到手牌）"


def counter_text(counter):
    parts = []
    for r in sorted(counter, reverse=True):
        n = counter[r]
        parts.append(f"{rank_text(r)}×{n}" if n > 1 else rank_text(r))
    return " ".join(parts) if parts else "无"


class Assistant:
    def __init__(self):
        self.cfg = load_cfg()
        self.store = TemplateStore(TEMPLATE_DIR)
        self.table_store = TemplateStore(TABLE_DIR)
        self.lock = threading.Lock()
        self.hand = []
        self.last_play = None
        self.played = Counter()
        self.prev_hand = None
        self.last_sig = None
        self.auto = True
        self.role = "farmer"          # farmer=农民, landlord=地主
        self.landlord_side = "left"   # 农民时：地主在左边还是右边
        self.last_side = None                         # 当前要压的牌是哪边出的：left=左家(上家) / right=右家(下家)
        self.prev_side = None                         # 上一帧左右两边桌面上的牌
        self.side_cards = {"left": (), "right": ()}   # 已采信的左右两边桌面上的牌
        self.side_seq = {"left": 0, "right": 0}       # 左右两边最近一次出牌的先后序号
        self.seq = 0
        self.screen_w = 2560
        self.icons = IconStore(ICON_DIR)
        self.detected = {"left": None, "right": None, "me": None}
        self.auto_role = True
        self.running = True
        self.result = ("", "", "", "")
        self.side_played = {"left": 0, "right": 0}   # 左右两家各出了几张（用来算对手剩几张）
        self.played_by = {"me": Counter(), "left": Counter(), "right": Counter()}  # 三家各自出过的牌
        self.last_actor = None                       # 最近一次出牌的是谁：me / left / right
        self.buttons = None                          # 下方「不出/提示/出牌」（或叫地主按钮）亮着 → 轮到我操作
        self.timer = None                            # 倒计时圆盘在哪个区：left / center / right
        self.landlord_decided = False                # 本局是否已经有人当了地主（定了就不算叫地主阶段）
        self._eff_role = "farmer"                    # 当前生效的身份（自动识别优先）
        self._bid_cache = None                       # 叫地主建议缓存
        self.action_seq = []                         # 本局出牌动作序列（给神经网络的历史输入）
        self.my_last_move = []                       # 我上一手出的牌
        self.neural = NeuralAdvisor()                # 神经网络出牌建议（numpy 推理）
        self._raw_hand = None                        # 上一帧原始识别到的手牌（连续两帧一致才采信）
        self.bottom_store = TemplateStore(BOTTOM_DIR)  # 底牌（地主牌）模板库
        self.bottom_cards = []                       # 已采信的三张地主底牌（喂给神经网络，不从外面还剩扣）
        self._raw_bottom = None                      # 上一帧原始识别到的底牌（连续两帧一致才采信）
        self.bottom_manual_ranks = None              # 校准窗口里手动指定的底牌点数（优先于自动识别，新一局清除）
        manual = self.cfg.get("bottom_manual_ranks")  # 从 config.json 读（校准窗口「指定底牌」存的）
        if manual and len(manual) == 3 and all(isinstance(v, int) and 3 <= v <= 17 for v in manual):
            self.bottom_manual_ranks = list(manual)

    # ------------------------------------------------------------ 后台识别
    def loop(self):
        while self.running:
            try:
                img = grab_screen()
                hand = [c["rank"] for c in recognize_hand(img, self.cfg, self.store) if c["rank"]]
                tz = recognize_table_zoned(img, self.cfg, self.store, self.table_store)
                table = {side: [(c["x"], c["rank"]) for c in tz[side] if c["rank"]] for side in ("left", "right")}
                self.screen_w = img.shape[1]
                try:
                    self.buttons = recognize_buttons(img, self.cfg)
                    self.timer = recognize_timer(img, self.cfg)
                except Exception:
                    self.buttons = None
                    self.timer = None
                try:
                    self.detected = recognize_roles(img, self.cfg, self.icons)
                except Exception:
                    pass
                self.update_state(hand, table)
                try:
                    bc = [c["rank"] for c in recognize_bottom(img, self.cfg, self.bottom_store)]
                except Exception:
                    bc = []
                self._update_bottom(bc)
                # 手牌、桌面、轮到谁、身份、底牌 有变化时刷新建议（不再每 2 秒强制刷新）
                sig = (tuple(hand), tuple(self.last_play or ()), self.last_side,
                       self.last_actor, self.buttons, self.timer, self.landlord_decided,
                       tuple(self.bottom_cards),
                       self.detected.get("left"), self.detected.get("right"), self.detected.get("me"))
                if sig != self.last_sig:
                    self.last_sig = sig
                    if self.auto:
                        self.compute()
            except Exception:
                pass
            time.sleep(0.3)

    def _accept_play(self, side, cards):
        """记下某一家新出的一手牌（三家各自记账）。"""
        self.side_cards[side] = cards
        self.seq += 1
        self.side_seq[side] = self.seq
        for r, n in Counter(cards).items():
            self.played[r] += n
            self.played_by[side][r] += n
        self.side_played[side] += len(cards)
        self.last_actor = side
        self.action_seq.append(list(cards))
        self.action_seq = self.action_seq[-30:]

    def _update_bottom(self, bc):
        """采信三张地主底牌：定了地主后、连续两帧都认出完整 3 张才采信（防抖）。
        校准窗口里手动指定过底牌（bottom_manual_ranks）时优先用它，不被自动识别覆盖。"""
        with self.lock:
            if self.bottom_manual_ranks:
                if self.landlord_decided:
                    self.bottom_cards = list(self.bottom_manual_ranks)
                return
            raw = list(bc)
            stable = (self._raw_bottom is not None and raw == self._raw_bottom)
            self._raw_bottom = raw
            if (self.landlord_decided and stable and len(raw) == 3
                    and all(r is not None for r in raw)):
                self.bottom_cards = raw

    def _reset_round(self):
        """开新一局：清空所有出牌记录。"""
        self.played = Counter()
        self.played_by = {"me": Counter(), "left": Counter(), "right": Counter()}
        self.side_played = {"left": 0, "right": 0}
        self.side_cards = {"left": (), "right": ()}
        self.side_seq = {"left": 0, "right": 0}
        self.seq = 0
        self.prev_side = None
        self.last_play = None
        self.last_side = None
        self.last_actor = None
        self.landlord_decided = False
        self._bid_cache = None
        self._raw_hand = None
        self.bottom_cards = []
        self._raw_bottom = None
        self.bottom_manual_ranks = None
        self.action_seq = []
        self.my_last_move = []

    def update_state(self, hand, table):
        with self.lock:
            # 手牌要连续两帧一模一样才采信：鼠标挡住一张牌、出牌动画之类只漏一帧的情况，
            # 既不算我出了牌，也不会被误当成新的一局
            stable = (self._raw_hand is not None and list(hand) == self._raw_hand)
            self._raw_hand = list(hand)
            if self.prev_hand is None or stable:
                if self.prev_hand is not None:
                    # 新的一局：手牌重新变成 17 张左右，而且和上一帧的手牌几乎完全不一样
                    if len(hand) >= 15:
                        common = sum((Counter(self.prev_hand) & Counter(hand)).values())
                        if common < 0.5 * max(1, len(self.prev_hand)) or len(hand) - len(self.prev_hand) >= 5:
                            self._reset_round()
                    # 我出的牌 = 手牌减少的部分
                    if len(hand) < len(self.prev_hand):
                        diff = Counter(self.prev_hand) - Counter(hand)
                        for r, n in diff.items():
                            self.played[r] += n
                            self.played_by["me"][r] += n
                        self.last_actor = "me"
                        played_cards = list(diff.elements())
                        self.my_last_move = played_cards
                        self.action_seq.append(played_cards)
                        self.action_seq = self.action_seq[-30:]
                self.prev_hand = list(hand)
                self.hand = list(hand)

            # 桌面出牌：三分屏已经按区域分好了（左家区 / 右家区各自识别），直接按区域记账
            if isinstance(table, dict):
                raw = {"left": tuple(sorted(r for _, r in table.get("left", []))),
                       "right": tuple(sorted(r for _, r in table.get("right", [])))}
            else:
                mid = self.screen_w / 2.0
                groups = []
                for x, r in sorted(table):
                    if groups and x - groups[-1][-1][0] <= 80:
                        groups[-1].append((x, r))
                    else:
                        groups.append([(x, r)])
                tmp = {"left": [], "right": []}
                for g in groups:
                    side = "left" if g[0][0] < mid else "right"
                    tmp[side].extend(r for _, r in g)
                raw = {"left": tuple(sorted(tmp["left"])), "right": tuple(sorted(tmp["right"]))}

            if self.prev_side is None:
                # 第一帧：桌面上的牌直接采信（先右后左，同一帧两家都变了算左家最后出）
                for side in ("right", "left"):
                    if raw[side] and parse_combo(raw[side]):
                        self._accept_play(side, raw[side])
            else:
                # 新出现的牌要连续两帧都一样才采信（防止识别抖动）
                for side in ("right", "left"):
                    if raw[side] != self.prev_side[side]:
                        continue
                    if raw[side] == self.side_cards[side]:
                        continue
                    if not raw[side]:
                        if self.side_cards[side]:
                            self.action_seq.append([])   # 之前有牌现在没了 = 过牌
                            self.action_seq = self.action_seq[-30:]
                        self.side_cards[side] = ()       # 这家的牌被清掉（没要 / 新的一轮）
                    elif parse_combo(raw[side]):
                        self._accept_play(side, raw[side])
            self.prev_side = raw

            # 当前要压的牌：两家都有牌时，谁最后出的算谁
            lc, rc = self.side_cards["left"], self.side_cards["right"]
            if not lc and not rc:
                self.last_play = None
                self.last_side = None
            elif lc and not rc:
                self.last_play = list(lc)
                self.last_side = "left"
            elif rc and not lc:
                self.last_play = list(rc)
                self.last_side = "right"
            else:
                side = "left" if self.side_seq["left"] >= self.side_seq["right"] else "right"
                self.last_play = list(self.side_cards[side])
                self.last_side = side

    # ------------------------------------------------------------ 建议
    def compute(self):
        with self.lock:
            hand = list(self.hand)
            last = list(self.last_play) if self.last_play else None
            played = Counter(self.played)
            last_side = self.last_side
            detected = dict(self.detected)
            last_actor = self.last_actor
            buttons = self.buttons
            timer = self.timer
            played_by = {k: Counter(v) for k, v in self.played_by.items()}
            side_played = dict(self.side_played)
            bottom_cards = list(self.bottom_cards)
        if not hand:
            self.result = ("", "没识别到手牌", "", "", "", "", "", "")
            return

        # 身份：全自动识别（还没出现身份图标时按 农民 / 地主在左 兜底）
        role = "landlord" if detected.get("me") == "landlord" else "farmer"
        landlord_side = "left"
        if detected.get("me") == "farmer":
            if detected.get("left") == "landlord":
                landlord_side = "left"
            elif detected.get("right") == "landlord":
                landlord_side = "right"
        if role == "landlord":
            landlord_side = None      # 我是地主时不需要管地主在哪边
        self._eff_role = role
        # 只要已经看到地主图标（不管是我还是左右两家），或者桌上已经有人出牌 / 我拿了底牌，就说明叫地主结束了
        if (any(detected.get(k) == "landlord" for k in ("me", "left", "right"))
                or played or len(hand) > 17):
            self.landlord_decided = True
        # 下方按钮亮着：还没定地主 → 在叫地主；已经定了地主 → 轮到我出牌
        bidding_phase = bool(buttons) and not self.landlord_decided
        my_turn = bool(buttons) and not bidding_phase
        if not my_turn and not bidding_phase and timer == "center":
            my_turn = True        # 按钮没探到但中间倒计时圆盘亮着，也是轮到我

        remaining = Counter(FULL_DECK)
        for r, n in Counter(hand).items():
            remaining[r] -= n
        for r, n in played.items():
            remaining[r] -= n
        remaining = Counter({r: n for r, n in remaining.items() if n > 0})

        # 叫地主阶段：不给叫不叫建议，由玩家自行决定
        if bidding_phase:
            bid_advice = "（叫地主阶段）"
            bombs = [r for r, n in remaining.items() if n >= 4]
            bomb_text = "、".join(rank_text(r) for r in bombs) if bombs else "无"
            self.result = (
                hand_text(hand),
                "轮到你叫地主",
                bid_advice,
                "（叫地主阶段）",
                f"我(剩{len(hand)}张)：无 ｜ 左家：无 ｜ 右家：无",
                dict(remaining),
                bomb_text,
                "（未亮）",
            )
            return

        # 现在轮到谁出牌：按钮亮着=轮到我；否则按出牌顺序 我→右家→左家→我 推
        turn = "me"
        if not my_turn:
            if timer in ("left", "right"):
                turn = timer              # 倒计时圆盘在哪一区就是谁在想
            elif last_actor == "me":
                turn = "right"
            elif last_actor == "right":
                turn = "left"
            elif last_actor == "left":
                turn = "me"
            else:
                # 还没人出牌（新的一局）：地主先出
                turn = "me" if role == "landlord" else landlord_side
        if not self.landlord_decided and turn != "me":
            turn_text = {"left": "轮到左家（上家）叫地主",
                         "right": "轮到右家（下家）叫地主"}.get(turn, "等待中")
        else:
            turn_text = {"me": "轮到你出牌", "left": "轮到左家（上家）出牌",
                         "right": "轮到右家（下家）出牌"}[turn]

        # 判断当前要压的牌是谁出的（农民不压队友）
        partner_played = False
        who = "对手"
        side_name = ""
        if last and last_side:
            side_name = "左家" if last_side == "left" else "右家"
            if role == "farmer":
                partner_played = (last_side != landlord_side)
                who = "队友" if partner_played else "地主"
            else:
                who = "农民"

        # 左右两家还剩几张（地主 20 张起手，农民 17 张；还没定地主时先按 17 算）
        base_left = base_right = 17
        if role == "farmer" and self.landlord_decided:
            if landlord_side == "left":
                base_left = 20
            else:
                base_right = 20
        with self.lock:
            counts = {"left": max(0, base_left - self.side_played["left"]),
                      "right": max(0, base_right - self.side_played["right"])}
        side_of_last = last_side if last else None

        # 神经网络出牌建议（模型没导出时给提示）
        if not self.neural.available:
            advice = "神经网络模型未就绪（先训练并导出 ai_train/model）"
            move, note = None, ""
        else:
            try:
                played_by_seat = {
                    0: list(played_by["me"].elements()),
                    1: list(played_by["right"].elements()),
                    2: list(played_by["left"].elements()),
                }
                counts_seat = {0: len(hand), 1: counts["right"], 2: counts["left"]}
                with self.lock:
                    last_move_dict = {0: list(self.my_last_move),
                                      1: list(self.side_cards["right"]),
                                      2: list(self.side_cards["left"])}
                    action_seq = list(self.action_seq)
                bomb_num = sum(1 for r in range(3, 16) if played.get(r, 0) >= 4) + \
                    (1 if played.get(16, 0) and played.get(17, 0) else 0)
                chosen, note = self.neural.suggest(
                    hand, last or [], played_by_seat, counts_seat, last_move_dict,
                    action_seq, bomb_num, role, landlord_side, bottom_cards=self.bottom_cards)
                move = parse_combo(chosen) if chosen else None
            except Exception as e:
                move, note = None, f"神经网络出错：{type(e).__name__}"
            if move is None:
                advice = "建议：过牌"
            else:
                advice = f"建议：{move.text()}"
            if note:
                advice += f"（{note}）"
        if move is None:
            advice = "建议：过牌"
        else:
            advice = f"建议：{move.text()}"
        if note:
            advice += f"（{note}）"
        if turn != "me":
            advice = "（还没轮到你）" + advice

        if last:
            last_text = f"{who}出的牌（{side_name}）：{hand_text(last)}"
        elif bidding_phase or (not self.landlord_decided and turn != "me"):
            last_text = "（还没人出牌）"
        else:
            last_text = "（你先出）"

        # 三家各自出过的牌 + 各自还剩几张
        me_n = len(hand)
        left_n = max(0, base_left - side_played["left"])
        right_n = max(0, base_right - side_played["right"])
        by_player_text = (
            f"我(剩{me_n}张)：{counter_text(played_by['me'])} ｜ "
            f"左家(剩{left_n}张)：{counter_text(played_by['left'])} ｜ "
            f"右家(剩{right_n}张)：{counter_text(played_by['right'])}")

        remaining = Counter(FULL_DECK)
        for r, n in Counter(hand).items():
            remaining[r] -= n
        for r, n in played.items():
            remaining[r] -= n
        remaining = Counter({r: n for r, n in remaining.items() if n > 0})

        bombs = [r for r, n in remaining.items() if n >= 4]
        bomb_text = "、".join(rank_text(r) for r in bombs) if bombs else "无"

        if len(bottom_cards) == 3 and all(r is not None for r in bottom_cards):
            bottom_text = " ".join(rank_text(r) for r in bottom_cards)
        elif not self.landlord_decided:
            bottom_text = "（未亮）"
        else:
            bottom_text = "（识别中…）"

        self.result = (
            hand_text(hand),
            turn_text,
            advice,
            last_text,
            by_player_text,
            dict(remaining),
            bomb_text,
            bottom_text,
        )

    def reset(self):
        with self.lock:
            self._reset_round()
        self.compute()

    def open_bottom_edit(self, root):
        """悬浮窗上手动改底牌：自动识别认错/认不出时，当场把三张底牌改对。

        保存后立即生效并按新底牌重新分析；开新一局会自动清除，回到自动识别。"""
        with self.lock:
            current = list(self.bottom_manual_ranks) if self.bottom_manual_ranks \
                else [r if isinstance(r, int) else None for r in self.bottom_cards]
        names = [RANK_NAMES[r] for r in RANKS]
        label2rank = {RANK_NAMES[r]: r for r in RANKS}
        win = tk.Toplevel(root)
        win.title("手动修改底牌")
        win.attributes("-topmost", True)
        win.configure(bg="#111111")
        ttk.Label(win, text="自动识别认错或认不出时，直接选对三张底牌（? = 不确定）:",
                  padding=(10, 8)).pack(anchor="w")
        row = ttk.Frame(win)
        row.pack(padx=10, pady=4)
        vars = []
        for k in range(3):
            ttk.Label(row, text=f"第{k + 1}张", width=5).pack(side="left")
            v = tk.StringVar(value=RANK_NAMES.get(current[k], "?") if current and current[k] else "?")
            vars.append(v)
            ttk.Combobox(row, textvariable=v, values=["?"] + names, width=5,
                         state="readonly").pack(side="left", padx=(2, 10))

        def save():
            from tkinter import messagebox
            ranks = []
            for v in vars:
                if v.get() == "?":
                    ranks.append(None)
                else:
                    ranks.append(label2rank[v.get()])
            if 0 < ranks.count(None) < 3:
                messagebox.showwarning("没选完", "三张底牌都要选；想改回自动识别就把三张都选 ?")
                return
            with self.lock:
                self.bottom_manual_ranks = None if ranks.count(None) == 3 else list(ranks)
                self._raw_bottom = None
                if ranks.count(None) == 0:
                    self.bottom_cards = list(ranks)
            self.compute()
            win.destroy()

        bf = ttk.Frame(win)
        bf.pack(pady=8)
        ttk.Button(bf, text="保存并生效", command=save).pack(side="left", padx=6)
        ttk.Button(bf, text="取消", command=win.destroy).pack(side="left", padx=6)

    def toggle_auto(self):
        self.auto = not self.auto
        self.auto_btn.configure(text="自动分析：开" if self.auto else "自动分析：关")
        if self.auto:
            self.compute()

    # ------------------------------------------------------------ 悬浮窗
    def _exclude_from_capture(self, root):
        """把悬浮窗从屏幕截图里排除掉（Win10 2004+ 支持），这样它置顶显示也不会挡住被监测的牌。"""
        try:
            import ctypes
            root.update_idletasks()
            root.update()
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            hwnd = root.winfo_id()
            parent = ctypes.windll.user32.GetParent(hwnd)
            for h in (parent, hwnd):
                if h and ctypes.windll.user32.SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE):
                    return True
        except Exception:
            pass
        return False

    def run_ui(self):
        root = tk.Tk()
        root.title("斗财主助手")
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.9)
        root.geometry("620x490+660+30")
        root.configure(bg="#111111")
        if not self._exclude_from_capture(root):
            print("提示：当前系统不支持把悬浮窗从截屏里排除，窗口请拖到不挡手牌/出牌区的位置")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        self.labels = {}
        rows = [
            ("hand", "手牌"),
            ("turn", "现在轮到"),
            ("last", "别人出的牌"),
            ("by_player", "各家出牌"),
            ("bottom", "地主底牌"),
            ("remain", "外面还剩"),
            ("bombs", "外面可能有炸弹"),
            ("advice", "建议"),
        ]
        for i, (key, title) in enumerate(rows):
            is_adv = (key == "advice")
            ttk.Label(root, text=title, background="#ffffff" if is_adv else "#111111",
                      foreground="#0a47c2" if is_adv else "#9ad0ff",
                      font=("Microsoft YaHei UI", 13 if is_adv else 11, "bold")).grid(
                row=i, column=0, sticky="nw", padx=10, pady=(8 if i else 12, 2))
            if key == "remain":
                # 外面还剩用两行表格：上行牌面、下行数量（网格对齐，见 _render_counter_table）
                self.remain_frame = tk.Frame(root, bg="#111111")
                self.remain_frame.grid(row=i, column=1, sticky="nw", padx=6, pady=(8 if i else 12, 2))
                continue
            var = tk.StringVar(value="—")
            lbl = ttk.Label(root, textvariable=var, background="#ffffff" if is_adv else "#111111",
                            foreground="#0a47c2" if is_adv else "#ffffff",
                            font=("Microsoft YaHei UI", 18 if is_adv else 12, "bold" if is_adv else "normal"),
                            wraplength=470, justify="left")
            lbl.grid(row=i, column=1, sticky="nw", padx=6, pady=(8 if i else 12, 2))
            self.labels[key] = var
            if key == "bottom":
                # 底牌行旁放一个「改」按钮：识别错了当场手动改三张底牌
                ttk.Button(root, text="改", width=3,
                           command=lambda: self.open_bottom_edit(root)).grid(
                    row=i, column=2, sticky="nw", padx=(0, 8), pady=(10 if i else 14, 2))

        # 身份/地主位置只在内部判断（compute 里），不再显示
        btns = ttk.Frame(root)
        btns.grid(row=len(rows), column=0, columnspan=2, sticky="w", padx=10, pady=10)
        self.auto_btn = ttk.Button(btns, text="自动分析：开", width=12,
                                   command=self.toggle_auto)
        self.auto_btn.pack(side="left", padx=4)
        ttk.Button(btns, text="立即分析(F8)", command=self.compute).pack(side="left", padx=4)
        ttk.Button(btns, text="清空记录(F9)", command=self.reset).pack(side="left", padx=4)
        ttk.Button(btns, text="退出(F10)", command=self.quit).pack(side="left", padx=4)

        keyboard.add_hotkey("f8", lambda: self.compute())
        keyboard.add_hotkey("f9", lambda: self.reset())
        keyboard.add_hotkey("f10", lambda: self.quit())

        threading.Thread(target=self.loop, daemon=True).start()
        self.compute()

        def refresh():
            vals = self.result
            keys = ["hand", "turn", "advice", "last", "by_player", "remain", "bombs", "bottom"]
            for k, v in zip(keys, vals):
                if k == "remain":
                    self._render_counter_table(v if isinstance(v, dict) else {})
                elif v:
                    self.labels[k].set(v)
            root.after(300, refresh)

        root.after(300, refresh)
        root.mainloop()

    def _render_counter_table(self, counter):
        """外面还剩两行表格：上行牌面（从大到小），下行数量。内容不变时不重建。"""
        sig = tuple(sorted(counter.items()))
        if sig == getattr(self, "_remain_sig", None):
            return
        self._remain_sig = sig
        for w in self.remain_frame.winfo_children():
            w.destroy()
        if not counter:
            ttk.Label(self.remain_frame, text="无", background="#111111",
                      foreground="#ffffff", font=("Microsoft YaHei UI", 12)).grid(
                row=0, column=0, sticky="w")
            return
        for j, r in enumerate(sorted(counter, reverse=True)):
            ttk.Label(self.remain_frame, text=rank_text(r), background="#111111",
                      foreground="#ffffff", font=("Microsoft YaHei UI", 12, "bold")).grid(
                row=0, column=j, padx=5, sticky="n")
            ttk.Label(self.remain_frame, text=str(counter[r]), background="#111111",
                      foreground="#ffd479", font=("Microsoft YaHei UI", 12)).grid(
                row=1, column=j, padx=5, sticky="n")

    def quit(self):
        self.running = False
        try:
            import tkinter
            for w in tkinter._default_root.winfo_children() if tkinter._default_root else []:
                w.destroy()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    minimize_console()
    Assistant().run_ui()
