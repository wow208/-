# -*- coding: utf-8 -*-
"""校准与模板标注工具。

用法：
    python calibrate.py                 # 打开后手动载入截图
    python calibrate.py 某截图.png       # 直接载入

步骤：
1. 载入一张游戏截图（最好手里牌比较多、轮到你出牌）
2. 点「框选手牌区」，在图上拖一个框，框住底部那排手牌（框得高一点低一点都行）
3. 点「识别手牌」，右侧会出现每张牌的小图（点数在上、花色在下）
4. 给每张牌选对点数，点「保存模板」
   - 同一种点数只要标一张就行，花色不同不影响识别
   - 已经自动认对的不用管，只标显示成“?”的牌
5. 点「框选出牌区」，拖框框住桌面中间左右两家出牌的位置，再点「保存配置」
6. 点「识别桌面」，右侧会出现桌面白底牌的小图，同样给“?”的牌选点数、
   再点「保存模板」（手牌模板和桌面牌模板是分开存的）
"""

import json
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from vision import (DEFAULT_CFG, RANKS, RANK_NAMES, IconStore, TemplateStore,
                    card_positions, crop_corner, detect_edges, grab_screen,
                    load_image, table_corners, to_gray, manual_corner, recognize_zone,
                    BOTTOM_DIR)

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
TEMPLATE_DIR = os.path.join(HERE, "templates")
TABLE_TEMPLATE_DIR = os.path.join(HERE, "templates_table")
ICON_DIR = os.path.join(HERE, "templates_icons")

THUMB_W, THUMB_H = 56, 122      # 标注列表里的缩略图尺寸（能同时看清点数和花色）

LABELS = ["?"] + [RANK_NAMES[r] for r in RANKS]
LABEL2RANK = {RANK_NAMES[r]: r for r in RANKS}


class App:
    def __init__(self, root):
        self.root = root
        root.title("斗财主助手 · 校准与标注")
        self.cfg = dict(DEFAULT_CFG)
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, encoding="utf-8") as f:
                    self.cfg.update(json.load(f))
            except Exception:
                pass
        self.store = TemplateStore(TEMPLATE_DIR)
        self.table_store = TemplateStore(TABLE_TEMPLATE_DIR)
        self.bottom_store = TemplateStore(BOTTOM_DIR)
        self.icons = IconStore(ICON_DIR)
        self.img = None
        self.photo = None
        self.scale = 1.0
        self.mode = None
        self.drag_start = None
        self.rect_item = None
        self.hand_rect = None
        self.table_rect = None
        self.bottom_rect = None
        self.cards = []
        self.thumbs = []
        self.rows = []
        self._build_ui()
        if len(sys.argv) > 1:
            self.load_file(sys.argv[1])

    # ------------------------------------------------------------ 界面
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        for text, cmd in [
            ("载入截图", self.load_file),
            ("截取屏幕", self.capture),
            ("框选手牌区", lambda: self.set_mode("hand")),
            ("框选出牌区", lambda: self.set_mode("table")),
            ("框选底牌区", lambda: self.set_mode("bottom")),
            ("识别手牌", self.detect_hand),
            ("识别桌面", self.detect_table),
            ("识别左家出牌", lambda: self.detect_play("left")),
            ("识别右家出牌", lambda: self.detect_play("right")),
            ("识别底牌", self.detect_bottom),
            ("保存模板", self.save_templates),
            ("保存配置", self.save_config),
        ]:
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=3)

        top2 = ttk.Frame(self.root, padding=(6, 0))
        top2.pack(fill="x")
        ttk.Label(top2, text="身份图标（框一次即可）：", padding=(0, 2)).pack(side="left")
        for text, mode in [
            ("左家图标", "icon_left"),
            ("右家图标", "icon_right"),
            ("我的图标", "icon_me"),
        ]:
            ttk.Button(top2, text=text, command=lambda m=mode: self.set_mode(m)).pack(
                side="left", padx=3)
        ttk.Label(top2, text="  手动牌格：", padding=(0, 2)).pack(side="left")
        ttk.Button(top2, text="左家牌格", command=lambda: self.open_play_grid("left")).pack(
            side="left", padx=3)
        ttk.Button(top2, text="右家牌格", command=lambda: self.open_play_grid("right")).pack(
            side="left", padx=3)
        ttk.Button(top2, text="底牌牌格", command=self.open_bottom_grid).pack(
            side="left", padx=3)
        ttk.Button(top2, text="指定底牌", command=self.open_bottom_manual).pack(
            side="left", padx=3)

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(body, width=1280, height=720, bg="#1e1e1e",
                                highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        panel = ttk.Frame(body, width=320)
        panel.pack(side="right", fill="y")
        ttk.Label(panel, text="给每张牌选点数（花色不同不用重复标），然后点“保存模板”",
                  padding=4).pack(anchor="w")
        self.list_canvas = tk.Canvas(panel, width=300, highlightthickness=0)
        self.list_canvas.pack(side="left", fill="both", expand=True)
        bar = ttk.Scrollbar(panel, orient="vertical", command=self.list_canvas.yview)
        bar.pack(side="right", fill="y")
        self.list_canvas.configure(yscrollcommand=bar.set)
        self.list_frame = ttk.Frame(self.list_canvas)
        self.list_frame.bind(
            "<Configure>",
            lambda e: self.list_canvas.configure(scrollregion=self.list_canvas.bbox("all")),
        )
        self.list_canvas.create_window((0, 0), window=self.list_frame, anchor="nw")

        self.status = ttk.Label(self.root, text="先载入一张游戏截图", anchor="w", padding=4)
        self.status.pack(fill="x")

    def say(self, text):
        self.status.configure(text=text)
        self.root.update_idletasks()

    # ------------------------------------------------------------ 载图
    def load_file(self, path=None):
        if not path:
            path = filedialog.askopenfilename(
                title="选择游戏截图",
                filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")],
            )
        if not path:
            return
        try:
            self.set_image(load_image(path))
            self.say(f"已载入：{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("出错", f"图片读取失败：{e}")

    def capture(self):
        self.set_image(grab_screen())
        self.say("已截取当前屏幕")

    def set_image(self, img):
        self.img = img
        h, w = img.shape[:2]
        self.scale = min(1280 / w, 720 / h)
        im = Image.fromarray(img).resize((int(w * self.scale), int(h * self.scale)),
                                         Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.hand_rect = None
        self.table_rect = None
        self.bottom_rect = None
        self.draw_regions()

    def to_img(self, x, y):
        return int(x / self.scale), int(y / self.scale)

    # ------------------------------------------------------------ 框选
    def set_mode(self, mode):
        if self.img is None:
            self.say("请先载入截图")
            return
        self.mode = mode
        names = {
            "hand": "底部那排手牌",
            "table": "桌面中间的出牌区域",
            "bottom": "顶部那三张地主底牌（尽量贴紧三张牌的整体外框）",
            "icon_left": "左家名字左边的身份图标",
            "icon_right": "右家名字左边的身份图标",
            "icon_me": "你自己名字左边的身份图标",
        }
        self.say("请在图上拖动鼠标，框住" + names.get(mode, "目标区域"))

    def on_press(self, e):
        if self.mode is None or self.img is None:
            return
        self.drag_start = (e.x, e.y)
        if self.rect_item:
            self.canvas.delete(self.rect_item)
        color = "#4da3ff" if self.mode == "hand" else "#38d67a"
        self.rect_item = self.canvas.create_rectangle(
            e.x, e.y, e.x, e.y, outline=color, width=2)

    def on_drag(self, e):
        if self.drag_start and self.rect_item:
            self.canvas.coords(self.rect_item, *self.drag_start, e.x, e.y)

    def on_release(self, e):
        if not self.drag_start:
            return
        x0, y0 = self.to_img(*self.drag_start)
        x1, y1 = self.to_img(e.x, e.y)
        self.drag_start = None
        if self.rect_item:
            self.canvas.delete(self.rect_item)
            self.rect_item = None
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        min_w = 25 if (self.mode or "").startswith("icon_") else 50
        if (x1 - x0) < min_w or (y1 - y0) < 25:
            self.say("框太小了，请重新框选")
            return
        if self.mode == "hand":
            self.cfg["hand_x0"], self.cfg["hand_x1"] = x0, x1
            self.cfg["hand_y0"], self.cfg["hand_y1"] = y0, y1
            self.hand_rect = (x0, y0, x1, y1)
            self.mode = None
            self.draw_regions()
            self.detect_hand()
        elif self.mode == "table":
            self.cfg["table_x0"], self.cfg["table_x1"] = x0, x1
            self.cfg["table_y0"], self.cfg["table_y1"] = y0, y1
            self.table_rect = (x0, y0, x1, y1)
            self.mode = None
            self.draw_regions()
            self.detect_table()
        elif self.mode == "bottom":
            self.cfg["bottom_x0"], self.cfg["bottom_x1"] = x0, x1
            self.cfg["bottom_y0"], self.cfg["bottom_y1"] = y0, y1
            xs, top = self._locate_bottom(x0, x1, y0, y1)
            self.cfg["bottom_xs"] = xs
            self.cfg["bottom_top"] = top
            self.bottom_rect = (x0, y0, x1, y1)
            self.mode = None
            self.draw_regions()
            self.detect_bottom()
        elif self.mode and self.mode.startswith("icon_"):
            which = self.mode[5:]
            self.cfg[f"icon_{which}"] = [x0, y0, x1, y1]
            patch = self.img[y0:y1, x0:x1]
            self.mode = None
            self.draw_regions()
            self._ask_icon_role(patch)

    def _ask_icon_role(self, patch):
        win = tk.Toplevel(self.root)
        win.title("这个图标是什么身份？")
        win.attributes("-topmost", True)
        ttk.Label(win, text="刚框选的图标是：", padding=10).pack()
        row = ttk.Frame(win)
        row.pack(pady=6)

        def choose(cls):
            ok = self.icons.add(cls, patch)
            win.destroy()
            if ok:
                self.say("已保存身份图标模板：" + ("地主" if cls == "landlord" else "农民"))
            else:
                self.say("这块区域里没找到亮色图标，请框到名字左边那个小图标上再试")

        ttk.Button(row, text="地主", width=8,
                   command=lambda: choose("landlord")).pack(side="left", padx=10)
        ttk.Button(row, text="农民", width=8,
                   command=lambda: choose("farmer")).pack(side="left", padx=10)

    def draw_regions(self):
        self.canvas.delete("region")
        for rect, color in ((self.hand_rect, "#4da3ff"), (self.table_rect, "#38d67a"),
                            (self.bottom_rect, "#ff8a3d")):
            if not rect:
                continue
            x0, y0, x1, y1 = [int(v * self.scale) for v in rect]
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2, tags="region")
        # 手动牌格：常显、细框（每格一个牌角框）
        w, h = int(self.cfg["table_corner_w"]), int(self.cfg["table_corner_h"])
        for side in ("left", "right"):
            pc = self.cfg.get(f"{side}_play")
            if not pc:
                continue
            for k in range(int(pc.get("n", 8))):
                x = int(pc["x0"]) + k * int(pc["pitch"])
                y = int(pc["y0"])
                x0, y0, x1, y1 = [int(v * self.scale) for v in (x, y, x + w, y + h)]
                self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ff8a3d", width=1, tags="region")
        # 底牌手动牌格：常显、细框（三张牌角框）
        bxs = self.cfg.get("bottom_xs")
        if bxs:
            bw, bh = int(self.cfg["bottom_corner_w"]), int(self.cfg["bottom_corner_h"])
            bdx, bdy = int(self.cfg["bottom_corner_dx"]), int(self.cfg["bottom_corner_dy"])
            btop = int(self.cfg.get("bottom_top", 99))
            for x in list(bxs)[:3]:
                x0, y0, x1, y1 = [int(v * self.scale) for v in
                                  (int(x) + bdx, btop + bdy, int(x) + bdx + bw, btop + bdy + bh)]
                self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ffd54a", width=1, tags="region")
        for key in ("icon_left", "icon_right", "icon_me"):
            box = self.cfg.get(key)
            if not box:
                continue
            x0, y0, x1, y1 = [int(v * self.scale) for v in box]
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ffd54a", width=2, tags="region")

    # ------------------------------------------------------------ 识别
    def _detect(self, prefix):
        edges = detect_edges(self.img, self.cfg[f"{prefix}_y0"], self.cfg[f"{prefix}_y1"],
                             self.cfg[f"{prefix}_x0"], self.cfg[f"{prefix}_x1"])
        return card_positions(edges, self.cfg["card_width"])

    def detect_hand(self):
        if self.img is None:
            self.say("请先载入截图")
            return
        xs = self._detect("hand")
        self.show_cards(xs, self.cfg["hand_y0"], "手牌")
        self.say(f"识别到 {len(xs)} 张手牌，请逐张选择点数")

    def detect_table(self):
        if self.img is None:
            self.say("请先载入截图")
            return
        xs = detect_edges(self.img, self.cfg["table_y0"], self.cfg["table_y1"],
                          self.cfg["table_x0"], self.cfg["table_x1"], min_gap=20)
        self.show_cards(xs, self.cfg["table_y0"], "桌面出牌", editable=True, table=True)
        self.say(f"桌面出牌区找到 {len(xs)} 个候选位置，识别成“?”的牌请选对点数再点“保存模板”")

    def _locate_bottom(self, x0, x1, y0, y1):
        """框选区里定位三张底牌：左边缘按三等分（识别时再小幅扫描容错），牌顶精确检测。

        返回 (xs, top)。牌顶用第一张牌左侧 margin 列（无点数笔画）找背景→白牌跳变。
        """
        g = to_gray(self.img.astype(np.float32))
        cw = (x1 - x0) / 3.0
        xs = [int(x0), int(x0 + cw), int(x0 + 2 * cw)]
        top = y0
        cx = min(xs[0] + 5, g.shape[1] - 1)
        col = g[y0:y1, cx]
        for i in range(len(col) - 3):
            if col[i] > 150 and col[i + 1] > 150 and col[i + 2] > 150:
                top = y0 + i
                break
        return xs, top

    def _bottom_preview(self, x):
        from vision import bottom_best_corner
        return bottom_best_corner(self.img, x, int(self.cfg["bottom_top"]),
                                  self.cfg, self.bottom_store)

    def detect_bottom(self):
        if self.img is None:
            self.say("请先载入截图")
            return
        xs = [int(v) for v in self.cfg.get("bottom_xs", [])][:3]
        self.show_cards(xs, int(self.cfg["bottom_top"]), "底牌（地主牌）", editable=True, bottom=True)
        self.say("顶部三张底牌：识别成“?”的请选对点数再点“保存模板”（多标几局凑齐 15 种点数）")

    def detect_play(self, side):
        """单独识别左家/右家出牌：有手动牌格按牌格逐格列出，否则自动找牌；可逐张改点数再存模板。"""
        if self.img is None:
            self.say("请先载入截图")
            return
        name = "左家" if side == "left" else "右家"
        pc = self.cfg.get(f"{side}_play")
        if pc:
            xs = [int(pc["x0"]) + k * int(pc["pitch"]) for k in range(int(pc.get("n", 8)))]
            y_top = int(pc["y0"])
        else:
            r = recognize_zone(self.img, self.cfg, side, None, self.table_store)
            xs = [c["x"] for c in r]
            y_top = int(self.cfg["table_y0"])
        self.show_cards(xs, y_top, f"{name}出牌", editable=True, play=side)
        self.say(f"{name}出牌：把“?”或认错的牌选对点数，再点“保存模板”")

    def _table_preview(self, x):
        """桌面白底牌：在牌顶附近切候选牌角，取匹配度最高的那张。"""
        best = None
        for patch in table_corners(self.img, x, self.cfg):
            rank, score = self.table_store.match(patch)
            if best is None or score > best[2]:
                best = (rank, patch, score)
        return best

    def open_play_grid(self, side):
        """手动牌格调整面板：起点x/牌顶y/间距/格数 可调，实时预览每格识别结果，牌格常显细框。"""
        if self.img is None:
            self.say("请先载入截图")
            return
        from vision import manual_corner
        default = {"x0": 556 if side == "left" else 1820, "y0": 450, "pitch": 47, "n": 8}
        pc = dict(default, **(self.cfg.get(f"{side}_play") or {}))
        win = tk.Toplevel(self.root)
        win.title(f"{'左' if side == 'left' else '右'}家牌格 · 手动调整")
        win.attributes("-topmost", True)
        row = ttk.Frame(win)
        row.pack(padx=8, pady=6)
        vars = {}
        for label, key in (("起点x", "x0"), ("牌顶y", "y0"), ("间距", "pitch"), ("格数", "n")):
            ttk.Label(row, text=label).pack(side="left")
            v = tk.StringVar(value=str(pc[key]))
            vars[key] = v
            ttk.Entry(row, textvariable=v, width=6).pack(side="left", padx=(0, 8))
        ttk.Label(win, text="调数值→预览，看每格裁出的牌角和识别结果，调到全部认对→应用→保存配置",
                  padding=(8, 0)).pack(anchor="w")
        pf = ttk.Frame(win)
        pf.pack(fill="both", expand=True, padx=8, pady=4)
        self._grid_thumbs = []

        def read():
            return {k: int(vars[k].get()) for k in ("x0", "y0", "pitch", "n")}

        def preview():
            for w in pf.winfo_children():
                w.destroy()
            self._grid_thumbs = []
            p = read()
            self.cfg[f"{side}_play"] = p
            self.draw_regions()
            w, h = int(self.cfg["table_corner_w"]), int(self.cfg["table_corner_h"])
            for k in range(p["n"]):
                x = p["x0"] + k * p["pitch"]
                rank, score, _ = manual_corner(self.img, x, p["y0"], self.cfg, self.table_store)
                crop = self.img[p["y0"]:p["y0"] + h, x:x + w]
                th = ImageTk.PhotoImage(Image.fromarray(crop.astype("uint8")).resize(
                    (w * 2, h * 2), Image.NEAREST))
                self._grid_thumbs.append(th)
                r = ttk.Frame(pf)
                r.pack(fill="x", pady=1)
                ttk.Label(r, image=th).pack(side="left")
                ttk.Label(r, text=f"格{k + 1} x={x}：{RANK_NAMES.get(rank, '?')}  {score:.2f}").pack(
                    side="left", padx=6)

        def apply():
            self.cfg[f"{side}_play"] = read()
            self.draw_regions()
            self.say(f"已设置{side}家手动牌格，点「保存配置」后助手按它识别")
            win.destroy()

        bf = ttk.Frame(win)
        bf.pack(pady=6)
        ttk.Button(bf, text="预览", command=preview).pack(side="left", padx=6)
        ttk.Button(bf, text="应用", command=apply).pack(side="left", padx=6)
        preview()

    def open_bottom_grid(self):
        """地主三张底牌手动牌格：起点x/牌顶y/间距 可调，实时预览，常显细框。"""
        if self.img is None:
            self.say("请先载入截图")
            return
        from vision import bottom_best_corner
        xs = list(self.cfg.get("bottom_xs") or [1149, 1255, 1360])
        pc = {"x0": int(xs[0]), "y0": int(self.cfg.get("bottom_top", 99)),
              "pitch": int(xs[1] - xs[0]) if len(xs) >= 2 else 106}
        win = tk.Toplevel(self.root)
        win.title("地主底牌牌格 · 手动调整")
        win.attributes("-topmost", True)
        row = ttk.Frame(win)
        row.pack(padx=8, pady=6)
        vars = {}
        for label, key in (("起点x", "x0"), ("牌顶y", "y0"), ("间距", "pitch")):
            ttk.Label(row, text=label).pack(side="left")
            v = tk.StringVar(value=str(pc[key]))
            vars[key] = v
            ttk.Entry(row, textvariable=v, width=6).pack(side="left", padx=(0, 8))
        ttk.Label(win, text="调数值→预览，看三张底牌牌角和识别结果，调到认对→应用→保存配置",
                  padding=(8, 0)).pack(anchor="w")
        pf = ttk.Frame(win)
        pf.pack(fill="both", expand=True, padx=8, pady=4)
        self._grid_thumbs = []

        def read():
            return {k: int(vars[k].get()) for k in ("x0", "y0", "pitch")}

        def preview():
            for w in pf.winfo_children():
                w.destroy()
            self._grid_thumbs = []
            p = read()
            self.cfg["bottom_xs"] = [p["x0"] + k * p["pitch"] for k in range(3)]
            self.cfg["bottom_top"] = p["y0"]
            self.draw_regions()
            for k in range(3):
                x = p["x0"] + k * p["pitch"]
                rank, score, patch = bottom_best_corner(self.img, x, p["y0"], self.cfg, self.bottom_store)
                r = ttk.Frame(pf)
                r.pack(fill="x", pady=1)
                if patch is not None:
                    th = ImageTk.PhotoImage(Image.fromarray(patch.astype("uint8")).resize(
                        (patch.shape[1] * 2, patch.shape[0] * 2), Image.NEAREST))
                    self._grid_thumbs.append(th)
                    ttk.Label(r, image=th).pack(side="left")
                ttk.Label(r, text=f"第{k + 1}张 x={x}：{RANK_NAMES.get(rank, '?')}  {score:.2f}").pack(
                    side="left", padx=6)

        def apply():
            p = read()
            self.cfg["bottom_xs"] = [p["x0"] + k * p["pitch"] for k in range(3)]
            self.cfg["bottom_top"] = p["y0"]
            self.draw_regions()
            self.say("已设置底牌手动牌格，点「保存配置」后助手按它识别")
            win.destroy()

        bf = ttk.Frame(win)
        bf.pack(pady=6)
        ttk.Button(bf, text="预览", command=preview).pack(side="left", padx=6)
        ttk.Button(bf, text="应用", command=apply).pack(side="left", padx=6)
        preview()

    def open_bottom_manual(self):
        """手动指定三张底牌：自动识别认错/认不出时，直接告诉助手底牌是什么，存进配置。

        助手启动后读到这个配置就按它来（不再被自动识别覆盖）；点「恢复自动识别」清掉。"""
        names = [RANK_NAMES[r] for r in RANKS]
        saved = self.cfg.get("bottom_manual_ranks")
        saved = [int(v) for v in saved][:3] if saved and len(saved) == 3 else None
        win = tk.Toplevel(self.root)
        win.title("指定底牌（三张地主牌）")
        win.attributes("-topmost", True)
        ttk.Label(win, text="自动识别底牌认错或认不出时，在下面直接选对三张牌：",
                  padding=(10, 8)).pack(anchor="w")
        row = ttk.Frame(win)
        row.pack(padx=10, pady=4)
        vars = []
        for k in range(3):
            ttk.Label(row, text=f"第{k + 1}张").pack(side="left")
            v = tk.StringVar(value=RANK_NAMES.get(saved[k], "?") if saved else "?")
            vars.append(v)
            ttk.Combobox(row, textvariable=v, values=["?"] + names, width=5,
                         state="readonly").pack(side="left", padx=(2, 10))
        ttk.Label(win, text="选好后点「保存到配置」，重启助手后生效。",
                  padding=(10, 0)).pack(anchor="w")

        def save():
            ranks = []
            for v in vars:
                if v.get() == "?":
                    messagebox.showwarning("没选完", "三张底牌都要选一个点数（不确定的那张先别手动指定）")
                    return
                ranks.append(LABEL2RANK[v.get()])
            self.cfg["bottom_manual_ranks"] = ranks
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
            self.say("已手动指定底牌：" + " ".join(RANK_NAMES[r] for r in ranks) +
                     "，重启助手后生效（想改回自动识别点「恢复自动识别」）")
            win.destroy()

        def clear():
            self.cfg.pop("bottom_manual_ranks", None)
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
            self.say("已恢复底牌自动识别")
            win.destroy()

        bf = ttk.Frame(win)
        bf.pack(pady=8)
        ttk.Button(bf, text="保存到配置", command=save).pack(side="left", padx=6)
        ttk.Button(bf, text="恢复自动识别", command=clear).pack(side="left", padx=6)
        if saved:
            self.say("当前手动指定的底牌：" + " ".join(RANK_NAMES[r] for r in saved))

    def show_cards(self, xs, y_top, title, editable=True, table=False, bottom=False, play=None):
        for w in self.list_frame.winfo_children():
            w.destroy()
        self.cards, self.thumbs, self.rows = [], [], []
        ttk.Label(self.list_frame, text=f"{title}：{len(xs)} 张",
                  font=("", 11, "bold")).pack(anchor="w", pady=2)
        for i, x in enumerate(xs):
            if bottom:
                rank, score, patch = self._bottom_preview(x)
            elif play:
                if self.cfg.get(f"{play}_play"):
                    rank, score, patch = manual_corner(self.img, x, y_top, self.cfg, self.table_store)
                else:
                    best = self._table_preview(x)
                    if best is None:
                        rank, patch, score = None, None, -1.0
                    else:
                        rank, patch, score = best
            elif table:
                best = self._table_preview(x)
                if best is None:
                    rank, patch, score = None, None, -1.0
                else:
                    rank, patch, score = best
            else:
                patch = crop_corner(self.img, x, y_top, self.cfg)
                rank, score = self.store.match(patch)
            row = ttk.Frame(self.list_frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=str(i + 1), width=3).pack(side="left")
            if patch is None:
                ttk.Label(row, text="（没找到牌）", width=16).pack(side="left", padx=4)
                continue
            tw = THUMB_W
            th = max(8, int(round(THUMB_W * patch.shape[0] / patch.shape[1])))
            thumb = ImageTk.PhotoImage(
                Image.fromarray(patch.astype("uint8")).resize((tw, th), Image.LANCZOS))
            self.thumbs.append(thumb)
            ttk.Label(row, image=thumb).pack(side="left", padx=4)
            if editable:
                var = tk.StringVar(value=RANK_NAMES.get(rank, "?") if rank else "?")
                ttk.Combobox(row, textvariable=var, values=LABELS, width=6,
                             state="readonly").pack(side="left")
                store = self.bottom_store if bottom else (
                    self.table_store if (table or play) else self.store)
                self.cards.append({"x": x, "y": y_top, "patch": patch, "var": var,
                                   "store": store})
            else:
                ttk.Label(row, text=RANK_NAMES.get(rank, "未识别"),
                          width=8).pack(side="left")
            ttk.Label(row, text=f"{score:.2f}", width=5).pack(side="left", padx=4)

    # ------------------------------------------------------------ 保存
    def save_templates(self):
        n = 0
        for c in self.cards:
            label = c["var"].get()
            if label == "?":
                continue
            c.get("store", self.store).add(LABEL2RANK[label], c["patch"])
            n += 1
        self.say(f"已保存 {n} 张模板，手牌 {len(self.store.ranks())} 种点数，"
                 f"桌面牌 {len(self.table_store.ranks())} 种，底牌 {len(self.bottom_store.ranks())} 种")
        messagebox.showinfo("完成", f"已保存 {n} 张模板。\n"
                            "手牌模板点数：" + "、".join(RANK_NAMES[r] for r in self.store.ranks())
                            + "\n桌面牌模板点数：" + "、".join(RANK_NAMES[r] for r in self.table_store.ranks())
                            + "\n底牌模板点数：" + "、".join(RANK_NAMES[r] for r in self.bottom_store.ranks()))

    def save_config(self):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, ensure_ascii=False, indent=2)
        self.say("配置已保存")
        messagebox.showinfo("完成", "配置已保存，可以关闭本窗口，运行助手了")


if __name__ == "__main__":
    from vision import minimize_console
    minimize_console()
    root = tk.Tk()
    App(root)
    root.mainloop()
