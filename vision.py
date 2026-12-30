# -*- coding: utf-8 -*-
"""截屏、牌面切片、模板识别。

两套牌面分开识别：
- 手牌是羊皮纸底色的大牌，牌角模板 64x140（上面点数、下面花色）；
- 桌面出的牌是白底小牌，牌角模板 30x60（同样上面点数、下面花色）。
比对时都只取模板上部（点数区域）做灰度相关性匹配，所以同一张牌不管什么花色、
红字黑字都能认出来。大小王字形一样，再用文字颜色区分（红=大王，黑=小王）。
"""

import os

import numpy as np
from PIL import Image

import mss

HERE = os.path.dirname(os.path.abspath(__file__))
ICON_DIR = os.path.join(HERE, "templates_icons")
TABLE_DIR = os.path.join(HERE, "templates_table")
BOTTOM_DIR = os.path.join(HERE, "templates_bottom")

RANKS = list(range(3, 18))          # 3~10, J=11, Q=12, K=13, A=14, 2=15, 小王=16, 大王=17
RANK_NAMES = {
    3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10",
    11: "J", 12: "Q", 13: "K", 14: "A", 15: "2", 16: "小王", 17: "大王",
}

DEFAULT_CFG = {
    "hand_y0": 1006,      # 手牌区上边缘（大致位置即可，会自动对准每张牌的牌顶）
    "hand_y1": 1330,      # 手牌下边缘
    "hand_x0": 540,       # 手牌搜索范围左
    "hand_x1": 2000,      # 手牌搜索范围右
    "card_width": 196,    # 单张牌宽度（像素）
    "corner_w": 64,       # 手牌左上角模板宽
    "corner_h": 140,      # 手牌左上角模板高（要同时装下点数 + 花色）
    "corner_dx": 3,       # 模板相对牌左边缘的偏移
    "corner_dy": 0,       # 模板相对牌上边缘的偏移
    "table_y0": 360,      # 桌面出牌区（左右两家），宽度放宽到接近全屏，长牌型也框得进来
    "table_y1": 640,
    "table_x0": 100,
    "table_x1": 2460,
    # 下方按钮区（不出/提示/出牌 或 不叫/叫财主）：这块亮着=轮到我操作（出牌或叫地主）
    "btn_probe": [1420, 890, 1520, 930],
    # 三分屏：左家区 / 中间区 / 右家区，各自只在本区域里取信息
    "zone_left": [0, 0, 1200, 1000],
    "zone_center": [1200, 0, 1600, 1000],
    "zone_right": [1600, 0, 2560, 1000],
    # 倒计时圆盘出现的三个位置（哪一区亮着就是谁在想：left=左家，center=我，right=右家）
    "timer_pos": {"left": [586, 510], "center": [1278, 696], "right": [1974, 510]},
    "table_corner_w": 30,  # 桌面白底牌的牌角模板宽
    "table_corner_h": 60,  # 桌面白底牌的牌角模板高
    # 顶部三张底牌（地主牌）：位置固定，白底衬线小牌（字体与手牌/桌面牌都不同，单独模板）
    "bottom_x0": 1130, "bottom_x1": 1470,
    "bottom_y0": 90, "bottom_y1": 230,
    "bottom_top": 99,          # 底牌上边缘（固定，不上下移动）
    "bottom_xs": [1149, 1255, 1360],   # 三张底牌左边缘（位置固定）
    "bottom_card_w": 100,      # 底牌单张宽（用来整理边缘）
    "bottom_corner_w": 36, "bottom_corner_h": 80,
    "bottom_corner_dx": 10, "bottom_corner_dy": 4,
    # 三个玩家名字左边的身份图标（地主=金冠，农民=白头巾）所在的小框（放宽一点，徽章会让面板上下移动）
    "icon_left": [150, 218, 284, 330],
    "icon_right": [1890, 222, 2004, 332],
    "icon_me": [40, 900, 180, 1010],
}


# ---------------------------------------------------------------- 窗口
def minimize_console():
    """启动时把承载它的命令行窗口（cmd / PowerShell / Windows Terminal）最小化。"""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        console_classes = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS",
                           "PseudoConsoleWindow"}
        hwnds = []
        hwnd = kernel32.GetConsoleWindow()
        if hwnd:
            hwnds.append(hwnd)
        fg = user32.GetForegroundWindow()
        if fg and fg not in hwnds:
            hwnds.append(fg)
        for h in hwnds:
            buf = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(h, buf, 256)
            if buf.value in console_classes:
                user32.ShowWindow(h, 6)          # SW_MINIMIZE
                return True
    except Exception:
        pass
    return False


# ---------------------------------------------------------------- 截屏
BASE_W, BASE_H = 2560, 1440      # 所有坐标、模板都是按 2560x1440 调的


def fit_base(arr):
    """截到的画面不是 2560x1440（比如游戏在 1920x1080）时，缩放到 2560x1440 再识别。"""
    if arr.shape[1] == BASE_W and arr.shape[0] == BASE_H:
        return arr
    im = Image.fromarray(np.ascontiguousarray(arr)).resize((BASE_W, BASE_H), Image.LANCZOS)
    return np.asarray(im)


def grab_screen(region=None):
    """截屏，返回 RGB 数组。region=(left, top, right, bottom)，不传则截主屏幕。"""
    with mss.mss() as sct:
        if region is None:
            shot = sct.grab(sct.monitors[1])
        else:
            shot = sct.grab({"left": region[0], "top": region[1],
                             "width": region[2] - region[0],
                             "height": region[3] - region[1]})
        arr = np.asarray(shot)
        arr = arr[:, :, 2::-1].copy()
    return fit_base(arr)


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"))


def to_gray(img):
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


# ---------------------------------------------------------------- 找牌
def detect_edges(img, y0, y1, x0, x1, min_gap=40):
    """在一条横向区域里找牌的左边缘（列亮度突变的位置）。"""
    gray = to_gray(img)[y0:y1, x0:x1]
    prof = gray.mean(axis=0)
    grad = np.abs(np.diff(prof))
    thr = max(12.0, float(grad.mean() + grad.std()))
    peaks = [i + x0 for i in range(2, len(grad) - 2)
             if grad[i] > thr and grad[i] >= grad[max(0, i - 4):i + 5].max()]
    merged = []
    for p in peaks:
        if not merged or p - merged[-1] >= min_gap:
            merged.append(p)
    return merged


def card_positions(edges, card_width):
    """把边缘位置整理成每张牌的左边缘（补上漏检的牌）。"""
    edges = list(edges)
    # 最后一个可能是最后一张牌的右边缘
    if len(edges) >= 2 and edges[-1] - edges[-2] > card_width * 0.75:
        edges = edges[:-1]
    if len(edges) < 2:
        return edges
    gaps = np.diff(edges)
    pitch = float(np.median(gaps))
    out = [edges[0]]
    for e in edges[1:]:
        k = int(round((e - out[-1]) / pitch))
        for _ in range(max(1, k) - 1):
            out.append(out[-1] + pitch)
        out.append(e)
    return [int(round(v)) for v in out]


# ---------------------------------------------------------------- 牌角定位
def find_card_tops(img, x, y_hint, cfg, up=170, down=340, strip_w=None, dx=None,
                   drop=45.0, frac=0.85, limit=4):
    """在 y_hint 附近找这张牌的上边缘，返回从上到下所有候选（最多 limit 个）。

    牌顶边框的特征很稳定：亮（1~4 行）→ 一条暗线 → 亮（牌面）。
    手牌区框得偏高偏低、或者某张牌被点选后上移，都能重新对准。
    """
    H, W = img.shape[:2]
    w = cfg["corner_w"] if strip_w is None else strip_w
    dx = cfg["corner_dx"] if dx is None else dx
    a = max(0, int(x + dx + 4))
    b = min(W, max(a + 8, int(x + dx + w - 4)))
    ya = max(0, int(y_hint) - up)
    yb = min(H, int(y_hint) + down)
    if yb - ya < 24 or b - a < 6:
        return []
    gray = to_gray(img[ya:yb, a:b])
    strip = gray.mean(axis=1)
    tops = []
    for i in range(0, len(strip) - 14):
        base = float(np.median(strip[i + 6:i + 18]))   # 牌面亮度
        if base >= 110:
            # 亮牌面：亮（1~4 行）→ 一条暗线 → 亮（牌面）
            if strip[i] < base - 25 or strip[i + 7:i + 11].mean() < base - 25:
                continue
            dark = (gray[i + 1:i + 7] <= base - drop).mean(axis=1)
            if float(dark.max()) < frac:
                continue
        elif base < 100:
            # 深色皮肤：暗背景 → 一条亮边框 → 暗牌面
            if strip[i] > base + 25 or strip[i + 7:i + 11].mean() > base + 25:
                continue
            bright = (gray[i + 1:i + 7] >= base + drop).mean(axis=1)
            if float(bright.max()) < frac:
                continue
        else:
            continue
        if tops and ya + i - tops[-1] < 3:
            continue
        tops.append(ya + i)
        if len(tops) >= limit:
            break
    return tops


def find_card_top(img, x, y_hint, cfg, up=170, down=340, strip_w=None, dx=None,
                  drop=45.0, frac=0.85):
    """在 y_hint 附近找这张牌的上边缘（第一个候选），找不到返回 None。"""
    tops = find_card_tops(img, x, y_hint, cfg, up=up, down=down, strip_w=strip_w,
                          dx=dx, drop=drop, frac=frac, limit=1)
    return tops[0] if tops else None


def _refine_top(img, x, top, cfg):
    """用牌顶那条暗线的亚像素中心把上边缘统一到同一行（消除 1~2 像素抖动）。"""
    H, W = img.shape[:2]
    a = max(0, int(x + cfg["corner_dx"] + 4))
    b = min(W, max(a + 8, int(x + cfg["corner_dx"] + cfg["corner_w"] - 4)))
    ya = max(0, int(top) - 4)
    strip = to_gray(img[ya:top + 14, a:b]).mean(axis=1)
    base = int(top) - ya
    seg = strip[base + 2:base + 10]
    if len(seg) < 4:
        return int(top)
    face = float(np.median(strip[base + 6:base + 12]))
    if face < 110:
        m = float(seg.max())
        thr = m - 25.0
        wts = np.clip(seg - thr, 0, None)   # 亮边框
    else:
        m = float(seg.min())
        thr = m + 25.0
        wts = np.clip(thr - seg, 0, None)   # 暗边框
    if wts.sum() <= 1e-6:
        return int(top)
    idx = np.arange(base + 2, base + 2 + len(seg))
    L = float((idx * wts).sum() / wts.sum()) + ya
    return int(round(L - 5.44))


def _refine_left(img, x, top, cfg):
    """在 x 附近找牌左边框那条暗线，返回对齐后的牌角左起点。"""
    H, W = img.shape[:2]
    a = max(0, int(x) - 8)
    b = min(W, int(x) + 22)
    g = to_gray(img[top + 10:top + 130, a:b])
    col = g.mean(axis=0)
    n = len(col)
    if n < 8:
        return int(x + cfg["corner_dx"])
    dark = float(np.median(col[6:14])) < 110   # 牌面深色→找亮边框
    bthr = max(120.0, float(np.percentile(col, 80)) - 30.0)
    best = None
    for c in range(1, n - 3):
        pos = a + c
        if pos < x - 2 or pos > x + 9:
            continue
        if dark:
            # 亮线两侧都要是暗色（牌面/背景）
            if col[max(0, c - 3):c].max() > col[c] - 20 or col[c + 1:c + 4].max() > col[c] - 20:
                continue
            if best is None or col[c] > col[best]:
                best = c
        else:
            # 暗线两侧都要有亮色牌面（排除牌外本来就是暗色的背景）
            if col[max(0, c - 3):c].max() < bthr or col[c + 1:c + 4].max() < bthr:
                continue
            if best is None or col[c] < col[best]:
                best = c
    if best is None:
        return int(x + cfg["corner_dx"])
    m = float(col[best])
    thr = m - 25.0 if dark else m + 25.0
    lo = max(0, best - 2)
    hi = min(n, best + 3)
    idx = np.arange(lo, hi)
    wts = np.clip(col[lo:hi] - thr, 0, None) if dark else np.clip(thr - col[lo:hi], 0, None)
    L = float((idx * wts).sum() / wts.sum()) + a if wts.sum() > 1e-6 else a + best
    return int(round(L - 3.0))


def crop_corner(img, x, y_top, cfg, align=True):
    """切出一张牌的左上角（点数 + 花色）。align=True 时自动对准牌顶和左边框。"""
    w, h = cfg["corner_w"], cfg["corner_h"]
    if align:
        top = find_card_top(img, x, y_top, cfg)
        if top is not None:
            top = _refine_top(img, x, top, cfg)
            x0 = _refine_left(img, x, top, cfg)
        else:
            top = int(y_top)
            x0 = int(x + cfg["corner_dx"])
        y0 = top + cfg["corner_dy"]
    else:
        x0 = int(x + cfg["corner_dx"])
        y0 = int(y_top + cfg["corner_dy"])
    x0 = min(max(0, x0), max(0, img.shape[1] - w))
    y0 = min(max(0, y0), max(0, img.shape[0] - h))
    return img[y0:y0 + h, x0:x0 + w]


# ---------------------------------------------------------------- 模板
def _norm(a):
    a = np.asarray(a, dtype=np.float32)
    a = a - a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 1e-6 else a


def _gray(a):
    return 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]


def _redness(a):
    """文字像素（偏暗的像素）的平均 R-G，红字明显偏高，用来区分大小王。"""
    g = _gray(a)
    mask = g < 110
    if not mask.any():
        return 0.0
    return float((a[:, :, 0] - a[:, :, 1])[mask].mean())


class TemplateStore:
    """按点数保存牌角模板，支持每个点数多张样本。

    模板存的是完整牌角（点数 + 花色）；匹配只比较上部点数区域的灰度，
    所以同一张牌不管什么花色都能认出来。大小王字形相同，按文字红/黑区分。
    手牌模板（140 高）和桌面牌模板（60 高）都可以用，点数区域按高度比例取。
    """

    RANK_RATIO = 0.6      # 模板上部多少比例是点数区域（手牌 84/140，桌面 36/60）
    JOKER_RED = 35.0      # 文字 R-G 超过这个值算红字（大王）

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self.templates = {}
        self.reload()

    @classmethod
    def _rank_rows(cls, arr):
        return max(8, int(round(arr.shape[0] * cls.RANK_RATIO)))

    def _prep(self, arr):
        top = arr[:self._rank_rows(arr)]
        return {"gray": _norm(_gray(top)), "red": _redness(top), "arr": arr}

    def reload(self):
        self.templates = {}
        for fn in sorted(os.listdir(self.path)):
            if not fn.endswith(".npy"):
                continue
            try:
                rank = int(fn.split("_")[0])
                arr = np.asarray(np.load(os.path.join(self.path, fn)), dtype=np.float32)
            except Exception:
                continue
            if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] < 8:
                continue
            self.templates.setdefault(rank, []).append(self._prep(arr))

    def add(self, rank, patch):
        arr = np.asarray(patch, dtype=np.float32)
        # 同一张牌角已经存过就不重复保存
        for s in self.templates.get(rank, []):
            if s["arr"].shape == arr.shape and float(np.abs(s["arr"] - arr).max()) < 1e-3:
                return
        idx = 0
        while os.path.exists(os.path.join(self.path, f"{rank}_{idx}.npy")):
            idx += 1
        np.save(os.path.join(self.path, f"{rank}_{idx}.npy"), arr)
        self.templates.setdefault(rank, []).append(self._prep(arr))

    def match(self, patch, min_score=0.86):
        arr = np.asarray(patch, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] < 8:
            return None, -1.0
        top = arr[:self._rank_rows(arr)]
        p = _norm(_gray(top))
        scores = {}
        for rank, samples in self.templates.items():
            best = -1.0
            for t in samples:
                if t["gray"].shape != p.shape:
                    continue
                s = float((p * t["gray"]).sum())
                if s > best:
                    best = s
            if best > -1.0:
                scores[rank] = best
        if not scores:
            return None, -1.0
        rank = max(scores, key=scores.get)
        score = scores[rank]
        # 大小王：字形一样，用红/黑区分（红=大王17，黑=小王16）；
        # 有些皮肤大小王底色/花纹不同，形状分差得开时直接按形状分
        if rank in (16, 17):
            s16, s17 = scores.get(16, -1.0), scores.get(17, -1.0)
            if abs(s16 - s17) > 0.08:
                rank = 16 if s16 > s17 else 17
            else:
                rank = 17 if _redness(top) >= self.JOKER_RED else 16
            score = scores.get(rank, score)
        return (rank if score >= min_score else None), score

    def ranks(self):
        return sorted(self.templates)


# ---------------------------------------------------------------- 识别
ICON_BRIGHT = 140      # 身份图标比名字面板亮很多，用亮度把图标从面板里抠出来


def _icon_crop(patch, thr=ICON_BRIGHT, pad=2, min_px=60):
    """从一块区域里抠出亮色图标本身：取最大的一坨亮像素（8 邻域连通）的外框。

    这样框里混进名字文字、分数、徽章之类的零碎亮块也不影响；没有亮图标返回 None。
    """
    arr = np.asarray(patch, dtype=np.float32)
    if arr.ndim != 3:
        return None
    g = to_gray(arr)
    mask = g > thr
    if int(mask.sum()) < min_px:
        return None
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    best = None
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        cnt = 0
        bx0 = bx1 = x0
        by0 = by1 = y0
        while stack:
            cy, cx = stack.pop()
            cnt += 1
            if cx < bx0:
                bx0 = cx
            if cx > bx1:
                bx1 = cx
            if cy < by0:
                by0 = cy
            if cy > by1:
                by1 = cy
            for ny in (cy - 1, cy, cy + 1):
                if ny < 0 or ny >= h:
                    continue
                for nx in (cx - 1, cx, cx + 1):
                    if nx < 0 or nx >= w:
                        continue
                    if mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        if best is None or cnt > best[0]:
            best = (cnt, bx0, by0, bx1, by1)
    if best is None or best[0] < min_px:
        return None
    _, bx0, by0, bx1, by1 = best
    x0 = max(0, bx0 - pad)
    y0 = max(0, by0 - pad)
    x1 = min(w, bx1 + pad + 1)
    y1 = min(h, by1 + pad + 1)
    return arr[y0:y1, x0:x1]


class IconStore:
    """身份图标模板（地主=金冠，农民=白头巾）。

    只比较图标本身：先按亮像素外框把图标抠出来，再缩放到 64x64 做相关性比对。
    这样图标出现在哪个座位、位置偏几个像素都能认；叫地主阶段还没发身份时
    框里只有深色面板、没有亮图标，直接判为未识别。
    """

    SIZE = (64, 64)

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self.templates = {}
        self.reload()

    def _prep(self, patch):
        crop = _icon_crop(patch)
        if crop is None:
            return None
        im = Image.fromarray(np.clip(crop, 0, 255).astype("uint8")).resize(self.SIZE, Image.LANCZOS)
        return np.asarray(im, dtype=np.float32)

    def reload(self):
        self.templates = {}
        for fn in sorted(os.listdir(self.path)):
            if not fn.endswith(".npy"):
                continue
            cls = fn.split("_")[0]
            try:
                arr = np.load(os.path.join(self.path, fn))
            except Exception:
                continue
            self.templates.setdefault(cls, []).append(_norm(arr))

    def add(self, cls, patch):
        arr = self._prep(patch)
        if arr is None:
            return False
        idx = 0
        while os.path.exists(os.path.join(self.path, f"{cls}_{idx}.npy")):
            idx += 1
        np.save(os.path.join(self.path, f"{cls}_{idx}.npy"), arr)
        self.templates.setdefault(cls, []).append(_norm(arr))
        return True

    def match(self, patch, min_score=0.75):
        arr = self._prep(patch)
        if arr is None or not self.templates:
            return None, -1.0
        p = _norm(arr)
        best, score = None, -1.0
        for cls, arrs in self.templates.items():
            for t in arrs:
                s = float((p * t).sum())
                if s > score:
                    best, score = cls, s
        return (best if score >= min_score else None), score


def recognize_roles(img, cfg, icons):
    """识别三个玩家名字左边的身份图标，返回 {left/right/me: 'landlord'/'farmer'/None}。"""
    out = {"left": None, "right": None, "me": None}
    for key in out:
        box = cfg.get(f"icon_{key}")
        if not box:
            continue
        x0, y0, x1, y1 = [int(v) for v in box]
        h, w = img.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        cls, score = icons.match(img[y0:y1, x0:x1])
        out[key] = cls
    return out


def recognize_timer(img, cfg):
    """三分屏看倒计时圆盘出现在哪个区域：left=左家在想，center=我，right=右家，没找到返回 None。

    圆盘特征：深色圆底 + 白色数字 + 外圈一段白色圆弧（圆弧会随时间变短，所以只要求有弧）。
    """
    pos = cfg.get("timer_pos") or {}
    if not pos:
        return None
    g = to_gray(np.asarray(img, dtype=np.float32))
    H, W = g.shape
    r1 = 56
    yy, xx = np.mgrid[-r1:r1 + 1, -r1:r1 + 1]
    rr = np.hypot(xx, yy)
    band = (rr >= 40) & (rr <= 56)
    inner = rr <= 30
    scores = {}
    for key, (cx, cy) in pos.items():
        cx, cy = int(cx), int(cy)
        best = 0.0
        for y in range(cy - 14, cy + 15, 2):
            for x in range(cx - 14, cx + 15, 2):
                if x - r1 < 0 or y - r1 < 0 or x + r1 >= W or y + r1 >= H:
                    continue
                sub = g[y - r1:y + r1 + 1, x - r1:x + r1 + 1]
                ring = float((sub[band] > 165).mean())
                if ring < 0.15:
                    continue
                if float(sub[inner].mean()) > 150:
                    continue          # 圆内是亮底（比如白牌），不是倒计时圆盘
                dig = float((sub[inner] > 165).mean())
                if dig < 0.06:
                    continue          # 圆内没有白色数字
                best = max(best, ring + dig)
        scores[key] = best
    if not scores:
        return None
    top = max(scores, key=scores.get)
    if scores[top] < 0.35:
        return None
    return top


def recognize_buttons(img, cfg):
    """屏幕下方「不出 / 提示 / 出牌」（或叫地主时的「不叫 / 叫财主」）按钮亮着 → 轮到我操作。

    注意：跟牌时如果压不住，游戏会把「提示」按钮藏起来，只剩「不出 / 出牌」两个按钮、
    而且整体往左移；所以探针取「出牌 / 叫财主」按钮的公共区域。
    """
    box = cfg.get("btn_probe")
    if not box:
        return None
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    patch = np.asarray(img[y0:y1, x0:x1], dtype=np.float32)
    if patch.ndim != 3:
        return None
    return bool(float(to_gray(patch).mean()) > 140.0)


def recognize_hand(img, cfg, store):
    """识别自己的手牌，返回 [{x, rank, score}, ...]。"""
    edges = detect_edges(img, cfg["hand_y0"], cfg["hand_y1"], cfg["hand_x0"], cfg["hand_x1"])
    xs = card_positions(edges, cfg["card_width"])
    out = []
    for x in xs:
        patch = crop_corner(img, x, cfg["hand_y0"], cfg)
        rank, score = store.match(patch)
        out.append({"x": x, "rank": rank, "score": score})
    return out


def table_corner_positions(img, x, cfg):
    """桌面出牌区是白底小牌（尺寸固定）：定位牌顶后给出若干候选牌角的左上角坐标。

    牌的左边缘检测有一两个像素的误差，这里在 x 附近小幅平移都试一遍。
    """
    w, h = cfg["table_corner_w"], cfg["table_corner_h"]
    mid = (cfg["table_y0"] + cfg["table_y1"]) // 2
    span = (cfg["table_y1"] - cfg["table_y0"]) // 2 + 80
    top = find_card_top(img, x, mid, cfg, up=span, down=span, strip_w=34, dx=2,
                        drop=35.0, frac=0.6)
    if top is None:
        return []
    H, W = img.shape[:2]
    out = []
    for dy in (-1, 0, 1):
        for dx in range(-2, 13):
            x0, y0 = int(x) + dx, top + dy
            if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
                continue
            out.append((x0, y0))
    return out


def table_corners(img, x, cfg):
    """切出桌面牌的候选牌角（图像块）。"""
    w, h = cfg["table_corner_w"], cfg["table_corner_h"]
    return [img[y0:y0 + h, x0:x0 + w] for x0, y0 in table_corner_positions(img, x, cfg)]


def _subpixel_crop(img, x0, y0, w, h):
    """按小数坐标双线性切出 w x h 的牌角（x0 / y0 可以带 0.5）。"""
    ix, iy = int(np.floor(x0)), int(np.floor(y0))
    fx, fy = x0 - ix, y0 - iy
    H, W = img.shape[:2]
    if ix < 0 or iy < 0 or ix + w + 2 > W or iy + h + 2 > H:
        return None
    sub = np.ascontiguousarray(img[iy:iy + h + 2, ix:ix + w + 2])
    im = Image.fromarray(sub)
    box = (fx, fy, fx + w, fy + h)
    return np.asarray(im.transform((w, h), Image.EXTENT, box, Image.BILINEAR))


_HALF_SHIFTS = ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5),
                (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5))


def recognize_zone(img, cfg, side, store, table_store=None):
    """三分屏里的一侧（left / right）：只在该侧区域里找牌、认牌，返回这一家打出的牌。

    若配置了手动牌格 cfg[f'{side}_play']（用户框选定义），按固定牌格逐格认牌，
    不做边缘检测（不会把牌数徽章/倒计时误认成牌，叠牌也能数对）。
    """
    store = table_store if (table_store is not None and table_store.ranks()) else None
    if cfg.get(f"{side}_play"):
        return recognize_zone_manual(img, cfg, side, store)
    box = cfg.get(f"zone_{side}") or [cfg["table_x0"], 0, cfg["table_x1"], 1440]
    x0z, x1z = max(int(box[0]), int(cfg["table_x0"])), min(int(box[2]), int(cfg["table_x1"]))
    if x1z <= x0z or store is None:
        return []
    edges = detect_edges(img, cfg["table_y0"], cfg["table_y1"], x0z, x1z, min_gap=20)
    w, h = cfg["table_corner_w"], cfg["table_corner_h"]
    mid = (cfg["table_y0"] + cfg["table_y1"]) // 2
    span = (cfg["table_y1"] - cfg["table_y0"]) // 2 + 80
    H, W = img.shape[:2]
    out = []
    for x in edges:
        best = (None, -1.0)
        tops = find_card_tops(img, x, mid, cfg, up=span, down=span, strip_w=34, dx=2,
                              drop=35.0, frac=0.6, limit=6)
        for top in tops:
            # 粗筛：先按几个固定偏移试一下，不像牌就跳过这个候选牌顶
            cx = int(x) + 4
            if top < 0 or cx < 0 or cx + w > W or top + h > H:
                continue
            coarse = 0.0
            for d in (1, 4, 7, 10, 12):
                if 0 <= int(x) + d and int(x) + d + w <= W:
                    coarse = max(coarse, store.match(img[top:top + h, int(x) + d:int(x) + d + w])[1])
            if coarse < 0.5:
                continue
            best_xy = None
            for dy in (-1, 0, 1):
                for dx in range(-2, 13):
                    px, py = int(x) + dx, top + dy
                    if px < 0 or py < 0 or px + w > W or py + h > H:
                        continue
                    rank, score = store.match(img[py:py + h, px:px + w])
                    if score > best[1]:
                        best = (rank, score)
                        best_xy = (px, py)
            # 整数像素对齐后分数不够高时，再按半像素微调（牌角边缘常有半个像素的错位）
            if best_xy is not None and 0.7 <= best[1] < 0.95:
                bx, by = best_xy
                for ddx, ddy in _HALF_SHIFTS:
                    patch = _subpixel_crop(img, bx + ddx, by + ddy, w, h)
                    if patch is None:
                        continue
                    rank, score = store.match(patch)
                    if score > best[1]:
                        best = (rank, score)
        # 桌面识别要求更高，避免把场景误认成牌
        if best[1] < 0.9:
            best = (None, best[1])
        out.append({"x": x, "rank": best[0], "score": best[1]})
    return out


def recognize_table_zoned(img, cfg, store, table_store=None):
    """三分屏：左家区、右家区各自识别这一家出的牌，返回 {"left": [...], "right": [...]}。"""
    return {side: recognize_zone(img, cfg, side, store, table_store) for side in ("left", "right")}


def manual_corner(img, x, y, cfg, store):
    """固定牌格 (x,y) 处小幅扫描取最佳匹配牌角（容忍手动框选的几个像素误差）。

    返回 (rank, score, patch)。
    """
    w, h = int(cfg["table_corner_w"]), int(cfg["table_corner_h"])
    H, W = img.shape[:2]
    best = (None, -1.0, None)
    for dy in range(-4, 5):
        for dx in range(-3, 19):
            px, py = int(x) + dx, int(y) + dy
            if px < 0 or py < 0 or px + w > W or py + h > H:
                continue
            patch = img[py:py + h, px:px + w]
            rank, score = store.match(patch)
            if score > best[1]:
                best = (rank, score, patch)
    return best


def recognize_zone_manual(img, cfg, side, store):
    """按用户定义的手动牌格逐格认牌：从首张 x0 起、间距 pitch，连续认出牌就计入，遇到空格停止。"""
    pc = cfg.get(f"{side}_play")
    if not pc or store is None or not store.ranks():
        return []
    x0, y0, pitch = int(pc["x0"]), int(pc["y0"]), int(pc["pitch"])
    n = int(pc.get("n", 20))
    out = []
    for k in range(n):
        x = x0 + k * pitch
        rank, score, _ = manual_corner(img, x, y0, cfg, store)
        if rank is None or score < 0.9:
            break
        out.append({"x": x, "rank": rank, "score": score})
    return out


def recognize_table(img, cfg, store, table_store=None):
    """识别桌面出牌区的牌（左右两家打出的白底牌），按左家区 + 右家区合并返回。"""
    z = recognize_table_zoned(img, cfg, store, table_store)
    return z["left"] + z["right"]


def bottom_best_corner(img, x, top, cfg, bottom_store):
    """在底牌牌角附近小幅扫描（dx/dy），取匹配度最高的牌角。容忍框选/定位的几个像素误差。

    返回 (rank, score, patch)。
    """
    w, h = int(cfg["bottom_corner_w"]), int(cfg["bottom_corner_h"])
    bx, by = int(cfg["bottom_corner_dx"]), int(cfg["bottom_corner_dy"])
    H, W = img.shape[:2]
    best = (None, -1.0, None)
    for dy in range(-3, 5):
        for dx in range(-6, 16):
            px, py = int(x) + bx + dx, int(top) + by + dy
            if px < 0 or py < 0 or px + w > W or py + h > H:
                continue
            patch = img[py:py + h, px:px + w]
            rank, score = bottom_store.match(patch, min_score=0.67)
            if score > best[1]:
                best = (rank, score, patch)
    return best


def recognize_bottom(img, cfg, bottom_store):
    """识别顶部三张底牌（地主牌），返回 [{x, rank, score}, ...]（最多 3 张）。

    底牌位置固定、不上下移动，牌顶用 cfg['bottom_top']；字体与手牌/桌面牌不同，
    用单独的 templates_bottom 模板库匹配。模板库为空时返回 []。
    """
    if bottom_store is None or not bottom_store.ranks():
        return []
    xs = [int(v) for v in cfg.get("bottom_xs", [])][:3]
    top = int(cfg["bottom_top"])
    out = []
    for x in xs:
        rank, score, _ = bottom_best_corner(img, x, top, cfg, bottom_store)
        out.append({"x": x, "rank": rank, "score": score})
    return out
