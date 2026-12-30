# -*- coding: utf-8 -*-
"""神经网络出牌建议（纯 numpy 推理，不依赖 torch / onnxruntime）。

模型：在 ai_train 里微调好的 DouZero 架构网络（三个位置各一个：landlord / landlord_up / landlord_down），
权重导出成 ai_train/model/*.npz。这里按 DouZero 的特征格式拼输入，对每个合法出牌算 Q 值取最大。
"""
import os
from collections import Counter

import numpy as np

from cards import gen_moves, parse_combo

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "ai_train", "model")

C2COL = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7, 11: 8, 12: 9, 13: 10, 14: 11, 17: 12}
ONES = {0: [0, 0, 0, 0], 1: [1, 0, 0, 0], 2: [1, 1, 0, 0], 3: [1, 1, 1, 0], 4: [1, 1, 1, 1]}


def to_dz(cards):
    """我们的牌值 → DouZero 牌值（2→17，小王→20，大王→30）。"""
    out = []
    for c in cards:
        if c == 15:
            out.append(17)
        elif c == 16:
            out.append(20)
        elif c == 17:
            out.append(30)
        else:
            out.append(c)
    return out


def cards2array(cards_dz):
    """DouZero 的 54 维牌编码。"""
    if len(cards_dz) == 0:
        return np.zeros(54, dtype=np.float32)
    m = np.zeros((4, 13), dtype=np.float32)
    j = np.zeros(2, dtype=np.float32)
    cnt = Counter(cards_dz)
    for card, n in cnt.items():
        if card < 20:
            m[:, C2COL[card]] = ONES[min(n, 4)]
        elif card == 20:
            j[0] = 1
        elif card == 30:
            j[1] = 1
    return np.concatenate((m.flatten("F"), j))


def one_hot(n, maxn):
    v = np.zeros(maxn, dtype=np.float32)
    v[max(int(n), 1) - 1] = 1
    return v


def bomb_one_hot(n):
    v = np.zeros(15, dtype=np.float32)
    v[min(int(n), 14)] = 1
    return v


def build_z(action_seq):
    seq = list(action_seq)[-15:]
    seq = [[] for _ in range(15 - len(seq))] + seq
    arr = np.zeros((15, 54), dtype=np.float32)
    for i, a in enumerate(seq):
        arr[i] = cards2array(to_dz(a))
    return arr.reshape(5, 162)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NeuralAdvisor:
    """加载三个位置的 npz 权重；模型不存在时 available=False。"""

    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.models = {}
        for p in ("landlord", "landlord_up", "landlord_down"):
            path = os.path.join(model_dir, f"{p}.npz")
            if os.path.exists(path):
                z = np.load(path)
                self.models[p] = {k: z[k] for k in z.files}
        self.available = len(self.models) == 3

    @staticmethod
    def _forward(m, z, x):
        """m: 权重 dict；z: (n,5,162)；x: (n,dim)。返回 (n,) 的 Q 值（支持任意隐藏宽度/层数）。"""
        W_ih = m["lstm_weight_ih_l0"]
        W_hh = m["lstm_weight_hh_l0"]
        b = m["lstm_bias_ih_l0"] + m["lstm_bias_hh_l0"]
        H = W_hh.shape[1]
        n = z.shape[0]
        h = np.zeros((n, H), dtype=np.float32)
        c = np.zeros((n, H), dtype=np.float32)
        for t in range(z.shape[1]):
            gates = z[:, t, :] @ W_ih.T + h @ W_hh.T + b
            i = _sigmoid(gates[:, :H])
            f = _sigmoid(gates[:, H:2 * H])
            g = np.tanh(gates[:, 2 * H:3 * H])
            o = _sigmoid(gates[:, 3 * H:4 * H])
            c = f * c + i * g
            h = o * np.tanh(c)
        out = np.concatenate([h, x], axis=1)
        layers = sorted(int(k[5:].split("_")[0]) for k in m if k.startswith("dense") and k.endswith("_weight"))
        for idx, k in enumerate(layers):
            out = out @ m[f"dense{k}_weight"].T + m[f"dense{k}_bias"]
            if idx < len(layers) - 1:
                out = np.maximum(out, 0)
        return out.reshape(-1)

    def suggest(self, hand, last_move, played_by, counts, last_move_dict, action_seq,
                bomb_num, role, landlord_side, bottom_cards=None):
        """返回 (选中的牌 list 或 None=过牌, 说明文字)。

        bottom_cards：已识别的三张地主底牌。农民位置把它填进"别人手牌"特征位
        （模型已重训学会用：这 3 张已知在地主手里）；地主位置该位置零（底牌在我自己手里）。
        """
        if not self.available:
            return None, "神经网络模型还没导出（先运行 ai_train/export_weights.py）"
        hand = list(hand)
        if not hand:
            return None, ""
        landlord = 0 if role == "landlord" else (2 if landlord_side == "left" else 1)
        pos = "landlord" if landlord == 0 else ("landlord_up" if (landlord + 2) % 3 == 0 else "landlord_down")
        m = self.models[pos]

        free = not last_move
        moves = list(gen_moves(tuple(sorted(hand))))
        if not free:
            lm = parse_combo(last_move)
            moves = [mv for mv in moves if _beats(mv, lm)]
            cands = [list(mv.cards) for mv in moves] + [[]]
        else:
            cands = [list(mv.cards) for mv in moves]
        if not cands:
            return None, ""
        if len(cands) == 1:
            return (cands[0] if cands[0] else None), ""

        # 拼特征：农民把已知地主底牌填进"别人手牌"位（模型已微调学会用），地主位置零
        my_hand = cards2array(to_dz(hand))
        other = np.zeros(54, dtype=np.float32)
        if pos != "landlord" and bottom_cards:
            other = cards2array(to_dz(bottom_cards))
        last = cards2array(to_dz(last_move)) if last_move else np.zeros(54, dtype=np.float32)
        n = len(cands)
        if pos == "landlord":
            up, down = (landlord + 2) % 3, (landlord + 1) % 3
            base = np.concatenate([
                my_hand, other, last,
                cards2array(to_dz(played_by[up])), cards2array(to_dz(played_by[down])),
                one_hot(counts[up], 17), one_hot(counts[down], 17),
                bomb_one_hot(bomb_num)]).astype(np.float32)
        else:
            mate = (landlord + 1) % 3 if pos == "landlord_up" else (landlord + 2) % 3
            base = np.concatenate([
                my_hand, other,
                cards2array(to_dz(played_by[landlord])), cards2array(to_dz(played_by[mate])),
                last,
                cards2array(to_dz(last_move_dict.get(landlord, []))),
                cards2array(to_dz(last_move_dict.get(mate, []))),
                one_hot(counts[landlord], 20), one_hot(counts[mate], 17),
                bomb_one_hot(bomb_num)]).astype(np.float32)
        acts = np.stack([cards2array(to_dz(a)) for a in cands]).astype(np.float32)
        x = np.concatenate([np.tile(base[None, :], (n, 1)), acts], axis=1)
        z = np.repeat(build_z(action_seq)[None, :, :], n, axis=0)
        vals = self._forward(m, z, x)
        best = int(np.argmax(vals))
        chosen = cands[best]
        return (chosen if chosen else None), ""


def _beats(a, b):
    from cards import beats
    return beats(a, b)
