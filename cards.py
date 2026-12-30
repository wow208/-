# -*- coding: utf-8 -*-
"""斗地主（燕云十六声「斗财主」）牌型核心。

牌用整数表示：
    3~10  -> 3~10
    J(百) -> 11, Q(千) -> 12, K(万) -> 13, A -> 14, 2 -> 15
    小王  -> 16（游戏内「白财」）
    大王  -> 17（游戏内「黑财」）

本文件负责：牌型识别、大小比较、一手牌所有合法出牌组合的生成。
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations

SMALL_JOKER = 16
BIG_JOKER = 17

# 牌面显示名（可被 config.json 中的 labels 覆盖）
LABELS = {
    3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10",
    11: "J", 12: "Q", 13: "K", 14: "A", 15: "2",
    16: "小王", 17: "大王",
}

TYPE_NAMES = {
    "single": "单张",
    "pair": "对子",
    "triple": "三张",
    "triple_single": "三带一",
    "triple_pair": "三带二",
    "straight": "顺子",
    "pair_straight": "连对",
    "airplane": "飞机",
    "airplane_single": "飞机带单",
    "airplane_pair": "飞机带对",
    "four_two_single": "四带二",
    "four_two_pair": "四带两对",
    "bomb": "炸弹",
    "rocket": "王炸",
}


class Combo:
    """一个合法牌型。"""

    __slots__ = ("ctype", "cards", "rank", "length")

    def __init__(self, ctype, cards, rank):
        self.ctype = ctype
        self.cards = tuple(sorted(cards))
        self.rank = rank
        self.length = len(self.cards)

    def __repr__(self):
        return f"Combo({self.ctype}, {self.cards}, rank={self.rank})"

    def text(self, labels=None):
        labels = labels or LABELS
        name = TYPE_NAMES.get(self.ctype, self.ctype)
        return f"{name} " + " ".join(labels[c] for c in self.cards)


def _consecutive(values):
    return values[-1] - values[0] == len(values) - 1


def _airplane_with_wings(cnt, k, wings):
    """寻找 k 个连续三张 + 翼牌的组合。"""
    for start in range(3, 15 - k + 1):
        window = list(range(start, start + k))
        if not all(cnt.get(v, 0) >= 3 for v in window):
            continue
        base = [v for v in window for _ in range(3)]
        rest = Counter(cnt)
        for v in window:
            rest[v] -= 3
        rest_cards = [v for v, c in rest.items() if c > 0 for _ in range(c)]
        if wings == "single":
            if len(rest_cards) == k:
                return Combo("airplane_single", base + rest_cards, window[-1])
        else:
            if len(rest_cards) == 2 * k and all(c % 2 == 0 for c in rest.values()):
                return Combo("airplane_pair", base + rest_cards, window[-1])
    return None


def parse_combo(cards):
    """把一组牌解析成牌型；不合法返回 None。"""
    cards = sorted(cards)
    n = len(cards)
    if n == 0:
        return None
    cnt = Counter(cards)
    distinct = sorted(cnt)
    counts = sorted(cnt.values())

    if n == 2 and cnt.get(SMALL_JOKER) and cnt.get(BIG_JOKER):
        return Combo("rocket", cards, BIG_JOKER)

    if len(cnt) == 1:
        v = distinct[0]
        if n == 1:
            return Combo("single", cards, v)
        if n == 2:
            return Combo("pair", cards, v)
        if n == 3:
            return Combo("triple", cards, v)
        if n == 4:
            return Combo("bomb", cards, v)
        return None

    if n == 4 and counts == [1, 3]:
        t = max(distinct, key=lambda v: cnt[v])
        return Combo("triple_single", cards, t)

    if n == 5 and counts == [2, 3]:
        t = max(distinct, key=lambda v: cnt[v])
        return Combo("triple_pair", cards, t)

    if n >= 5 and all(c == 1 for c in cnt.values()) and _consecutive(distinct) and distinct[-1] <= 14:
        return Combo("straight", cards, distinct[-1])

    if n >= 6 and len(distinct) >= 3 and all(c == 2 for c in cnt.values()) and _consecutive(distinct) and distinct[-1] <= 14:
        return Combo("pair_straight", cards, distinct[-1])

    if n >= 6 and len(distinct) >= 2 and all(c == 3 for c in cnt.values()) and _consecutive(distinct) and distinct[-1] <= 14:
        return Combo("airplane", cards, distinct[-1])

    if n >= 8 and n % 4 == 0:
        combo = _airplane_with_wings(cnt, n // 4, "single")
        if combo:
            return combo

    if n >= 10 and n % 5 == 0:
        combo = _airplane_with_wings(cnt, n // 5, "pair")
        if combo:
            return combo

    if n == 6 and counts[-1] == 4:
        b = max(distinct, key=lambda v: cnt[v])
        return Combo("four_two_single", cards, b)

    if n == 8 and counts[-1] == 4:
        b = max(distinct, key=lambda v: cnt[v])
        rest = Counter(v for v in cards if v != b)
        if sum(rest.values()) == 4 and all(c % 2 == 0 for c in rest.values()):
            return Combo("four_two_pair", cards, b)

    return None


def beats(a, b):
    """a 是否能压过 b。"""
    if a.ctype == "rocket":
        return True
    if b.ctype == "rocket":
        return False
    if a.ctype == "bomb" and b.ctype != "bomb":
        return True
    if b.ctype == "bomb" and a.ctype != "bomb":
        return False
    if a.ctype != b.ctype or a.length != b.length:
        return False
    return a.rank > b.rank


def gen_moves(hand):
    """生成一手牌所有合法出牌组合，返回 tuple[Combo]。"""
    return _gen_moves_cached(tuple(sorted(hand)))


@lru_cache(maxsize=8192)
def _gen_moves_cached(hand):
    hand = tuple(sorted(hand))
    cnt = Counter(hand)
    distinct = sorted(cnt)
    moves = {}

    def add(ctype, cards, rank):
        combo = Combo(ctype, cards, rank)
        moves[(combo.ctype, combo.cards)] = combo

    for v in distinct:
        add("single", [v], v)
        if cnt[v] >= 2:
            add("pair", [v, v], v)
        if cnt[v] >= 3:
            add("triple", [v, v, v], v)
        if cnt[v] == 4:
            add("bomb", [v, v, v, v], v)

    if cnt.get(SMALL_JOKER) and cnt.get(BIG_JOKER):
        add("rocket", [SMALL_JOKER, BIG_JOKER], BIG_JOKER)

    triples = [v for v in distinct if cnt[v] >= 3]
    pairs = [v for v in distinct if cnt[v] >= 2]
    for t in triples:
        for s in distinct:
            if s != t:
                add("triple_single", [t, t, t, s], t)
        for p in pairs:
            if p != t:
                add("triple_pair", [t, t, t, p, p], t)

    # 顺子
    for length in range(5, 13):
        for start in range(3, 15 - length + 1):
            window = list(range(start, start + length))
            if all(cnt.get(v, 0) >= 1 for v in window):
                add("straight", window, window[-1])

    # 连对
    for length in range(3, 11):
        for start in range(3, 15 - length + 1):
            window = list(range(start, start + length))
            if all(cnt.get(v, 0) >= 2 for v in window):
                add("pair_straight", [v for v in window for _ in range(2)], window[-1])

    # 飞机（不带翼）
    for k in range(2, 7):
        for start in range(3, 15 - k + 1):
            window = list(range(start, start + k))
            if all(cnt.get(v, 0) >= 3 for v in window):
                add("airplane", [v for v in window for _ in range(3)], window[-1])

    # 飞机带单 / 带对
    for k in range(2, 7):
        for start in range(3, 15 - k + 1):
            window = list(range(start, start + k))
            if not all(cnt.get(v, 0) >= 3 for v in window):
                continue
            base = [v for v in window for _ in range(3)]
            rest = Counter(cnt)
            for v in window:
                rest[v] -= 3
            rest_cards = sorted(v for v, c in rest.items() if c > 0 for _ in range(c))

            if len(rest_cards) >= k:
                for wing in combinations(rest_cards, k):
                    add("airplane_single", base + list(wing), window[-1])

            if len(rest_cards) >= 2 * k:
                units = []
                for v, c in rest.items():
                    if c >= 2:
                        units.extend([v] * (c // 2))
                if len(units) >= k:
                    for wing in combinations(sorted(units), k):
                        add("airplane_pair", base + [v for v in wing for _ in range(2)], window[-1])

    # 四带二 / 四带两对
    for b in [v for v in distinct if cnt[v] == 4]:
        rest_cards = sorted(v for v in hand if v != b)
        if len(rest_cards) >= 2:
            for wing in combinations(rest_cards, 2):
                add("four_two_single", [b] * 4 + list(wing), b)
        rest_cnt = Counter(rest_cards)
        units = []
        for v, c in rest_cnt.items():
            if c >= 2:
                units.extend([v] * (c // 2))
        if len(units) >= 2:
            for wing in combinations(sorted(units), 2):
                add("four_two_pair", [b] * 4 + [v for v in wing for _ in range(2)], b)

    return tuple(moves.values())
