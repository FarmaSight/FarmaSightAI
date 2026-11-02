"""Apriori (Agrawal & Srikant, 1994) untuk aturan 'jika A muncul, periksa stok B'.
Implementasi level-wise murni Python; cukup untuk puluhan ribu transaksi resep dengan puluhan obat."""
from __future__ import annotations
from collections import Counter
from itertools import combinations
from .schemas import AssociationResponse, Rule

NOTE = ("Aturan asosiasi hanya membantu pemeriksaan stok obat pendamping. "
        "Bukan rekomendasi terapi; keputusan farmasi dan indikasi klinis tidak ditentukan modul ini.")


def frequent_itemsets(transactions: list[frozenset], min_support: float, max_size: int) -> dict[frozenset, int]:
    n = len(transactions)
    min_count = max(1, int(-(-min_support * n // 1)))  # ceil
    counts = Counter(i for t in transactions for i in t)
    current = {frozenset([i]): c for i, c in counts.items() if c >= min_count}
    result = dict(current)
    size = 2
    while current and size <= max_size:
        items = sorted({i for s in current for i in s})
        prev = set(current)
        cands = set()
        for s in prev:
            for i in items:
                if i in s:
                    continue
                c = s | {i}
                if len(c) == size and all(frozenset(sub) in prev for sub in combinations(c, size - 1)):
                    cands.add(c)
        cc = Counter()
        for t in transactions:
            if len(t) >= size:
                for c in cands:
                    if c <= t:
                        cc[c] += 1
        current = {c: k for c, k in cc.items() if k >= min_count}
        result.update(current)
        size += 1
    return result


def mine_rules(transactions: list[list[str]], min_support=0.05, min_confidence=0.4,
               max_itemset_size=3, max_rules=50, names: dict[str, str] | None = None) -> AssociationResponse:
    names = names or {}
    label = lambda i: names.get(i, i)
    tx = [frozenset(t) for t in transactions if t]
    n = len(tx)
    if n == 0:
        return AssociationResponse(n_transactions=0, rules=[], note=NOTE)
    freq = frequent_itemsets(tx, min_support, max_itemset_size)
    rules: list[Rule] = []
    for itemset, cnt in freq.items():
        if len(itemset) < 2:
            continue
        for cons in itemset:
            ante = itemset - {cons}
            conf = cnt / freq[ante]
            if conf < min_confidence:
                continue
            lift = conf / (freq[frozenset([cons])] / n)
            a_txt = " + ".join(label(i) for i in sorted(ante))
            rules.append(Rule(
                antecedent=sorted(ante), consequent=cons, support=round(cnt / n, 4),
                confidence=round(conf, 4), lift=round(lift, 3), count=cnt,
                text=f"Jika {a_txt} muncul, periksa stok {label(cons)}"))
    rules.sort(key=lambda r: (-r.confidence, -r.support, r.consequent))
    return AssociationResponse(n_transactions=n, rules=rules[:max_rules], note=NOTE)
