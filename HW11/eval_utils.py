import json

TESTS = json.load(open("test_set.json", encoding="utf-8"))


def hit_and_rr(found_ids, expected_ids):
    for rank, doc_id in enumerate(found_ids, start=1):
        if doc_id in expected_ids:
            return 1, 1 / rank
    return 0, 0.0


def evaluate(name, search_fn, k=3):
    hits, rrs = [], []
    print(f"=== {name} ===")
    for t in TESTS:
        if not t["expected_ids"]:
            continue
        found = [doc_id for doc_id, _ in search_fn(t["question"])][:k]
        h, rr = hit_and_rr(found, t["expected_ids"])
        hits.append(h)
        rrs.append(rr)
        mark = "✅" if h else "❌"
        print(f"{mark} {t['id']} ({t['type']}): знайдено {found}, очікувано {t['expected_ids']}")
    hit_rate = sum(hits) / len(hits)
    mrr = sum(rrs) / len(rrs)
    print(f"\n{name}: Hit Rate@{k} = {hit_rate:.2f}   MRR = {mrr:.2f}\n")
    return hit_rate, mrr
