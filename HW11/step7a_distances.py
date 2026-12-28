from eval_utils import TESTS
from retrievers import vector_search

for t in TESTS:
    best_id, best_dist = vector_search(t["question"], k=1)[0]
    print(f"{t['id']} ({t['type']}): найкраща відстань = {best_dist:.3f}")
