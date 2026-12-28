import time
from retrievers import hybrid_search, rerank
from eval_utils import evaluate


def hybrid_plus_rerank(question):
    candidates = hybrid_search(question, k=10)
    time.sleep(3)
    return rerank(question, candidates, top=3)


evaluate("Гібрид + реранкер (Gemini)", hybrid_plus_rerank)
