"""Score ranked fixtures or externally collected runs against explicit reference labels."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean
from time import perf_counter


def metrics(rankings, queries, k):
    rows = []
    for sample in queries:
        ranking = rankings[sample["id"]]
        ranked = list(dict.fromkeys(ranking["chunks"]))[:k]
        relevant = {chunk: grade for chunk, grade in sample["relevance"].items() if grade > 0}
        gains = [relevant.get(chunk, 0) for chunk in ranked]
        ideal = sorted(relevant.values(), reverse=True)[:k]
        dcg = lambda values: sum((2 ** value - 1) / math.log2(i + 2) for i, value in enumerate(values))
        hit = sum(value > 0 for value in gains)
        rows.append({"recall": hit / len(relevant), "precision": hit / k,
                     "mrr": next((1 / (i + 1) for i, value in enumerate(gains) if value), 0),
                     "ndcg": dcg(gains) / dcg(ideal),
                     **{name: ranking[name] for name in ("elapsed_ms", "rerank_ms") if name in ranking}})
    return {key: round(mean(row[key] for row in rows if key in row), 4) for key in
            sorted({name for row in rows for name in row})}


def tokens(stext):
    return re.findall(r'[a-z0-9]+(?:[.-][a-z0-9]+)*|[\u4e00-\u9fff]', stext.lower())


def control_vector(query, chunks, k):
    def cosine(left, right):
        return sum(count * right[term] for term, count in left.items()) / (
            math.sqrt(sum(x*x for x in left.values()) * sum(x*x for x in right.values())) or 1)
    left = Counter(tokens(query))
    scored = sorted(((cosine(left, Counter(tokens(chunk["text"]))), chunk["id"]) for chunk in chunks),
                    key=lambda value: (-value[0], value[1]))
    return [chunk_id for score, chunk_id in scored[:k] if score > 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--predictions", type=Path, help="JSON keyed by mode, then query ID")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.k < 1:
        parser.error("--k must be positive")
    if args.predictions:
        cases = json.loads(args.predictions.read_text(encoding="utf-8"))
    else:
        run = {}
        for sample in data["queries"]:
            start = perf_counter()
            ids = control_vector(sample["query"], data["chunks"], args.k)
            run[sample["id"]] = {"chunks": ids, "elapsed_ms": (perf_counter() - start) * 1000}
        cases = {"local_control_cosine": run}
    print(json.dumps({"k": args.k, "queries": len(data["queries"]),
                      "results": {mode: metrics(run, data["queries"], args.k) for mode, run in cases.items()}}, indent=2))


if __name__ == "__main__":
    main()
