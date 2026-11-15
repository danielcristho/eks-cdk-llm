import argparse
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset

SYSTEM_PROMPT = "Write a SQLite query that answers the question, using the tables above it. Reply with the SQL only."


def normalize(sql: str) -> str:
    sql = re.sub(r"```(?:sql)?", "", sql)
    return re.sub(r"\s+", " ", sql).strip().rstrip(";").strip().lower().replace('"', "'")


def ask(url: str, row: dict) -> str:
    body = json.dumps({
        "model": "qwen-lora",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{row['context']}\n\n{row['question']}"},
        ],
        "max_tokens": 128,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.getenv("VLLM_URL", "http://localhost:8000"))
    p.add_argument("--num-test", type=int, default=200)
    a = p.parse_args()

    rows = load_dataset("b-mc2/sql-create-context", split="train").shuffle(seed=42).select(range(a.num_test))
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda r: ask(a.url, r), rows))

    hits = [normalize(ans) == normalize(r["answer"]) for ans, r in zip(answers, rows)]
    print(f"exact match: {sum(hits)}/{len(rows)} ({sum(hits) / len(rows):.1%})\n")
    for r, ans, ok in list(zip(rows, answers, hits))[:5]:
        print(f"{'OK  ' if ok else 'MISS'} {r['question']}\n     expected: {r['answer']}\n     got:      {ans.strip()}\n")


if __name__ == "__main__":
    main()
