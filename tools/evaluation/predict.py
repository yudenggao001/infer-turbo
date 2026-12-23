"""Full GSM8K or LongBench v1 inference. Keep client data outside version control."""

import hashlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tokenizers import Tokenizer

from qwen_engine.bench import request


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


begin = "<|im_start|>user\n"
end = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
suffix = '\nSolve this problem step by step. End your response with "#### <number>" containing only the final numeric answer.'


def rows(mode, tok):
    if mode == "gsm":
        tests = [json.loads(s) for s in Path("test.jsonl").read_bytes().splitlines()]
        require(len(tests) == 1319, "Unexpected GSM8K count")
        if os.getenv("FROZEN"):
            frozen = [json.loads(s) for s in Path(os.environ["FROZEN"]).read_bytes().splitlines()]
            require(len(frozen) == 64, "Expected S3 subset")
            for r in frozen:
                q = tests[r["source_index"]]["question"]
                require(
                    r["question"] == q
                    and r["prompt"]
                    == tok.encode(begin + q + suffix + end, add_special_tokens=False).ids
                    and r["max_tokens"] == 2048,
                    "S3 prompt mismatch",
                )
            print("matched 64")
        for i, r in enumerate(tests):
            yield "gsm8k", i, begin + r["question"] + suffix + end, 2048
    else:
        prompts = json.loads(Path("dataset2prompt.json").read_bytes())
        limits = json.loads(Path("dataset2maxlen.json").read_bytes())
        with zipfile.ZipFile("data.zip") as z:
            for task, limit in limits.items():
                for i, line in enumerate(z.open("data/" + task + ".jsonl")):
                    p = prompts[task].format(**json.loads(line))
                    if task not in ("trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"):
                        p = begin + p + end
                    yield task, i, p, limit


def run(tok, task, i, p, limit):
    ids = tok.encode(p, add_special_tokens=False).ids
    raw = len(ids)
    if raw > 75808 - limit:
        n = (75808 - limit) // 2
        ids = ids[:n] + ids[-n:]
    uid = task + ":" + str(i)
    res = request(
        os.getenv("URL", "http://127.0.0.1:8031"),
        os.getenv("SERVED_NAME", "qwen36"),
        {"id": uid, "prompt": ids, "max_tokens": limit, "ignore_eos": False},
    )
    out = res.pop("ids")
    res.update(
        text=tok.decode(out, skip_special_tokens=True),
        raw=raw,
        length=len(ids),
        out=len(out),
        limit=limit,
        sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),
    )
    return res


def main(mode):
    require(mode in ("lb", "gsm"), "Expected gsm or lb")
    tok = Tokenizer.from_file(os.getenv("TOKENIZER", "/model/tokenizer.json"))
    path = Path(mode + ".pred.jsonl")
    done = (
        [json.loads(line)["id"] for line in path.read_bytes().splitlines()] if path.exists() else []
    )
    require(len(done) == len(set(done)), "Duplicate IDs")
    done = set(done)
    t = time.time()
    errors = 0
    with (
        path.open("a", encoding="utf-8") as f,
        ThreadPoolExecutor(int(os.getenv("WORKERS", "8"))) as pool,
    ):
        jobs = {
            pool.submit(run, tok, *args): args[:2]
            for args in rows(mode, tok)
            if args[0] + ":" + str(args[1]) not in done
        }
        print("todo", len(jobs), "done", len(done))
        for j, future in enumerate(as_completed(jobs), 1):
            try:
                r = future.result()
            except Exception as e:
                print("ERROR", jobs[future], repr(e)[:200])
                errors += 1
                if errors > 16:
                    for job in jobs:
                        job.cancel()
                    raise
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if j % 25 == 0 or j < 3:
                print(j, r["id"], round(time.time() - t, 1), errors)
    print("finished", len(jobs), errors)
    sys.exit(bool(errors))


if __name__ == "__main__":
    main(sys.argv[1])
