"""Measure two simultaneous OpenAI-compatible chat requests against one running server."""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import statistics
import threading
import time
import urllib.request


def request(url, prompt, limit, barrier=None):
    body = json.dumps({"model": "q", "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": limit, "reasoning_effort": "none",
                       "chat_template_kwargs": {"reasoning_effort": "off"}}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    if barrier:
        barrier.wait()
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - start
    text = result["choices"][0]["message"]["content"] or ""
    return {"seconds": round(elapsed, 3), "prompt": result["usage"]["prompt_tokens"],
            "written": result["usage"]["completion_tokens"],
            "sha256": hashlib.sha256(text.encode()).hexdigest()[:12]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    root = pathlib.Path(__file__).parent / "prompts"
    prompts = [(root / name).read_text(encoding="utf-8-sig") for name in ("code.txt", "prose.txt")]
    request(args.url, "Write three sentences about rivers.", 16)
    rounds = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(args.rounds):
            barrier = threading.Barrier(2)
            start = time.perf_counter()
            tasks = [pool.submit(request, args.url, f"[round {i}]\n" + p, args.tokens, barrier) for p in prompts]
            results = [task.result() for task in tasks]
            rounds.append({"round": i, "wall_seconds": round(time.perf_counter() - start, 3), "requests": results})
            print(json.dumps(rounds[-1]), flush=True)
    print(json.dumps({"median_wall_seconds": statistics.median(r["wall_seconds"] for r in rounds)}))


if __name__ == "__main__":
    main()
