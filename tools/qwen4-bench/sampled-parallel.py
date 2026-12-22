"""Sampled requests (fixed seeds) alone and in parallel, with and without drafting, on servers this script starts and stops.
With drafting on, a seed must give the same text alone and in parallel."""
import concurrent.futures, hashlib, json, os, pathlib, socket, subprocess, sys, time, urllib.request

exe, model = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
root = pathlib.Path(__file__).parent / "prompts"
prompts = [(root / n).read_text(encoding="utf-8-sig") for n in ("code.txt", "prose.txt")]


def ask(url, i, tag, limit=64):
    body = {"model": "q", "messages": [{"role": "user", "content": f"[{tag}]\n" + prompts[i]}], "temperature": 0.7, "top_p": 0.9,
            "seed": 11 + i, "max_tokens": limit, "chat_template_kwargs": {"reasoning_effort": "off"}, "reasoning_effort": "none"}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return d["usage"]["completion_tokens"], hashlib.sha256(d["choices"][0]["message"]["content"].encode()).hexdigest()[:12]


for label, auto in (("drafting", "1"), ("plain", "0")):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, STINGRAY_MODEL=str(model), STINGRAY_CPU_THREADS="12", STINGRAY_MAX_BATCH="4", STINGRAY_N_GPU_LAYERS="0",
               STINGRAY_Q4E_MTP_AUTO=auto, Kestrel__Endpoints__Http__Url=url)
    proc = subprocess.Popen([str(exe)], cwd=exe.parent, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        ask(url, 0, "warm", 16)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for r in range(2):
                t = time.perf_counter()
                out = list(pool.map(lambda i: ask(url, i, f"round {r}"), (0, 1)))
                print(label, "parallel", r, round(time.perf_counter() - t, 2), out, flush=True)
        if label == "drafting":
            print(label, "alone   ", 0, [ask(url, i, "round 0") for i in (0, 1)], flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
