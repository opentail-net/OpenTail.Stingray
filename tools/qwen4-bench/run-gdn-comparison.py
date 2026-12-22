"""Run owned CPU server processes sequentially for the concurrent HTTP benchmark."""
import argparse
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stingray", required=True, type=pathlib.Path)
    parser.add_argument("--llama", required=True, type=pathlib.Path)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--ab", action="store_true", help="Alternate GDN sharing off/on before llama.cpp")
    parser.add_argument("--moe-ab", action="store_true", help="Alternate shared GDN with and without batched MoE")
    parser.add_argument("--speculative", action="store_true", help="Compare automatic Stingray drafting with tuned llama.cpp speculation")
    parser.add_argument("--blocks-ab", action="store_true", help="Alternate one shared block for all requests with the earlier per-request form")
    parser.add_argument("--skip-llama", action="store_true")
    parser.add_argument("--tokens", type=int, default=64, help="Tokens written per request")
    parser.add_argument("--rounds", type=int, help="Rounds per server (default 2 for alternated variants, else 3)")
    args = parser.parse_args()
    for path in (args.stingray, args.llama, args.model):
        if not path.is_file():
            raise FileNotFoundError(path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    base = os.environ.copy()
    base.update(STINGRAY_MODEL=str(args.model.resolve()), STINGRAY_CPU_THREADS="12",
                STINGRAY_MAX_BATCH="4", STINGRAY_N_GPU_LAYERS="0", STINGRAY_Q4E_MTP_AUTO="0",
                Kestrel__Endpoints__Http__Url=url)
    commands = [("stingray", [str(args.stingray.resolve())], base, args.stingray.resolve().parent),
                ("llama", [str(args.llama.resolve()), "-m", str(args.model.resolve()), "-ngl", "0",
                           "-t", "12", "-tb", "12", "-np", "4", "-c", "8192", "--spec-type", "none"],
                 os.environ.copy(), args.llama.resolve().parent)]
    # llama needs the same selected port as the HTTP driver.
    commands[1][1].extend(["--host", "127.0.0.1", "--port", str(port)])
    if args.speculative:
        base["STINGRAY_Q4E_MTP_AUTO"] = "1"
        commands[1][1][commands[1][1].index("--spec-type") + 1] = "ngram-simple,draft-mtp"
        commands[1][1].extend(["--spec-draft-n-max", "1"])
    if args.ab + args.moe_ab + args.blocks_ab > 1:
        parser.error("Choose one of --ab, --moe-ab and --blocks-ab")
    if args.ab or args.moe_ab or args.blocks_ab:
        name, cmd, env, cwd = commands[0]
        variants = []
        choices = (("separate-a", "2"), ("blocks-a", ""), ("blocks-b", ""), ("separate-b", "2")) if args.blocks_ab else ((("gdn-only-a", "1"), ("gdn-moe-a", "2"), ("gdn-moe-b", "2"), ("gdn-only-b", "1"))
                   if args.moe_ab else (("head-only-a", "0"), ("shared-gdn-a", "1"),
                                        ("shared-gdn-b", "1"), ("head-only-b", "0")))
        for label, enabled in choices:
            variants.append((label, cmd, dict(env, STINGRAY_Q4E_SHARE_GDN=enabled), cwd))
        commands = variants + commands[1:]
    if args.skip_llama:
        commands = commands[:-1]
    with tempfile.TemporaryDirectory(prefix="qwen4-compare-") as tmp:
        for name, cmd, env, cwd in commands:
            log_path = pathlib.Path(tmp) / (name + ".log")
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                try:
                    for _ in range(240):
                        if proc.poll() is not None:
                            raise RuntimeError(f"{name} exited with {proc.returncode}")
                        try:
                            with urllib.request.urlopen(url + "/v1/models", timeout=2):
                                break
                        except OSError:
                            time.sleep(1)
                    else:
                        raise TimeoutError(f"{name} startup timed out")
                    print(name, flush=True)
                    subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("compare-concurrent.py")), url,
                                    "--tokens", str(args.tokens), "--rounds",
                                    str(args.rounds or (2 if (args.ab or args.moe_ab or args.blocks_ab) and name != "llama" else 3))], check=True)
                except Exception:
                    log.flush()
                    print(log_path.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
                    raise
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()


if __name__ == "__main__":
    main()
