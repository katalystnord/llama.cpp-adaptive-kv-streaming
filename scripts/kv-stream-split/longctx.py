#!/usr/bin/env python3
"""Long-context runs against a running llama-server: exact-length token prompts, greedy, one JSON line per run.

usage: [CACHE=1] [N_PREDICT=64] longctx.py PORT LABEL OUT.jsonl N [N ...]
CACHE=1 reuses the server's cached prompt (after a slot restore only the tail is computed).
Corpus: all .md files of the fork (sorted), tokenized once by the server and cached in runs/corpus-tokens.json.
"""
import json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "llama.cpp-adaptive-kv-streaming")
CACHE = os.path.join(HERE, "runs", "corpus-tokens.json")
TAIL = "\n\nQuestion: in one sentence, what is the text above about?\nAnswer:"


def post(port, path, body, timeout=7200):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def corpus_tokens(port):
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(REPO) if "/build" not in d and "/.git" not in d
                   for f in fs if f.endswith(".md"))
    text = "\n\n".join(open(f, errors="replace").read() for f in files)
    toks = post(port, "/tokenize", {"content": text})["tokens"]
    json.dump(toks, open(CACHE, "w"))
    return toks


def gpu():
    q = "memory.used,clocks.sm,power.draw,pcie.link.gen.current,temperature.gpu"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def main():
    port, label, out = sys.argv[1], sys.argv[2], sys.argv[3]
    lengths = [int(n) for n in sys.argv[4:]]
    toks = corpus_tokens(port)
    tail = post(port, "/tokenize", {"content": TAIL})["tokens"]
    for n in lengths:
        prompt = toks[: n - len(tail)] + tail
        t0 = time.time()
        rec = {"label": label, "prompt_tokens_requested": n, "start": time.strftime("%H:%M:%S")}
        try:
            d = post(port, "/completion", {"prompt": prompt, "n_predict": int(os.environ.get("N_PREDICT", 64)),
                                           "temperature": 0, "cache_prompt": bool(os.environ.get("CACHE"))})
            t = d["timings"]
            rec.update(prompt_n=t["prompt_n"], prefill_tps=round(t["prompt_per_second"], 2),
                       gen_n=t["predicted_n"], decode_tps=round(t["predicted_per_second"], 2),
                       text=d["content"])
        except Exception as e:
            rec["error"] = repr(e)
        rec["wall_s"] = round(time.time() - t0, 1)
        rec["gpu_after"] = gpu()
        print(json.dumps(rec), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if "error" in rec:
            break


if __name__ == "__main__":
    main()
