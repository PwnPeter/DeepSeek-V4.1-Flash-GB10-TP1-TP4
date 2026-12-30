#!/usr/bin/env python3
"""Fixed-prompt, zero-noise live benchmark & EXACT_512 verifier for DeepSeek V4.1 Flash."""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import statistics
import struct
import time
import urllib.request
import zlib

MODEL = "deepseek-v4.1-flash"


def post_json(base_url, path, payload, timeout=600):
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def make_red_blue_png_b64():
    w, h = 64, 64
    raw = bytearray()
    for _y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend((240, 20, 20) if x < w // 2 else (20, 60, 240))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def stream_chat(base_url, messages, max_tokens, temperature=0.0, seed=42, extra=None, timeout=600):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["top_p"] = 1.0
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first = None
    content = []
    reasoning = []
    usage = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if c:
                    if t_first is None:
                        t_first = time.monotonic()
                    content.append(c)
                if rc:
                    if t_first is None:
                        t_first = time.monotonic()
                    reasoning.append(rc)
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t_end - t0, 4),
        "pp_tps": round(pt / max(ttft, 1e-6), 1),
        "tg_tps": round(max(ct - 1, 1) / gen_s, 2),
        "finish_reason": finish,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
    }


def fixed_filler(tag, target_tokens):
    lines = []
    for i in range(max(1, target_tokens // 18)):
        lines.append(
            f"[{tag}:{i:05d}] Distributed inference telemetry record for node cluster latency bandwidth schedule verification."
        )
    return "\n".join(lines)


EXACT_PROMPTS = [
    (
        "code_py",
        "Write a complete Python implementation of a Red-Black Tree with insert, search, and in-order traversal. Output code only.",
    ),
    (
        "prose_tech",
        "Explain in detail how unified memory architectures differ from discrete PCIe GPUs for sparse MoE LLM inference across prefill, decode, and KV cache bandwidth.",
    ),
    (
        "math_step",
        "Solve the Pell equation x^2 - 3y^2 = 1 step by step and derive the first four positive integer solutions.",
    ),
    (
        "json_struct",
        "Generate a valid JSON schema describing an autonomous multi-node LLM inference cluster with topology, power telemetry, and failover policies.",
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare-exact", default="")
    ap.add_argument("--max-c", type=int, default=8)
    args = ap.parse_args()

    res = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # 1. Smoke: health, math, tools, vision, /generative_scoring
    with urllib.request.urlopen(args.base_url + "/health", timeout=15) as r:
        res["health_code"] = r.status

    m = stream_chat(
        args.base_url,
        [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        64,
        temperature=0.0,
        extra={"chat_template_kwargs": {"thinking": False}},
    )
    res["smoke_math"] = {
        "ok": "391" in (m["content"] + m["reasoning"]),
        "text": (m["content"] or m["reasoning"])[:80],
        "s": m["total_s"],
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    t0 = time.monotonic()
    tr = post_json(
        args.base_url,
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Check the weather in Lyon and Porto using the tool."}],
            "tools": tools,
            "max_tokens": 256,
            "temperature": 0.0,
        },
    )
    tcs = tr["choices"][0]["message"].get("tool_calls") or []
    res["smoke_tools"] = {"ok": len(tcs) >= 1, "count": len(tcs), "s": round(time.monotonic() - t0, 2)}

    try:
        t0 = time.monotonic()
        vr = post_json(
            args.base_url,
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What color is the left half and what color is the right half of this image?"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + make_red_blue_png_b64()}},
                        ],
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"thinking": False},
            },
            timeout=120,
        )
        msg = vr["choices"][0]["message"]
        vtxt = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or msg.get("reasoning") or "")
        res["smoke_vision"] = {
            "ok": ("red" in vtxt.lower() and "blue" in vtxt.lower()),
            "text": vtxt.strip()[:120],
            "s": round(time.monotonic() - t0, 2),
        }
    except Exception as e:
        res["smoke_vision"] = {"ok": False, "error": str(e)[:160]}

    print(
        f"[{args.label}] SMOKE:",
        json.dumps({k: res[k] for k in ("health_code", "smoke_math", "smoke_tools", "smoke_vision")}),
        flush=True,
    )

    # 2. EXACT_512 greedy parity gate (fixed prompts, temp=0)
    exact = {}
    ref = (
        json.load(open(args.compare_exact))["exact512"]
        if args.compare_exact and os.path.exists(args.compare_exact)
        else None
    )
    passed = 0
    for name, prompt in EXACT_PROMPTS:
        r = stream_chat(
            args.base_url,
            [{"role": "user", "content": prompt}],
            512,
            temperature=0.0,
            extra={"chat_template_kwargs": {"thinking": False}},
        )
        combined = r["reasoning"] + "\n---\n" + r["content"]
        sha = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]
        match = (ref is None) or (ref.get(name, {}).get("sha256") == sha)
        if match:
            passed += 1
        ct_val = r["completion_tokens"]
        tg_val = r["tg_tps"]
        exact[name] = {
            "ct": ct_val,
            "tg_tps": tg_val,
            "sha256": sha,
            "match": match,
            "text": combined[:400],
        }
        print(f"[{args.label}] EXACT_512 {name}: ct={ct_val} tg={tg_val} tok/s sha={sha} match={match}", flush=True)
    res["exact512"] = exact
    res["exact512_pass"] = f"{passed}/{len(EXACT_PROMPTS)}"

    # 3. Cold-cache PP (6.5K, 25.6K, 51.2K) with deterministic per-rep tags
    res["pp"] = {}
    for target in (6500, 25600, 51200):
        runs = []
        for rep in (1, 2):
            body = fixed_filler(f"DS41F_PP_{target}_R{rep}", target) + "\nReply with OK."
            r = stream_chat(
                args.base_url,
                [{"role": "user", "content": body}],
                4,
                temperature=0.0,
                extra={"chat_template_kwargs": {"thinking": False}},
            )
            pt_val, ttft_val, pp_val = r["prompt_tokens"], r["ttft_s"], r["pp_tps"]
            runs.append({"pt": pt_val, "ttft_s": ttft_val, "pp_tps": pp_val})
            print(f"[{args.label}] PP {target} rep {rep}/2: pt={pt_val} ttft={ttft_val}s -> {pp_val} tok/s", flush=True)
        res["pp"][str(target)] = {
            "median_pp_tps": round(statistics.median([x["pp_tps"] for x in runs]), 1),
            "runs": runs,
        }

    # 4. Sustained TG: C1 prose, C1 code, C4, C8 (fixed prompts)
    prose_p = "Write a comprehensive engineering essay explaining how RoCE v2 RDMA transport, CUDA Graphs, and sparse Mixture-of-Experts routing interact on a 4-node unified memory cluster."
    code_p = "Write a complete, production-ready Python asyncio distributed task scheduler with priority queues, exponential backoff retries, circuit breakers, structured JSON logging, and full unit tests."
    tg = {}
    for name, prompt in (("c1_prose", prose_p), ("c1_code", code_p)):
        runs = []
        for rep in (1, 2):
            r = stream_chat(
                args.base_url,
                [{"role": "user", "content": f"[Run {rep}] " + prompt}],
                1024,
                temperature=0.0,
                extra={"chat_template_kwargs": {"thinking": False}},
            )
            ct_val, tg_val = r["completion_tokens"], r["tg_tps"]
            runs.append({"ct": ct_val, "tg_tps": tg_val, "ttft_s": r["ttft_s"]})
            print(f"[{args.label}] TG {name} rep {rep}/2: ct={ct_val} tg={tg_val} tok/s", flush=True)
        tg[name] = {
            "median_tg_tps": round(statistics.median([x["tg_tps"] for x in runs]), 2),
            "runs": runs,
        }

    for conc in ([4, 8] if args.max_c >= 8 else [4]):
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(
                    stream_chat,
                    args.base_url,
                    [{"role": "user", "content": f"[Worker {i}] " + code_p}],
                    512,
                    0.0,
                    42,
                    {"chat_template_kwargs": {"thinking": False}},
                )
                for i in range(conc)
            ]
            outs = [f.result() for f in futs]
        wall = time.monotonic() - t0
        tot_ct = sum(x["completion_tokens"] for x in outs)
        dec_s = max(max(x["gen_s"] for x in outs), 1e-6)
        tg[f"c{conc}_code"] = {
            "total_ct": tot_ct,
            "wall_s": round(wall, 3),
            "agg_tps": round(tot_ct / wall, 2),
            "decode_agg_tps": round(tot_ct / dec_s, 2),
            "per_stream_tg": [x["tg_tps"] for x in outs],
        }
        print(
            f"[{args.label}] TG C{conc}: ct={tot_ct} wall={wall:.2f}s agg={tot_ct/wall:.2f} dec={tot_ct/dec_s:.2f} tok/s",
            flush=True,
        )
    res["tg"] = tg

    # 5. 100K C1 Needle
    needle = "ORION-74129-DS41F"
    half = fixed_filler("DS41F_100K_H1", 48000)
    tail = fixed_filler("DS41F_100K_H2", 48000)
    p100 = f"{half}\nCRITICAL AUDIT TOKEN: {needle}\n{tail}\nState the exact CRITICAL AUDIT TOKEN and then write a technical summary of 500 words."
    r100 = stream_chat(
        args.base_url,
        [{"role": "user", "content": p100}],
        512,
        temperature=0.0,
        extra={"chat_template_kwargs": {"thinking": False}},
        timeout=900,
    )
    res["c1_100k"] = {
        "pt": r100["prompt_tokens"],
        "ct": r100["completion_tokens"],
        "ttft_s": r100["ttft_s"],
        "pp_100k_tps": r100["pp_tps"],
        "tg_100k_tps": r100["tg_tps"],
        "needle_ok": needle in (r100["content"] + r100["reasoning"]),
    }
    print(
        f"[{args.label}] 100K C1: pt={r100['prompt_tokens']} pp={r100['pp_tps']} tg={r100['tg_tps']} needle={res['c1_100k']['needle_ok']}",
        flush=True,
    )

    # 6. 100K C4 concurrent needles
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = []
        needles = []
        for idx in range(4):
            nd = f"VEGA-{81000 + idx * 111}-S{idx}"
            needles.append(nd)
            h1 = fixed_filler(f"DS41F_100KC4_S{idx}_A", 48000)
            h2 = fixed_filler(f"DS41F_100KC4_S{idx}_B", 48000)
            pr = f"{h1}\nSECRET KEY: {nd}\n{h2}\nRepeat the exact SECRET KEY first, then write a 400-word architecture note."
            futs.append(
                ex.submit(
                    stream_chat,
                    args.base_url,
                    [{"role": "user", "content": pr}],
                    512,
                    0.0,
                    42,
                    {"chat_template_kwargs": {"thinking": False}},
                    900,
                )
            )
        outs = [f.result() for f in futs]
    wall = time.monotonic() - t0
    ok_n = sum(1 for nd, o in zip(needles, outs) if nd in (o["content"] + o["reasoning"]))
    tot_pt = sum(o["prompt_tokens"] for o in outs)
    tot_ct = sum(o["completion_tokens"] for o in outs)
    max_ttft = max(o["ttft_s"] for o in outs)
    dec_wall = max(wall - max_ttft, 1e-6)
    res["c4_100k"] = {
        "total_pt": tot_pt,
        "total_ct": tot_ct,
        "wall_s": round(wall, 3),
        "max_ttft_s": round(max_ttft, 3),
        "pp_agg_tps": round(tot_pt / max(max_ttft, 1e-6), 1),
        "tg_c4_agg_tps": round(tot_ct / dec_wall, 2),
        "sum_per_stream_tg_tps": round(sum(o["tg_tps"] for o in outs), 2),
        "needles_ok": f"{ok_n}/4",
    }
    print(
        f"[{args.label}] 100K C4: pp={res['c4_100k']['pp_agg_tps']} tg_agg={res['c4_100k']['tg_c4_agg_tps']} sum={res['c4_100k']['sum_per_stream_tg_tps']} needles={ok_n}/4",
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{args.label}] SAVED -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
