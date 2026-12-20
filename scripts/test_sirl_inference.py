#!/usr/bin/env python3
"""Smoke test for SIRL-Gurobi inference via OpenAI-compatible vLLM endpoint."""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def extract_python_code(text: str) -> str | None:
    m = re.search(r"<python>(.*?)</python>", text, flags=re.DOTALL)
    block = m.group(1) if m else text
    fence = re.search(r"```(?:python)?\s*(.*?)```", block, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return block.strip() if m else None


def call_chat_completion(base_url: str, model: str, messages: list, sampling: dict, seed: int = 42):
    payload = {
        "model": model,
        "messages": messages,
        "seed": seed,
        **sampling,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    elapsed = time.time() - t0
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return content, usage, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8900")
    parser.add_argument("--prompt-config", default="/root/autodl-tmp/weakness_rsi/configs/prompts/sirl_base_inference.json")
    parser.add_argument("--probe-file", default="/root/autodl-tmp/weakness_rsi/data/probe/questions.jsonl")
    parser.add_argument("--question-id", type=int, default=3)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--exec-code", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.prompt_config).read_text(encoding="utf-8"))
    model_name = cfg["model"]["served_model_name"]
    sampling = cfg["greedy_sampling"] if args.greedy else cfg["sampling"]

    record = None
    with open(args.probe_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] == args.question_id:
                record = row
                break
    if record is None:
        raise ValueError(f"Question id {args.question_id} not found in {args.probe_file}")

    messages = [
        {"role": "system", "content": cfg["system"]},
        {"role": "user", "content": cfg["user"].format(question=record["question"])},
    ]

    print(f"[INFO] Sending probe question id={record['id']} (ref answer={record['answer']}) to {args.base_url} ({model_name})...")
    content, usage, elapsed = call_chat_completion(args.base_url, model_name, messages, sampling)
    print(f"[INFO] Completed in {elapsed:.2f}s | usage={usage}")
    has_think = "<think>" in content and "</think>" in content
    has_model = "<model>" in content and "</model>" in content
    has_python = "<python>" in content and "</python>" in content
    print(f"[INFO] Tags present: think={has_think}, model={has_model}, python={has_python}")

    code = extract_python_code(content)
    if code:
        print(f"[INFO] Extracted Python code ({len(code)} chars).")
        if args.exec_code:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(code)
                tmp_path = tmp.name
            print(f"[INFO] Executing extracted Gurobi code ({tmp_path})...")
            proc = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=60)
            print(f"[INFO] Return code: {proc.returncode}")
            if proc.stdout:
                print("--- STDOUT (last 15 lines) ---")
                print("\n".join(proc.stdout.strip().splitlines()[-15:]))
            if proc.stderr:
                print("--- STDERR (last 10 lines) ---")
                print("\n".join(proc.stderr.strip().splitlines()[-10:]))
    else:
        print("[WARN] Could not extract <python> code block.")
        print(content[:600])


if __name__ == "__main__":
    main()
