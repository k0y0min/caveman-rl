"""Stage 5: Live split-screen racing UI (Stock Qwen3-1.7B vs Caveman-RL-AWQ)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import threading
import time

from openai import OpenAI
import streamlit as st

BASE_URL = os.environ.get("CAVEMAN_BASE_URL", "http://127.0.0.1:8001/v1")
AWQ_URL = os.environ.get("CAVEMAN_AWQ_URL", "http://127.0.0.1:8002/v1")
BASE_MODEL = os.environ.get("CAVEMAN_BASE_MODEL", "Qwen/Qwen3-1.7B")
AWQ_MODEL = os.environ.get(
    "CAVEMAN_AWQ_MODEL",
    str(Path(__file__).resolve().parent / "checkpoints" / "caveman-rl-awq"),
)

st.set_page_config(page_title="Caveman-RL Live Race", layout="wide")
st.title("Caveman-RL: Token-Efficient Reasoning Race")
st.caption("Stock Qwen3-1.7B (port 8001) vs. Caveman-RL W4A16-AWQ (port 8002)")

sample_q = (
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
    "and bakes muffins for her friends every day with four. She sells the remainder "
    "at the farmers' market daily for $2 per fresh duck egg. How much in dollars "
    "does she make every day at the farmers' market?"
)

prompt = st.text_area("Prompt", value=sample_q, height=110)
max_tokens = st.slider("Max tokens", min_value=128, max_value=2048, value=1024, step=64)
run_btn = st.button("Race Both Models", type="primary")


def _stream_worker(tag: str, url: str, model_name: str, user_prompt: str, max_toks: int, out_q: queue.Queue) -> None:
    try:
        client = OpenAI(base_url=url, api_key="EMPTY")
        t0 = time.perf_counter()
        ttft = None
        usage_tokens = 0
        chunk_count = 0
        stream = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0.0,
            max_tokens=max_toks,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None) or getattr(delta, "reasoning_content", None)
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunk_count += 1
                    out_q.put((tag, "delta", piece))
            if chunk.usage and chunk.usage.completion_tokens:
                usage_tokens = chunk.usage.completion_tokens
        wall = time.perf_counter() - t0
        tokens = usage_tokens or chunk_count
        ttft_ms = (ttft if ttft is not None else wall) * 1000.0
        out_q.put((tag, "done", {"ttft_ms": ttft_ms, "tokens": tokens, "tps": tokens / max(1e-6, wall), "wall_s": wall}))
    except Exception as exc:
        out_q.put((tag, "error", str(exc)))


if run_btn and prompt.strip():
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stock Qwen/Qwen3-1.7B (BF16)")
        base_stats, base_box = st.empty(), st.empty()
    with col2:
        st.subheader("Caveman-RL (GRPO + W4A16 AWQ)")
        awq_stats, awq_box = st.empty(), st.empty()

    q: queue.Queue = queue.Queue()
    t1 = threading.Thread(target=_stream_worker, args=("base", BASE_URL, BASE_MODEL, prompt.strip(), max_tokens, q), daemon=True)
    t2 = threading.Thread(target=_stream_worker, args=("awq", AWQ_URL, AWQ_MODEL, prompt.strip(), max_tokens, q), daemon=True)
    t1.start()
    t2.start()

    buffers = {"base": [], "awq": []}
    boxes = {"base": base_box, "awq": awq_box}
    stat_boxes = {"base": base_stats, "awq": awq_stats}
    finished: dict[str, dict] = {}

    while len(finished) < 2:
        tag, kind, payload = q.get()
        if kind == "delta":
            buffers[tag].append(payload)
            boxes[tag].markdown("".join(buffers[tag]))
        elif kind == "done":
            finished[tag] = payload
            stat_boxes[tag].markdown(
                f"**TTFT:** {payload['ttft_ms']:.1f} ms | **Tokens:** {payload['tokens']} | "
                f"**Throughput:** {payload['tps']:.1f} tok/s | **Wall:** {payload['wall_s']:.2f} s"
            )
        elif kind == "error":
            finished[tag] = {"tokens": 0, "wall_s": 0.0}
            boxes[tag].error(payload)

    if finished["base"].get("tokens", 0) > 0 and finished["awq"].get("tokens", 0) > 0:
        saved_pct = 100.0 * (finished["base"]["tokens"] - finished["awq"]["tokens"]) / finished["base"]["tokens"]
        speedup = finished["base"]["wall_s"] / max(1e-6, finished["awq"]["wall_s"])
        st.success(f"Tokens Saved: **{saved_pct:.1f}%** | End-to-End Speedup: **{speedup:.2f}x**")

results_dir = Path(__file__).resolve().parent / "results"
if list(results_dir.glob("eval_*.json")):
    with st.expander("Saved GSM8K Evaluation JSONs"):
        for p in sorted(results_dir.glob("eval_*.json")):
            st.markdown(f"**{p.name}**")
            st.json(json.loads(p.read_text()))
