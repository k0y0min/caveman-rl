"""Generate Pareto and vLLM serving plots directly from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.data_prep import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
SERVING_DIR = RESULTS_DIR / "serving"


def plot_pareto() -> Path:
    """Plot Avg Total Tokens vs. GSM8K Pass@1 (full view + zoomed cluster)."""
    stages = [
        ("Base (BF16)", RESULTS_DIR / "eval_base.json", "#5B6C82", (10, 8)),
        ("SFT (BF16)", RESULTS_DIR / "eval_sft.json", "#3A86FF", (10, 6)),
        ("GRPO (BF16)", RESULTS_DIR / "eval_grpo.json", "#2A9D8F", (-150, 12)),
        ("GRPO (FP8)", RESULTS_DIR / "eval_fp8.json", "#D4A017", (12, 8)),
        ("GRPO (W4A16 AWQ)", RESULTS_DIR / "eval_awq.json", "#E76F51", (12, -16)),
    ]
    pts = []
    for label, path, color, offset in stages:
        if path.exists():
            d = json.loads(path.read_text())
            pts.append((label, d["avg_total_tokens"], d["pass_at_1"], color, d["peak_vram_gb"], offset))

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)

    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    ax_full.plot(xs, ys, linestyle="--", color="#B8C0CC", linewidth=1.2, zorder=1)
    for label, x, y, color, vram, _ in pts:
        ax_full.scatter([x], [y], s=130, color=color, edgecolors="#1F2933", linewidth=1.0, zorder=3)
    ax_full.annotate(
        f"Base (BF16)\n({pts[0][1]:.0f} tok, {pts[0][2]:.1f}%)",
        xy=(pts[0][1], pts[0][2]), xytext=(14, 8), textcoords="offset points", fontsize=8.5, fontweight="bold",
    )
    ax_full.annotate(
        "Caveman-RL Cluster\n(136–146 tok, 73.5–81.0%)",
        xy=(142, 77), xytext=(-155, -34), textcoords="offset points", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#E76F51", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#E76F51"),
    )
    ax_full.set_xscale("log")
    ax_full.invert_xaxis()
    ax_full.set_ylim(54, 85)
    ax_full.set_xlabel("Avg Completion Tokens (Log Scale, Right = Fewer Tokens)")
    ax_full.set_ylabel("GSM8K Pass@1 Accuracy (%)")
    ax_full.set_title("Full Compression Trajectory (11.5x–12.0x Fewer Tokens)")
    ax_full.grid(True, which="both", linestyle=":", alpha=0.5)

    for label, x, y, color, vram, offset in pts[1:]:
        ax_zoom.scatter([x], [y], s=150, color=color, edgecolors="#1F2933", linewidth=1.1, zorder=3)
        ax_zoom.annotate(
            f"{label}\n({x:.1f} tok | {y:.1f}% | {vram:.2f} GB)",
            xy=(x, y), xytext=offset, textcoords="offset points", fontsize=8.2, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8),
        )
    ax_zoom.invert_xaxis()
    ax_zoom.set_xlim(150, 132)
    ax_zoom.set_ylim(71.5, 83.2)
    ax_zoom.set_xlabel("Avg Completion Tokens (Zoomed)")
    ax_zoom.set_ylabel("GSM8K Pass@1 Accuracy (%)")
    ax_zoom.set_title("Caveman-RL Checkpoints: SFT vs. GRPO vs. FP8 vs. AWQ")
    ax_zoom.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    out = RESULTS_DIR / "pareto_tokens_vs_acc.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_serving_bench() -> Path:
    """Plot Workload A (Quantization scaling) & Workload B (Prefix Caching ON vs OFF)."""
    wa = json.loads((SERVING_DIR / "workload_a_summary.json").read_text())
    wb = json.loads((SERVING_DIR / "workload_b_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=160)

    tags = [
        ("base", "Base BF16", "#5B6C82"),
        ("grpo_bf16", "GRPO BF16", "#2A9D8F"),
        ("grpo_fp8", "GRPO FP8", "#D4A017"),
        ("grpo_awq", "GRPO AWQ", "#E76F51"),
    ]
    concs = [1, 8, 32]
    x_idx = [0, 1, 2]
    base_offsets = [(28, -22), (-36, 14), (-38, 12)]
    awq_offsets = [(24, 14), (0, 12), (-10, 12)]

    for tag, label, color in tags:
        rows = {r["concurrency"]: r for r in wa if r["tag"] == tag}
        if not rows:
            continue
        tps_vals = [rows[c]["output_throughput_tok_s"] for c in concs]
        e2e_vals = [rows[c]["mean_e2e_latency_s"] for c in concs]
        ax1.plot(x_idx, tps_vals, marker="o", linewidth=2.2, label=label, color=color)
        for i, (xi, tps, e2e) in enumerate(zip(x_idx, tps_vals, e2e_vals)):
            if tag == "grpo_awq":
                ax1.annotate(
                    f"{tps:.0f} tok/s ({e2e:.2f}s E2E)",
                    xy=(xi, tps), xytext=awq_offsets[i], textcoords="offset points",
                    ha="center", fontsize=7.8, color=color, fontweight="bold",
                )
            elif tag == "base":
                ax1.annotate(
                    f"{tps:.0f} tok/s\n({e2e:.2f}s E2E)",
                    xy=(xi, tps), xytext=base_offsets[i], textcoords="offset points",
                    ha="center", fontsize=7.6, color=color, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7),
                )
    ax1.set_xticks(x_idx, ["c=1", "c=8", "c=32"])
    ax1.set_xlim(-0.28, 2.30)
    ax1.set_ylim(-50, 1450)
    ax1.set_xlabel("Concurrency (200 GSM8K Prompts)")
    ax1.set_ylabel("Output Throughput (tok/s)")
    ax1.set_title("Workload A: Quantization Throughput & E2E Latency")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    wb_map = {(r["prefix_cache_mode"], r["max_concurrency"]): r for r in wb}
    b_concs = [1, 16]
    off_ttft = [wb_map[("off", c)]["median_ttft_ms"] for c in b_concs]
    on_ttft = [wb_map[("on", c)]["median_ttft_ms"] for c in b_concs]
    hits = [wb_map[("on", c)]["prefix_cache_hit_rate_pct"] for c in b_concs]
    x_pos = [0, 1]
    w = 0.34
    bars_off = ax2.bar([x - w / 2 for x in x_pos], off_ttft, width=w, label="Prefix Caching OFF", color="#8D99AE")
    bars_on = ax2.bar([x + w / 2 for x in x_pos], on_ttft, width=w, label="Prefix Caching ON", color="#E76F51")
    for bar in bars_off:
        ax2.annotate(
            f"{bar.get_height():.1f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.2,
        )
    for bar, hit_pct in zip(bars_on, hits):
        ax2.annotate(
            f"{bar.get_height():.1f} ms\n({hit_pct:.1f}% hit)",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold",
        )
    ax2.set_ylim(0, 680)
    ax2.set_xticks(x_pos, [f"c={c}" for c in b_concs])
    ax2.set_xlabel("Max Concurrency (2048-tok Shared Prefix)")
    ax2.set_ylabel("Median TTFT (ms)")
    ax2.set_title("Workload B: Prefix Caching TTFT & Hit Rate (AWQ)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out = RESULTS_DIR / "vllm_serving_bench.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    print("Saved", plot_pareto())
    if (SERVING_DIR / "workload_a_summary.json").exists() and (SERVING_DIR / "workload_b_summary.json").exists():
        print("Saved", plot_serving_bench())


if __name__ == "__main__":
    main()
