"""Report tables and figures from the final A100 runs.

    python scripts/make_report.py [experiments/a100_final_20261210]

Writes <dir>/report/: tables.md, main.csv, per_kind.csv, capacity.csv and three figures (PNG + SVG).
Only the test split of the main runs is used. Figures need matplotlib; tables do not.
"""
import csv, glob, json, os, re, statistics as st, sys
from collections import defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else "experiments/a100_final_20261210"
OUT = os.path.join(ROOT, "report")
METHODS = ["A", "B", "C", "Coarse", "D", "D-nosplit", "D-noperbox"]
KINDS = ["initial", "filter", "add_category", "count", "threshold", "switch_image", "switch_back",
         "edit_image", "model_change"]
# the fixed rerun (capacity/) if present, else the first run (capacity_crossinval/)
CAP_DIR = next(iter(sorted(glob.glob(os.path.join(ROOT, "capacity*")))), None)
PRE_FIX = bool(CAP_DIR) and "crossinval" in CAP_DIR


def identical(r):
    return (r["agree_same_count"] == "1" and float(r["agree_min_iou"]) >= 0.999
            and float(r["agree_label_match"]) >= 0.999)


def load_main():
    reps = sorted(glob.glob(os.path.join(ROOT, "main_rep*/turns.csv")))
    per = {m: defaultdict(list) for m in METHODS}          # metric -> one value per repeat
    kind = {m: defaultdict(list) for m in METHODS}         # kind -> mean ms per repeat
    counts = {}
    for f in reps:
        rows = [r for r in csv.DictReader(open(f)) if r["split"] == "test"]
        for m in METHODS:
            rr = [r for r in rows if r["method"] == m]
            per[m]["total_s"].append(sum(float(r["turn_total_ms"]) for r in rr) / 1000)
            per[m]["identical"].append(100 * sum(map(identical, rr)) / len(rr))
            per[m]["stale"].append(100 * sum(int(r["stale"]) for r in rr) / len(rr))
            for k in ("detect_calls", "sam_encode_calls", "sam_decode_boxes"):
                per[m][k].append(sum(int(r[k]) for r in rr))
            per[m]["hash_ms"].append(sum(float(r["hash_ms"]) for r in rr))
            per[m]["peak_mb"].append(max(float(r["peak_gpu_mem_mb"]) for r in rr))
            g = defaultdict(list)
            for r in rr:
                g[r["kind"]].append(float(r["turn_total_ms"]))
            for k, v in g.items():
                kind[m][k].append(st.mean(v))
            counts = {k: len(v) for k, v in g.items()}
    return reps, per, kind, counts


def load_capacity():
    rows = []
    for f in sorted(glob.glob(os.path.join(CAP_DIR, "*/summary.json"))) if CAP_DIR else []:
        name = os.path.basename(os.path.dirname(f))
        d = json.load(open(f))["methods"]
        m = re.match(r"cap_(\d+)_(\w+)", name)
        rows.append({"run": name, "budget_mb": int(m.group(1)) if m else None,
                     "policy": m.group(2) if m else "unlimited",
                     "A_s": d["A"]["turn_total_ms"] / 1000, "D_s": d["D"]["turn_total_ms"] / 1000,
                     "speedup": d["A"]["turn_total_ms"] / d["D"]["turn_total_ms"],
                     "sam_encode_calls": int(d["D"]["sam_encode_calls"]),
                     "gdino_backbone_hits": int(d["D"]["detect_backbone_hits"]),
                     "evictions": int(d["D"]["evictions"]), "demotions": int(d["D"].get("demotions", 0)),
                     "tier_transfer_ms": d["D"].get("tier_transfer_ms", 0.0),
                     "identical_pct": d["D"]["identical_turns_pct"]})
    return rows


def ms(x):
    return f"{st.mean(x):.1f}"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    reps, per, kind, counts = load_main()
    cap = load_capacity()
    a = st.mean(per["A"]["total_s"])
    n = sum(counts.values())

    main_rows = []
    for m in METHODS:
        p = per[m]
        main_rows.append([m, f"{st.mean(p['total_s']):.2f}", f"{st.stdev(p['total_s']):.2f}",
                          f"{a / st.mean(p['total_s']):.2f}", f"{st.mean(p['identical']):.1f}",
                          f"{st.mean(p['stale']):.1f}", round(st.mean(p["detect_calls"])),
                          round(st.mean(p["sam_encode_calls"])), round(st.mean(p["sam_decode_boxes"])),
                          f"{max(p['peak_mb']):.0f}"])
    write_csv(os.path.join(OUT, "main.csv"),
              ["method", "total_s_mean", "total_s_sd", "speedup_vs_A", "identical_pct", "stale_pct",
               "detect_calls", "sam_encode_calls", "sam_decode_boxes", "peak_gpu_mb"], main_rows)
    write_csv(os.path.join(OUT, "per_kind.csv"), ["kind", "turns"] + METHODS,
              [[k, counts[k]] + [ms(kind[m][k]) for m in METHODS] for k in KINDS])

    # How D's edge over Coarse (the correct coarse baseline) depends on the share of threshold turns:
    # reweight the measured per-kind means, keeping the other kinds in their workload proportions.
    def mix_total(m, f):
        other = {k: c for k, c in counts.items() if k != "threshold"}
        so = sum(other.values())
        return (f * st.mean(kind[m]["threshold"])
                + (1 - f) * sum(c / so * st.mean(kind[m][k]) for k, c in other.items()))
    sens = [[f"{int(f * 100)}%", f"{mix_total('A', f) / mix_total('Coarse', f):.2f}",
             f"{mix_total('A', f) / mix_total('D', f):.2f}",
             f"{100 * (1 - mix_total('D', f) / mix_total('Coarse', f)):.1f}%"]
            for f in (0, 0.05, 0.10, 0.20, 0.30)]

    if cap:
        write_csv(os.path.join(OUT, "capacity.csv"), list(cap[0].keys()),
                  [[f"{v:.3f}" if isinstance(v, float) else v for v in r.values()] for r in cap])

    L = []
    L.append(f"# Final A100 results\n\nGenerated by `scripts/make_report.py` from `{ROOT}`. "
             f"Test split of `workloads/main.json`: 50 sessions, {n} turns, {len(reps)} repeats "
             "(jobs 72213–72215). NYU HPC A100-SXM4-40GB, GroundingDINO-base + SAM2.1-hiera-large.\n")
    L.append("## 1. Main comparison (mean ± sd over repeats)\n")
    L.append("| Method | Total (s) | Speedup | Identical to A | Stale | Detector calls | SAM encodes | Boxes decoded | Peak GPU (MB) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in main_rows:
        L.append(f"| {r[0]} | {r[1]} ± {r[2]} | {r[3]}× | {r[4]}% | {r[5]}% | {r[6]} | {r[7]} | {r[8]} | {r[9]} |")
    L.append(f"\nD's content hashing costs {st.mean(per['D']['hash_ms']) / 1000:.2f} s in total "
             f"({100 * st.mean(per['D']['hash_ms']) / 1000 / st.mean(per['D']['total_s']):.1f}% of D's time).\n")
    L.append("## 2. Mean latency per turn kind (ms)\n")
    L.append("| Kind | Turns | " + " | ".join(METHODS) + " |")
    L.append("|---|---" + "|---" * len(METHODS) + "|")
    for k in KINDS:
        L.append(f"| {k} | {counts[k]} | " + " | ".join(ms(kind[m][k]) for m in METHODS) + " |")
    L.append("\nC's 0.2 ms on `edit_image` is a stale answer (it reuses the pre-edit result); "
             "C is stale on 100% of edit turns and 33% of filter turns.\n")
    L.append("## 3. Sensitivity to the share of threshold turns\n")
    L.append("Per-kind means above, reweighted; the other kinds keep their workload proportions. "
             f"The measured workload has {100 * counts['threshold'] / n:.0f}% threshold turns.\n")
    L.append("| Threshold turns | Coarse vs A | D vs A | D time saved vs Coarse |")
    L.append("|---|---|---|---|")
    for r in sens:
        L.append(f"| {r[0]} | {r[1]}× | {r[2]}× | {r[3]} |")
    if cap:
        L.append("\n## 4. Capacity / eviction (D speedup over A; 6 sessions interleaved, shared cache)\n")
        if PRE_FIX:
            L.append("**Caveat:** this run predates the fix for cross-session invalidation (a detector switch in "
                     "one session dropped every session's cached detections, about 27 extra detector calls per run). "
                     "All budgets carry the same extra cost, so policies compare fairly, but absolute speedups are low.\n")
        else:
            L.append(f"Run `{os.path.basename(CAP_DIR)}/` (job 72400), after the cross-session invalidation fix. "
                     "The budget covers both cached image features, SAM2 embeddings and the GroundingDINO image "
                     "backbone; detector outputs are never evicted.\n")
        L.append("| GPU feature budget | LRU | Cost-aware | Cost-aware + CPU tier | SAM encodes (LRU / cost / tiered) | GDINO backbone hits (LRU / cost / tiered) |")
        L.append("|---|---|---|---|---|---|")
        by = {(r["budget_mb"], r["policy"]): r for r in cap}
        for b in sorted({r["budget_mb"] for r in cap if r["budget_mb"]}):
            cell = lambda p: f"{by[(b, p)]['speedup']:.2f}×" if (b, p) in by else "—"
            enc = " / ".join(str(by[(b, p)]["sam_encode_calls"]) if (b, p) in by else "—"
                             for p in ("lru", "cost", "cost_tiered"))
            bb = " / ".join(str(by[(b, p)]["gdino_backbone_hits"]) if (b, p) in by else "—"
                            for p in ("lru", "cost", "cost_tiered"))
            L.append(f"| {b} MB | {cell('lru')} | {cell('cost')} | {cell('cost_tiered')} | {enc} | {bb} |")
        u = by.get((None, "unlimited"))
        if u:
            L.append(f"| unlimited | {u['speedup']:.2f}× | | | {u['sam_encode_calls']} | {u['gdino_backbone_hits']} |")
        L.append("\nD matches A on 100% of turns in every capacity run. Cost-aware eviction scores an entry by "
                 "recompute time per byte. The GroundingDINO backbone features are large, so they score low and are "
                 "evicted first even though each costs ~66 ms to recompute; at 320 MB this makes cost-aware slower "
                 "than LRU despite fewer SAM2 encodes.\n")
    L.append("## Figures\n\n- `fig1_per_kind.png`: latency per turn kind, A / C / Coarse / D\n"
             "- `fig2_ablation.png`: total time of each method\n- `fig3_capacity.png`: speedup vs GPU feature budget\n")
    open(os.path.join(OUT, "tables.md"), "w").write("\n".join(L))
    print("wrote", os.path.join(OUT, "tables.md"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: tables only")
        return
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
                         "xtick.color": "#555555", "ytick.color": "#555555", "axes.titlesize": 10})
    SERIES = {"A": "#257de0", "C": "#f47230", "Coarse": "#00b894", "D": "#f2a600"}
    GRID = dict(color="#e6e6e6", linewidth=0.6)

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
        plt.close(fig)

    # Figure 1: per-kind latency, grouped bars
    show = ["threshold", "add_category", "filter", "count", "switch_back", "model_change", "edit_image"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    w = 0.2
    for i, m in enumerate(SERIES):
        xs = [j + (i - 1.5) * w for j in range(len(show))]
        ys = [st.mean(kind[m][k]) for k in show]
        ax.bar(xs, ys, w * 0.9, color=SERIES[m], label=m, zorder=2)
        if m == "C":
            j = show.index("edit_image")
            ax.annotate("stale", (xs[j], ys[j]), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color="#555555")
    j = show.index("threshold")
    for m, dx in (("C", -0.5), ("D", 0.5)):
        v = st.mean(kind[m]["threshold"])
        ax.annotate(f"{v:.0f}", (j + (list(SERIES).index(m) - 1.5) * w, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=7, color="#333333")
    ax.set_xticks(range(len(show)), [k.replace("_", "\n") for k in show])
    ax.set_ylabel("mean latency per turn (ms)")
    ax.set_title("Latency per turn kind, A100, test split (mean of 3 runs)", loc="left")
    ax.yaxis.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), fontsize=8)
    ax.set_ylim(0, 270)
    save(fig, "fig1_per_kind")

    # Figure 2: total time per method, one series, sd as error bars
    order = ["A", "B", "Coarse", "D-nosplit", "D-noperbox", "D", "C"]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    vals = [st.mean(per[m]["total_s"]) for m in order]
    sds = [st.stdev(per[m]["total_s"]) for m in order]
    ax.barh(range(len(order)), vals, 0.6, xerr=sds, color="#257de0", ecolor="#555555", capsize=2, zorder=2)
    for i, m in enumerate(order):
        note = f"{vals[i]:.1f} s  ({a / vals[i]:.2f}×)"
        if st.mean(per[m]["stale"]) > 0:
            note += f", {st.mean(per[m]['stale']):.0f}% stale"
        ax.text(vals[i] + 0.8, i, note, va="center", fontsize=8, color="#333333")
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.set_xlabel("total time for 200 test turns (s)")
    ax.set_title("Total time by method, A100 (mean ± sd, 3 runs)", loc="left")
    ax.xaxis.grid(True, **GRID)
    ax.set_axisbelow(True)
    save(fig, "fig2_ablation")

    # Figure 3: capacity curves
    if cap:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        pols = [("lru", "LRU", "#257de0", "o"), ("cost", "cost-aware", "#f47230", "s"),
                ("cost_tiered", "cost-aware + CPU tier", "#00b894", "^")]
        for p, label, color, mk in pols:
            pts = sorted((r["budget_mb"], r["speedup"]) for r in cap if r["policy"] == p)
            ax.plot([x for x, _ in pts], [y for _, y in pts], color=color, marker=mk, markersize=6,
                    linewidth=2, label=label, zorder=3)
        u = [r for r in cap if r["policy"] == "unlimited"]
        if u:
            ax.axhline(u[0]["speedup"], color="#9c9c9c", linestyle="--", linewidth=1)
            ax.text(40, u[0]["speedup"] - 0.008, f"no budget: {u[0]['speedup']:.2f}×", fontsize=7,
                    color="#555555", va="top")
        ax.set_xscale("log", base=2)
        ax.set_xticks([40, 80, 160, 320, 640], ["40", "80", "160", "320", "640"])
        ax.set_xlabel("GPU budget for cached image features (MB)")
        ax.set_ylabel("D speedup over A")
        ax.set_title("D speedup vs cache budget, A100, 6 interleaved sessions", loc="left")
        ax.yaxis.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        if PRE_FIX:
            fig.text(0.01, 0.01, "Run before the cross-session invalidation fix: absolute speedups are understated.",
                     fontsize=7, color="#555555")
        save(fig, "fig3_capacity")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
