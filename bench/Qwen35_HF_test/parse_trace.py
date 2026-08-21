#!/usr/bin/env python
"""Parse rocprofv3 kernel traces into the Part 1 launch census (E2) and the
provisional time-composition table (E3).

Inputs: results/Qwen35_HF_test/raw/run8 and raw/run24 (rocprofv3 CSV output),
plus the e1_run*.json files from trace_decode.py for the token-determinism check.
Output: results/Qwen35_HF_test/summary.json.

Method notes:
1. Per-step launch count comes from two independent estimators: two-run
   differencing (total24 - total8) / 16, which uses no timestamps, and per-period
   segmentation of the 24-step run using a once-per-step anchor kernel (the greedy
   argmax launched by the decode loop itself; the model never calls argmax).
2. Consecutive anchor-matching rows are collapsed into one event because a large
   argmax may lower to a multi-kernel cluster.
3. Region labels (conv region, delta region, attention) are positional and
   authoritative; the name-regex bucket table only classifies the remainder.
   Generic elementwise names (cat, copy, silu) collide across regions by name.
4. Every check is recorded in summary["checks"] instead of crashing, so a failed
   expectation becomes report evidence.
"""

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "Qwen35_HF_test"

ANCHOR_CANDIDATES = [
    ("argmax", re.compile(r"ArgMax|argmax")),
    ("embedding_gather", re.compile(r"indexSelect|index_select|embedding", re.I)),
]

CONV_CORE_RE = re.compile(r"miopen|Miopen|MIOpen|naive_conv|[Cc]onv\d*d|convolution")
DELTA_CORE_RE = re.compile(r"fused_recurrent")
GATED_NORM_RE = re.compile(r"norm_gated|gated.*norm|rms_norm_gated|layer_norm_gated", re.I)
SILU_RE = re.compile(r"silu", re.I)
# SDPA math-path anchor and its satellite ops. On gfx1101 AOTriton flash/mem-eff
# attention are gated as experimental (sdp_utils.cpp), so torch SDPA dispatches to
# the decomposed math path: fp32 upcasts + QK^T GEMM + softmax_warp_forward +
# masked-row fix-up + AV GEMM + bf16 cast-back.
SDPA_SOFTMAX_RE = re.compile(r"softmax_warp_forward|cunn_SoftMax|softmax_")
SDPA_PRE_RE = re.compile(
    r"bfloat16tofloat32_copy|AUnaryFunctor|elementwise_kernel_manual_unroll"
)
SDPA_POST_CAST_RE = re.compile(r"bfloat16_copy|float32tobfloat16|copy_kernel")

BUCKET_REGEXES = [
    ("gemm", re.compile(r"Cijk|gemm|gemv|hipblaslt|Tensile|wvSpl|skinny|_mm_|nn_\d+x", re.I)),
    ("attention_by_name", re.compile(r"attn_fwd|aotriton|flash|mem_eff|fmha", re.I)),
    ("norms", re.compile(r"rms_norm|RMSNorm|layer_norm|LayerNorm|vectorized_layer|norm_gated", re.I)),
    (
        "elementwise_copy_cast_index",
        re.compile(
            r"elementwise|CatArray|copy|Copy|index|Index|arange|fill|Fill|reduce_kernel"
            r"|softmax|Softmax|sigmoid|silu|exp|mul|add|div|cast|to_|where|masked|repeat"
            r"|triu|cumsum|scan|gather|scatter|bernoulli|pow|rsqrt|sqrt|tanh|clamp",
            re.I,
        ),
    ),
]


def check(summary, name, ok, detail):
    summary["checks"].append({"check": name, "pass": bool(ok), "detail": detail})
    return ok


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_run(run_dir, summary, tag):
    run_dir = Path(run_dir)
    traces = [p for p in run_dir.rglob("*_kernel_trace.csv") if p.stat().st_size > 0]
    check(summary, f"{tag}: exactly one kernel trace file", len(traces) == 1,
          [str(p) for p in traces])
    trace_path = traces[0]
    rows = load_csv(trace_path)
    for r in rows:
        r["Dispatch_Id"] = int(r["Dispatch_Id"])
        r["Start_Timestamp"] = int(r["Start_Timestamp"])
        r["End_Timestamp"] = int(r["End_Timestamp"])
        r["dur_ns"] = r["End_Timestamp"] - r["Start_Timestamp"]
    rows.sort(key=lambda r: r["Dispatch_Id"])
    ids = [r["Dispatch_Id"] for r in rows]
    check(summary, f"{tag}: Dispatch_Id strictly increasing",
          all(b > a for a, b in zip(ids, ids[1:])), f"{len(rows)} rows")

    stats_files = list(run_dir.rglob("*_kernel_stats.csv"))
    stats_calls = None
    if stats_files:
        stats_rows = load_csv(stats_files[0])
        stats_calls = sum(int(r["Calls"]) for r in stats_rows)
        check(summary, f"{tag}: trace row count == stats Calls sum",
              stats_calls == len(rows), {"trace": len(rows), "stats": stats_calls})

    agent_files = list(run_dir.rglob("*_agent_info.csv"))
    agents = load_csv(agent_files[0]) if agent_files else []

    mc_files = list(run_dir.rglob("*_memory_copy_trace.csv"))
    mc_rows = load_csv(mc_files[0]) if mc_files and mc_files[0].stat().st_size > 0 else []

    return {
        "tag": tag,
        "dir": str(run_dir),
        "trace_path": str(trace_path),
        "rows": rows,
        "stats_calls": stats_calls,
        "agents": agents,
        "memcopy_rows": mc_rows,
    }


def verify_agent(run, summary):
    agent_ids = Counter(r["Agent_Id"] for r in run["rows"])
    check(summary, f"{run['tag']}: all dispatches on a single agent",
          len(agent_ids) == 1, dict(agent_ids))
    agent_str = next(iter(agent_ids))
    m = re.search(r"(\d+)", agent_str)
    node = int(m.group(1)) if m else None
    info = None
    for a in run["agents"]:
        if int(a.get("Logical_Node_Id", -1)) == node:
            info = {k: a.get(k) for k in ("Agent_Type", "Name", "Product_Name")}
    ok = info is not None and info["Agent_Type"] == "GPU" and info["Name"].startswith("gfx1101")
    check(summary, f"{run['tag']}: dispatch agent is the gfx1101 GPU", ok,
          {"agent_id": agent_str, "agent_info_row": info})
    return info


def find_anchor_events(rows, expected_events, summary, tag):
    """Return (anchor_name, list of last-row-indices of collapsed anchor events)."""
    for name, rx in ANCHOR_CANDIDATES:
        idx = [i for i, r in enumerate(rows) if rx.search(r["Kernel_Name"])]
        events = []
        for i in idx:
            if events and i == events[-1][-1] + 1:
                events[-1].append(i)
            else:
                events.append([i])
        if len(events) == expected_events:
            check(summary, f"{tag}: anchor '{name}' event count == steps+1", True,
                  {"events": len(events), "rows_per_event": sorted({len(e) for e in events}),
                   "example_kernel": rows[idx[0]]["Kernel_Name"] if idx else None})
            return name, [e[-1] for e in events]
        check(summary, f"{tag}: anchor candidate '{name}' rejected", False,
              {"events": len(events), "expected": expected_events})
    raise SystemExit(f"{tag}: no anchor candidate matched; inspect the trace manually")


def segment(rows, boundaries):
    """Periods between consecutive anchor events: (prev_event_end, this_event_end]."""
    periods = []
    for a, b in zip(boundaries, boundaries[1:]):
        periods.append(rows[a + 1 : b + 1])
    return periods


def label_period(period, n_gdn_expected, summary, tag, record_checks=True,
                 n_attn_expected=None):
    """Assign positional region labels within one period. Returns labels list
    (same length as period) and per-region row-index spans."""
    labels = ["" for _ in period]
    names = [r["Kernel_Name"] for r in period]

    delta_idx = [i for i, n in enumerate(names) if DELTA_CORE_RE.search(n)]
    if record_checks:
        check(summary, f"{tag}: delta-core kernels per period == n GDN layers",
              len(delta_idx) == n_gdn_expected,
              {"found": len(delta_idx), "expected": n_gdn_expected,
               "name": names[delta_idx[0]] if delta_idx else None})

    gemm_rx = BUCKET_REGEXES[0][1]
    regions = {"conv": [], "delta": []}
    for d in delta_idx:
        # conv core: nearest conv-matching row before this delta core
        c = None
        for i in range(d - 1, max(d - 40, -1), -1):
            if CONV_CORE_RE.search(names[i]):
                c = i
                break
        if c is None:
            if record_checks:
                check(summary, f"{tag}: conv core found before delta core", False,
                      {"delta_row": d, "preceding": names[max(0, d - 12): d]})
            continue
        # left boundary: first GEMM row at or before the conv core
        left = c
        while left - 1 >= 0 and not gemm_rx.search(names[left - 1]):
            left -= 1
        # right boundary: first silu row at/after conv core (conv fallback ends in silu)
        right = c
        for i in range(c, min(c + 8, d)):
            if SILU_RE.search(names[i]):
                right = i
                break
        for i in range(left, right + 1):
            labels[i] = "conv_region"
        regions["conv"].append((left, right))
        # delta region: gating prep between conv end and the delta core, the core,
        # plus the immediately following state-update copy if present
        dend = d
        if d + 1 < len(names) and re.search(r"copy|Copy|elementwise", names[d + 1]):
            dend = d + 1
        for i in range(right + 1, dend + 1):
            labels[i] = "delta_region"
        regions["delta"].append((right + 1, dend))

    # Attention (SDPA math path): anchor on the per-layer softmax, extend left
    # over the fp32 upcast/expand/scale run through the QK^T GEMM, and right
    # through the masked-row fix-up cluster, the AV GEMM, and its cast-back.
    sm_idx = [i for i, n in enumerate(names)
              if SDPA_SOFTMAX_RE.search(n) and not labels[i]]
    regions["attention"] = []
    for s in sm_idx:
        qk = next((i for i in range(s - 1, max(s - 8, -1), -1)
                   if gemm_rx.search(names[i])), None)
        av = next((i for i in range(s + 1, min(s + 10, len(names)))
                   if gemm_rx.search(names[i])), None)
        if qk is None or av is None:
            if record_checks:
                check(summary, f"{tag}: SDPA bmm GEMMs found around softmax", False,
                      {"softmax_row": s, "context": names[max(0, s - 4): s + 4]})
            continue
        left = qk
        while (left - 1 >= 0 and not labels[left - 1] and qk - left < 10
               and SDPA_PRE_RE.search(names[left - 1])):
            left -= 1
        right = av
        if right + 1 < len(names) and SDPA_POST_CAST_RE.search(names[right + 1]):
            right += 1
        for i in range(left, right + 1):
            if not labels[i]:
                labels[i] = "attention"
        regions["attention"].append((left, right))
    if record_checks and n_attn_expected is not None:
        check(summary, f"{tag}: SDPA clusters per period == n attention layers",
              len(regions["attention"]) == n_attn_expected,
              {"found": len(regions["attention"]), "expected": n_attn_expected})
    # name-based fallback for fused attention kernels (none expected on this box)
    for i, n in enumerate(names):
        if not labels[i] and BUCKET_REGEXES[1][1].search(n):
            labels[i] = "attention"
    return labels, regions


def classify_remainder(period, labels):
    buckets = []
    for r, lab in zip(period, labels):
        if lab:
            buckets.append(lab)
            continue
        n = r["Kernel_Name"]
        for bname, rx in BUCKET_REGEXES:
            if rx.search(n):
                buckets.append("gemm" if bname == "gemm" else
                              "attention" if bname == "attention_by_name" else
                              "norms" if bname == "norms" else
                              "elementwise_copy_cast_index")
                break
        else:
            buckets.append("unclassified")
    return buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RESULTS_DIR / "raw"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "summary.json"))
    ap.add_argument("--steps-a", type=int, default=8)
    ap.add_argument("--steps-b", type=int, default=24)
    ap.add_argument("--steady-window", type=int, default=16)
    args = ap.parse_args()

    env = json.loads((RESULTS_DIR / "env.json").read_text())
    n_gdn = env["model"]["n_linear_attention"]
    n_attn = env["model"]["n_full_attention"]

    summary = {"checks": [], "inputs": {}, "census": {}, "regions": {}, "e3": {},
               "evidence": {}}

    raw = Path(args.raw_dir)
    run_a = load_run(raw / f"run{args.steps_a}", summary, f"run{args.steps_a}")
    run_b = load_run(raw / f"run{args.steps_b}", summary, f"run{args.steps_b}")
    summary["inputs"] = {
        "run_a": {"dir": run_a["dir"], "trace": run_a["trace_path"],
                  "total_kernels": len(run_a["rows"]), "steps": args.steps_a},
        "run_b": {"dir": run_b["dir"], "trace": run_b["trace_path"],
                  "total_kernels": len(run_b["rows"]), "steps": args.steps_b},
        "n_gdn_layers": n_gdn, "n_attention_layers": n_attn,
    }
    summary["agent"] = {r["tag"]: verify_agent(r, summary) for r in (run_a, run_b)}

    # --- E2a: two-run differencing (timestamp-free) ---
    delta_steps = args.steps_b - args.steps_a
    diff = (len(run_b["rows"]) - len(run_a["rows"])) / delta_steps
    residual = diff - round(diff)
    summary["census"]["differencing"] = {
        "total_run_a": len(run_a["rows"]),
        "total_run_b": len(run_b["rows"]),
        "kernels_per_step": diff,
        "nearest_integer": round(diff),
        "residual": residual,
    }
    check(summary, "differencing result near-integer", abs(residual) <= 0.05,
          {"kernels_per_step": diff})

    # --- E2b: per-period segmentation of the longer run ---
    anchor_name, bounds = find_anchor_events(
        run_b["rows"], args.steps_b + 1, summary, f"run{args.steps_b}")
    periods = segment(run_b["rows"], bounds)
    check(summary, "period count == decode steps", len(periods) == args.steps_b,
          {"periods": len(periods)})
    steady = periods[-args.steady_window:]
    counts = [len(p) for p in steady]
    summary["census"]["per_period"] = {
        "anchor": anchor_name,
        "all_period_counts": [len(p) for p in periods],
        "steady_window": args.steady_window,
        "steady_counts": counts,
        "steady_count_median": statistics.median(counts),
    }
    check(summary, "steady per-period count == differencing",
          statistics.median(counts) == round(diff),
          {"per_period_median": statistics.median(counts), "differencing": diff})
    seqs = [tuple(r["Kernel_Name"] for r in p) for p in steady]
    uniform = len(set(seqs)) == 1
    check(summary, "steady periods have identical kernel-name sequences", uniform,
          {"distinct_sequences": len(set(seqs))})

    # one-time in-process extras: period 1 vs steady
    extra = Counter(r["Kernel_Name"] for r in periods[0])
    extra.subtract(Counter(r["Kernel_Name"] for r in steady[-1]))
    summary["census"]["period1_minus_steady"] = {
        k: v for k, v in extra.items() if v != 0
    }

    # --- Region labeling on a representative steady period ---
    rep = steady[-1]
    labels, regions = label_period(rep, n_gdn, summary, "rep-period",
                                   n_attn_expected=n_attn)
    buckets = classify_remainder(rep, labels)

    conv_counts = [b - a + 1 for a, b in regions["conv"]]
    delta_counts = [b - a + 1 for a, b in regions["delta"]]
    attn_counts = [b - a + 1 for a, b in regions.get("attention", [])]
    summary["regions"]["per_attention_layer_sdpa_launches"] = attn_counts
    summary["regions"]["per_gdn_layer"] = {
        "conv_region_launches": conv_counts,
        "delta_region_launches": delta_counts,
        "conv_region_names_first_layer": [
            rep[i]["Kernel_Name"] for i in range(*regions["conv"][0])
        ] + [rep[regions["conv"][0][1]]["Kernel_Name"]] if regions["conv"] else [],
    }
    # uniformity across all steady periods
    if uniform:
        summary["regions"]["uniform_across_periods"] = True
    else:
        per_period_conv = []
        for p in steady:
            _, rg = label_period(p, n_gdn, summary, "uniformity", record_checks=False)
            per_period_conv.append([b - a + 1 for a, b in rg["conv"]])
        summary["regions"]["uniform_across_periods"] = (
            len({tuple(map(tuple, [c])) for c in map(tuple, per_period_conv)}) == 1
        )

    # region evidence: verbatim names
    if regions["conv"]:
        a, b = regions["conv"][0]
        summary["evidence"]["conv_region_one_layer"] = [
            {"name": rep[i]["Kernel_Name"], "dur_us": rep[i]["dur_ns"] / 1e3,
             "grid": [rep[i]["Grid_Size_X"], rep[i]["Grid_Size_Y"], rep[i]["Grid_Size_Z"]],
             "wg": [rep[i]["Workgroup_Size_X"], rep[i]["Workgroup_Size_Y"],
                    rep[i]["Workgroup_Size_Z"]]}
            for i in range(a, b + 1)
        ]
    if regions["delta"]:
        a, b = regions["delta"][0]
        summary["evidence"]["delta_region_one_layer"] = [
            {"name": rep[i]["Kernel_Name"], "dur_us": rep[i]["dur_ns"] / 1e3}
            for i in range(a, b + 1)
        ]
    summary["evidence"]["attention_kernels"] = sorted(
        {r["Kernel_Name"] for r, lab in zip(rep, labels) if lab == "attention"}
    )
    if regions.get("attention"):
        a, b = regions["attention"][0]
        summary["evidence"]["attention_block_one_layer"] = [
            {"name": rep[i]["Kernel_Name"], "dur_us": round(rep[i]["dur_ns"] / 1e3, 2)}
            for i in range(a, b + 1)
        ]
    summary["evidence"]["anchor_kernels"] = sorted(
        {run_b["rows"][i]["Kernel_Name"] for i in bounds}
    )
    summary["evidence"]["full_rep_period_sequence"] = [
        {"name": r["Kernel_Name"], "dur_us": round(r["dur_ns"] / 1e3, 2),
         "bucket": bkt}
        for r, bkt in zip(rep, buckets)
    ]

    # --- E3: bucket aggregation over the steady window ---
    per_bucket = {}
    for p in steady:
        lab, _ = label_period(p, n_gdn, summary, "e3", record_checks=False)
        bks = classify_remainder(p, lab)
        agg = {}
        for r, bkt in zip(p, bks):
            a = agg.setdefault(bkt, {"count": 0, "dur_ns": 0})
            a["count"] += 1
            a["dur_ns"] += r["dur_ns"]
        for bkt, a in agg.items():
            per_bucket.setdefault(bkt, {"counts": [], "dur_us": []})
            per_bucket[bkt]["counts"].append(a["count"])
            per_bucket[bkt]["dur_us"].append(a["dur_ns"] / 1e3)
    step_totals_us = [sum(r["dur_ns"] for r in p) / 1e3 for p in steady]
    total_med = statistics.median(step_totals_us)
    table = {}
    for bkt, a in sorted(per_bucket.items()):
        med = statistics.median(a["dur_us"]) if len(a["dur_us"]) == len(steady) else (
            sum(a["dur_us"]) / len(steady))
        table[bkt] = {
            "launches_per_step": statistics.median(a["counts"]) if len(a["counts"]) == len(steady) else sum(a["counts"]) / len(steady),
            "us_per_step_median": round(med, 1),
            "us_per_step_mean": round(sum(a["dur_us"]) / len(steady), 1),
            "pct_of_step": round(100 * sum(a["dur_us"]) / sum(step_totals_us), 1),
        }
    summary["e3"] = {
        "provisional_label": (
            "Provisional: measured on a non-idle desktop; durations and percentages "
            "are subject to bandwidth and CPU contention and will be re-measured "
            "under the quiet protocol in Part 2. Kernel names and launch counts are "
            "load-robust and final."
        ),
        "buckets": table,
        "gpu_busy_us_per_step": {
            "median": round(total_med, 1),
            "min": round(min(step_totals_us), 1),
            "max": round(max(step_totals_us), 1),
        },
        "note": "GPU-busy composition (sum of kernel durations), not wall time.",
    }
    unclassified_pct = table.get("unclassified", {}).get("pct_of_step", 0.0)
    check(summary, "unclassified share below 10% of step duration",
          unclassified_pct < 10.0, {"unclassified_pct": unclassified_pct})

    # --- memcopy census ---
    mc_diff = (len(run_b["memcopy_rows"]) - len(run_a["memcopy_rows"])) / delta_steps
    summary["census"]["memcopies_per_step"] = mc_diff
    check(summary, "zero memcpys per decode step", mc_diff == 0,
          {"run_a": len(run_a["memcopy_rows"]), "run_b": len(run_b["memcopy_rows"])})

    # --- token determinism ---
    try:
        e1a = json.loads((RESULTS_DIR / f"e1_run{args.steps_a}.json").read_text())
        e1b = json.loads((RESULTS_DIR / f"e1_run{args.steps_b}.json").read_text())
        ga, gb = e1a["meta"]["generated_ids"], e1b["meta"]["generated_ids"]
        check(summary, "greedy tokens identical across runs (prefix)",
              gb[: len(ga)] == ga, {"run_a": ga, "run_b_prefix": gb[: len(ga)]})
    except FileNotFoundError as e:
        check(summary, "greedy tokens identical across runs (prefix)", False, repr(e))

    out = Path(args.out)
    out.write_text(json.dumps(summary, indent=2))
    n_fail = sum(1 for c in summary["checks"] if not c["pass"])
    print(f"wrote {out}")
    print(f"kernels/step differencing: {diff:.3f}; per-period median: "
          f"{statistics.median(counts)}")
    print(f"checks: {len(summary['checks'])} total, {n_fail} failed")
    for c in summary["checks"]:
        if not c["pass"]:
            print(f"  FAIL {c['check']}: {str(c['detail'])[:200]}")


if __name__ == "__main__":
    main()
