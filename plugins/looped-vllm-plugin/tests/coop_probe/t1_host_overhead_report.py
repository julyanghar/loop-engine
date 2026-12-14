"""小测试 1 第 2 部分的汇总：按 P1–P4 出结论。不用 GPU。

用法：python t1_host_overhead_report.py <输出目录>
"""
import csv
import json
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1])


def load(name):
    p = D / f"result_{name}.json"
    return json.load(open(p)) if p.exists() else None


def nvml(name):
    """这次运行里两张卡忙的时候（利用率 ≥ 50%）的频率、功耗中位数。"""
    p = D / f"nvml_{name}.csv"
    if not p.exists():
        return {}
    per = {}
    for line in csv.reader(open(p)):
        if len(line) < 7:
            continue
        idx = line[1].strip()
        mhz, watt, temp, util = (float(x.strip().split()[0]) for x in line[2:6])
        if util >= 50:
            per.setdefault(idx, []).append((mhz, watt))
    return {k: {"MHz": statistics.median(x[0] for x in v), "W": statistics.median(x[1] for x in v), "n": len(v)} for k, v in per.items()}


def step_ms(result, plan, unit):
    for r in result["runs"]:
        if r["plan"] == plan:
            return r["units"][unit]["ms_per_step"]
    return None


def host_fraction(result, plan):
    for r in result["runs"]:
        if r["plan"] == plan:
            total = sum(v["wall_ms"] for u in r["units"].values() for v in u["host"].values())
            cpu = sum(v["cpu_ms"] for u in r["units"].values() for v in u["host"].values())
            return {
                "host_wall_ms": total, "host_cpu_ms": cpu, "wall_ms": 1000 * r["wall_seconds"],
                "fraction": total / (1000 * r["wall_seconds"]), "main_thread_cpu_ms": r["main_thread_cpu_ms"],
                "idle_yields": r["idle_yields"],
                "items": {k: sum(u["host"].get(k, {}).get("wall_ms", 0) for u in r["units"].values()) for k in ("schedule", "execute_model", "sample_tokens", "fetch_result", "update_from_output")},
            }
    return None


out = {}
# ---- 负载 1：P1、P2
rows = []
for b in (1, 8, 32, 128):
    plan = f"b{b}"
    row = {"b": b}
    for rep in (1, 2):
        c, a1 = load(f"l1_C_{rep}"), load(f"l1_A1_{rep}")
        d0, d1 = load(f"l1_D_{rep}_0"), load(f"l1_D_{rep}_1")
        if c:
            row[f"C{rep}"] = [step_ms(c, plan, "A"), step_ms(c, plan, "B")]
        if d0 and d1:
            row[f"D{rep}"] = [step_ms(d0, plan, "A"), step_ms(d1, plan, "B")]
        if a1:
            row[f"A1_{rep}"] = step_ms(a1, plan, "A")
        if c and d0 and d1:
            row[f"C_over_D_{rep}"] = [row[f"C{rep}"][i] / row[f"D{rep}"][i] for i in range(2)]
    ratios = [x for k, v in row.items() if k.startswith("C_over_D") for x in v]
    if ratios:
        row["C_over_D_mean"] = statistics.mean(ratios)
        row["C_over_D_max"] = max(ratios)
    rows.append(row)
out["load1"] = rows
p1 = [r for r in rows if r["b"] <= 32 and "C_over_D_max" in r]
out["P1"] = {"max_C_over_D_b_le_32": max((r["C_over_D_max"] for r in p1), default=None)}
out["P1"]["pass"] = bool(p1) and all(abs(x - 1) <= 0.03 for r in p1 for k, v in r.items() if k.startswith("C_over_D_") and isinstance(v, list) for x in v)
p2 = [host_fraction(load(f"l1_C_{rep}"), "b128") for rep in (1, 2) if load(f"l1_C_{rep}")]
out["P2"] = {"runs": p2, "pass": bool(p2) and all(x["fraction"] <= 0.5 for x in p2)}
out["host_fraction_all_b"] = {
    f"b{b}": [host_fraction(load(f"l1_C_{rep}"), f"b{b}")["fraction"] for rep in (1, 2) if load(f"l1_C_{rep}")] for b in (1, 8, 32, 128)
}
# ---- 负载 3：P3
p3 = []
for rep in (1, 2):
    c, d0, d1 = load(f"l3_C_{rep}"), load(f"l3_D_{rep}_0"), load(f"l3_D_{rep}_1")
    if c and d0 and d1:
        cs = [step_ms(c, "b128", "A"), step_ms(c, "b128", "B")]
        ds = [step_ms(d0, "b128", "A"), step_ms(d1, "b128", "B")]
        p3.append({"C": cs, "D": ds, "C_over_D": [cs[i] / ds[i] for i in range(2)], "host": host_fraction(c, "b128")})
out["P3"] = {"runs": p3, "pass": bool(p3) and all(x >= 1.03 for r in p3 for x in r["C_over_D"])}
# ---- P3b：每处理完单元 A 的一步，引擎线程再空转 8 ms
p3b = []
for rep in (1, 2):
    c, d0, d1 = load(f"l3x_C_{rep}"), load(f"l3x_D_{rep}_0"), load(f"l3x_D_{rep}_1")
    if c and d0 and d1:
        cs = [step_ms(c, "b128", "A"), step_ms(c, "b128", "B")]
        ds = [step_ms(d0, "b128", "A"), step_ms(d1, "b128", "B")]
        p3b.append({"C": cs, "D": ds, "C_over_D": [cs[i] / ds[i] for i in range(2)]})
out["P3b"] = {"runs": p3b, "pass": bool(p3b) and all(r["C_over_D"][1] >= 1.03 for r in p3b)}
# ---- 负载 2：P4。l2_B_<n> 是正对照：两个单元轮流调会阻塞的原样 step_fn
p4 = []
for rep in (1, 2, "B_1"):
    if rep == "B_1":
        c, ref = load("l2_B_1"), load("l2_ref_1")
    else:
        c, ref = load(f"l2_C_{rep}"), load(f"l2_ref_{rep}")
    if not (c and ref):
        continue
    run = c["runs"][0]
    a_first = run["units"]["A"]["token_marks"][0]  # A 的 prefill 到这里结束
    marks = run["units"]["B"]["token_marks"]
    during = [1000 * (y - x) for x, y in zip(marks, marks[1:]) if y <= a_first]
    after = [1000 * (y - x) for x, y in zip(marks, marks[1:]) if x > a_first]
    ref_marks = ref["runs"][0]["units"]["B"]["token_marks"]
    ref_steps = [1000 * (y - x) for x, y in zip(ref_marks, ref_marks[1:])]
    same_span = ref_steps[: len(during)] if during else ref_steps

    def p90(v):
        return statistics.quantiles(v, n=10)[-1] if len(v) >= 2 else None

    p4.append({
        "run": f"l2_C_{rep}" if rep != "B_1" else "l2_B_1（正对照：阻塞的循环）",
        "A_prefill_seconds": a_first, "B_steps_during": len(during),
        "B_during_ms_median": statistics.median(during) if during else None, "B_during_ms_p90": p90(during), "B_during_ms_max": max(during) if during else None,
        "B_after_ms_median": statistics.median(after) if after else None,
        "B_alone_ms_median": statistics.median(same_span), "B_alone_ms_p90": p90(same_span), "B_alone_ms_max": max(same_span),
        "p90_ratio": (p90(during) / p90(same_span)) if during and p90(same_span) else None,
    })
main_runs = [r for r in p4 if not r["run"].startswith("l2_B")]
control = [r for r in p4 if r["run"].startswith("l2_B")]
out["P4"] = {
    "runs": p4,
    "pass": bool(main_runs) and all(r["p90_ratio"] is not None and abs(r["p90_ratio"] - 1) <= 0.10 for r in main_runs),
    # 正对照翻了 = A 做 prefill 期间 B 一步也没走成（这时算不出 p90 的比值），或者 p90 比单独跑时大 10% 以上
    "positive_control_flips": bool(control)
    and all(r["B_steps_during"] == 0 or (r["p90_ratio"] is not None and r["p90_ratio"] > 1.10) for r in control),
}
# ---- 频率、功耗
out["nvml"] = {p.stem[5:]: nvml(p.stem[5:]) for p in sorted(D.glob("nvml_*.csv"))}
json.dump(out, open(D / "report.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
