"""小测试 2 第 4 部分的汇总：t2_layout_speed.sh 的 8 次运行，按“排列 × KV 显存定容方式”出每步毫秒数。不用 GPU。

每次运行的每步时间来自 tests/time_decode_steps.py（每个行数跑两遍、取第二遍，总墙钟时间 ÷ 256 步）。
另从 nvml_<名字>.csv 取这次运行里 GPU 利用率 ≥ 50% 的采样点的频率、功耗中位数，和显存用量的最大值。

用法：python t2_layout_speed_report.py <输出目录>
"""
import csv
import json
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1])
names = ["default_ext", "lbhnc_ext", "default_fix", "lbhnc_fix"]
label = {"default_ext": "默认排列，KV 按需扩", "lbhnc_ext": "LBHNC，KV 按需扩", "default_fix": "默认排列，KV 定死 8 GiB", "lbhnc_fix": "LBHNC，KV 定死 8 GiB"}
rows = {}
nvml = {}
for name in names:
    for rep in (1, 2):
        f = D / f"{name}_{rep}.json"
        if not f.exists():
            continue
        for r in json.load(open(f))["rows"]:
            rows.setdefault(name, {}).setdefault(r["batch"], []).append(r["ms_per_step"])
        busy = []
        for line in csv.reader(open(D / f"nvml_{name}_{rep}.csv")):
            if len(line) < 6:
                continue
            mhz, watt, temp, util, mem = (float(x.strip().split()[0]) for x in line[1:6])
            if util >= 50:
                busy.append((mhz, watt, temp, mem))
        if busy:
            nvml[f"{name}_{rep}"] = {
                "MHz 中位数": statistics.median(b[0] for b in busy), "W 中位数": statistics.median(b[1] for b in busy),
                "温度最高": max(b[2] for b in busy), "显存最多 MiB": max(b[3] for b in busy), "采样点": len(busy),
            }
batches = sorted({b for v in rows.values() for b in v})
print("每步毫秒数（两次运行的值）")
for name in names:
    if name in rows:
        print(f"  {label[name]:24s} " + "  ".join(f"b={b}: " + " / ".join(f"{x:.2f}" for x in rows[name][b]) for b in batches))


def ratio(a, b):
    out = []
    for batch in batches:
        x, y = statistics.mean(rows[a][batch]), statistics.mean(rows[b][batch])
        out.append(f"b={batch}: {x / y:.3f}")
    return "  ".join(out)


if all(n in rows for n in names):
    print("比值（两次运行取平均以后相除；分母是斜杠后面那一种）")
    print("  LBHNC ÷ 默认排列（KV 按需扩）      ", ratio("lbhnc_ext", "default_ext"))
    print("  LBHNC ÷ 默认排列（KV 定死 8 GiB）   ", ratio("lbhnc_fix", "default_fix"))
    print("  定死 8 GiB ÷ 按需扩（默认排列）     ", ratio("default_fix", "default_ext"))
    print("  定死 8 GiB ÷ 按需扩（LBHNC）        ", ratio("lbhnc_fix", "lbhnc_ext"))
    print("同一种组合两次运行之间的差（第 2 次 ÷ 第 1 次）")
    for name in names:
        print(f"  {label[name]:24s} " + "  ".join(f"b={b}: {rows[name][b][1] / rows[name][b][0]:.3f}" for b in batches if len(rows[name][b]) == 2))
print("每次运行里 GPU 忙的时候的频率、功耗")
for key, v in nvml.items():
    print(f"  {key:16s} {v}")
