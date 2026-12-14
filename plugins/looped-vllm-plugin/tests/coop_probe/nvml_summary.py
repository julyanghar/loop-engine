"""每次运行里两张卡忙的时候（利用率 ≥ 50%）的频率、功耗中位数。读 common.sh 的 start_watch 写的 nvml_<名字>.csv。

用法：python nvml_summary.py <目录> [名字前缀]
"""
import csv
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
for p in sorted(D.glob(f"nvml_{prefix}*.csv")):
    per = {}
    for line in csv.reader(open(p)):
        if len(line) < 7:
            continue
        try:
            idx = line[1].strip()
            mhz, watt, temp, util = (float(x.strip().split()[0]) for x in line[2:6])
        except ValueError:
            continue
        per.setdefault(idx, {"all": 0, "busy": []})
        per[idx]["all"] += 1
        if util >= 50:
            per[idx]["busy"].append((mhz, watt, temp))
    parts = []
    for idx, v in sorted(per.items()):
        if v["busy"]:
            parts.append(
                f"GPU {idx}: {statistics.median(b[0] for b in v['busy']):.0f} MHz, {statistics.median(b[1] for b in v['busy']):.0f} W, "
                f"最高 {max(b[2] for b in v['busy']):.0f}°C（忙的采样点 {len(v['busy'])}/{v['all']}）"
            )
        else:
            parts.append(f"GPU {idx}: 没有利用率 ≥ 50% 的采样点（共 {v['all']} 个）")
    print(f"{p.stem[5:]:28s} " + "；".join(parts))
