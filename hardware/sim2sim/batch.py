"""Resumable workstation-only evaluation of one selected V3 export."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import asdict
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import tempfile

from .terrain import ALIASES, LEVELS, SPLITS, TERRAINS, resolve_run


def add_args(parser):
    parser.add_argument("--terrains", nargs="+", choices=(*TERRAINS, *ALIASES), default=TERRAINS)
    parser.add_argument("--levels", nargs="+", type=int, choices=range(LEVELS), default=range(LEVELS))
    parser.add_argument("--variants", nargs="+", type=int, help="默认覆盖训练配置中的全部布局")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--map-seed", type=int)
    parser.add_argument("--navigation-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--lifecycle", choices=("full", "walk"), default="full")
    parser.add_argument("--dry-run", action="store_true", help="仅列计划，无需导出模型，不写文件")


def plan(args):
    terrains = [ALIASES.get(t, t) for t in args.terrains]
    for values in (terrains, args.levels, args.navigation_seeds, args.variants or []):
        if len(values) != len(set(values)):
            raise ValueError("重复的地形、难度、布局或种子会造成重复计数")
    if any(not 0 <= seed < 2**63 for seed in args.navigation_seeds):
        raise ValueError("导航种子须为非负的 63 位整数")
    jobs = []
    for terrain in terrains:
        cfg, _ = resolve_run(terrain, None, None)
        variants = args.variants or range(cfg["variants"])
        seed = cfg["map_seed"] if args.map_seed is None else args.map_seed
        if seed < 0 or any(v not in range(cfg["variants"]) for v in variants):
            raise ValueError(f"{terrain} 的布局或地图种子无效")
        for level, variant, nav in product(args.levels, variants, args.navigation_seeds):
            jobs.append(dict(terrain=terrain, level=level, variant=variant, split=args.split,
                             map_seed=seed, navigation_seed=nav, lifecycle=args.lifecycle,
                             envelope="parkour", cap=1.5, max_walk_seconds=cfg["timeout"]))
    layouts = sorted({j["variant"] for j in jobs})
    maps = sorted({j["map_seed"] for j in jobs})
    print(f"{args.split} / {args.lifecycle}  {len(terrains)} 类  {len(jobs)} 场  "
          f"难度 {list(args.levels)}  布局 {layouts}  地图种子 {maps}  导航种子 {args.navigation_seeds}", flush=True)
    print(" ".join(terrains), flush=True)
    return jobs


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def _output(path, encoding="utf-8"):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        with tmp.open("w", newline="", encoding=encoding) as stream:
            yield stream
        tmp.replace(path)


def _csv(path, rows):
    with _output(path, "utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _validate(job, result, abi):
    route = result["route"]
    if (any(result[k] != job[k] for k in ("terrain", "level", "lifecycle"))
            or any(route[k] != job[k] for k in ("split", "variant", "map_seed", "navigation_seed"))
            or route["indoor_enclosure"] or result["envelope_mode"] != job["envelope"]
            or result["planner_name"] != "planner" or result["abi"] != abi
            or result["native_cpp_loop"] != (job["lifecycle"] == "full")
            or type(result["success"]) is not bool or not result["training_outcome"]):
        raise ValueError("仿真输出与本场模型、地形或判定规则不符")


def _row(job, record):
    r = record.get("result", {})
    status = "error" if "error" in record else "done" if r else "pending"
    training = r.get("training_outcome")
    deploy = r.get("success")
    reason = ""
    if status == "done" and not deploy:
        reason = r["stop_reason"]
        if reason in ("cycle_complete", "parked_quiet"):
            reason = "parking_or_final_checks"
    return dict(**job, status=status, training_outcome=training, flow_pass=deploy,
                both_pass=deploy and training == "success", flow_failure=reason,
                park_status=r.get("park_status"), stop_reason=r.get("stop_reason"),
                motion_detail=r.get("motion_detail"), final_goal_dist_m=r.get("final_goal_dist_m"),
                waypoints_reached=r.get("waypoints_reached"), waypoints_total=r.get("waypoints_total"),
                max_tilt_deg=r.get("max_tilt_deg"), error=record.get("error"))


def _summary(terrain, level, rows):
    done = [r for r in rows if r["status"] == "done"]
    counts = Counter(r["status"] for r in rows)
    stats = dict(terrain=terrain, level=level, planned=len(rows), evaluated=len(done),
                 errors=counts["error"], pending=counts["pending"])
    for key, count in (
        ("training", sum(r["training_outcome"] == "success" for r in done)),
        ("flow", sum(r["flow_pass"] for r in done)),
        ("parking", sum(r["park_status"] == "observed_quiet" for r in done)),
        ("both", sum(r["both_pass"] for r in done)),
    ):
        stats[key + "_passed"] = count
        stats[key + "_pct"] = round(100 * count / len(done), 2) if done else None
    for key in ("training_outcome", "flow_failure", "park_status"):
        dist = Counter(r[key] for r in done if r[key] and r[key] != "success")
        stats[key + "_counts"] = json.dumps(dist, ensure_ascii=False, sort_keys=True)
    return stats


def _overview(root, jobs, summaries):
    levels = sorted({j["level"] for j in jobs})
    items = {(s["terrain"], s["level"]): s for s in summaries}
    total = items["all", "all"]
    headings = ["地形", "有效/计划", "训练通关", "流程通过", "停车", "两项均过", *[f"L{i}" for i in levels]]

    def pct(item, key):
        n = item[key + "_pct"]
        return "—" if n is None else f"{n:g}%"

    with _output(root / "report.md") as stream:
        def line(text):
            print(text, file=stream)

        line(f"# MuJoCo 批量验收 · {jobs[0]['split']} · {jobs[0]['lifecycle']}\n")
        line(f"共 {total['planned']} 场，有效 {total['evaluated']} 场，报错 {total['errors']} 场，"
             f"待运行 {total['pending']} 场。百分比只统计有效场次。\n")
        line("难度列显示同时满足训练通关与部署流程的比例。横线表示暂无有效结果。\n")
        line("| " + " | ".join(headings) + " |")
        line("|---|" + "---:|" * (len(headings)-1))
        for t in dict.fromkeys(["all", *(j["terrain"] for j in jobs)]):
            s = items[t, "all"]
            cells = ["总计" if t == "all" else t, f"{s['evaluated']}/{s['planned']}"]
            cells.extend(pct(s, k) for k in ("training", "flow", "parking", "both"))
            cells.extend(pct(items[t, level], "both") for level in levels)
            line("| " + " | ".join(cells) + " |")
        line("\n## 未通过原因\n")
        for label, field in [("训练判定", "training_outcome_counts"), ("部署流程", "flow_failure_counts")]:
            counts = Counter(json.loads(total[field]))
            causes = "、".join(f"{k}（{v} 场）" for k, v in counts.most_common()) or "无"
            line(f"- {label}  {causes}")
        line("\n[逐场明细](trials.csv) · [分组统计](summary.csv) · [模型与场景配置](manifest.json)")


def report(root, jobs, records):
    rows = [dict(trial=f"{i:05}.json", **_row(job, records.get(i, {}))) for i, job in enumerate(jobs)]
    groups = defaultdict(list)
    for row in rows:
        for terrain in ("all", row["terrain"]):
            for level in ("all", row["level"]):
                groups[terrain, level].append(row)
    summaries = [_summary(t, l, group) for (t, l), group in groups.items()]
    _csv(root / "trials.csv", rows)
    _csv(root / "summary.csv", summaries)
    _overview(root, jobs, summaries)
    return summaries[0]


def run(work, folder, pin, jobs, code, check_current, write_json):
    from inference.runtime import ABI
    from .supervisor import run_onboard_sim2sim

    manifest = dict(model=pin, code=code, python=platform.python_version(), jobs=jobs,
                    versions={name: version(name) for name in
                              ("numpy", "torch", "trimesh", "scipy", "mujoco", "onnxruntime")})
    key = _digest(manifest)
    root = work / "batch" / key[:20]
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("批次清单不匹配，停止续跑")
    else:
        write_json(path, manifest)
    print("本地报告", root, flush=True)
    records = {}
    for i, job in enumerate(jobs):
        path = root / f"{i:05}.json"
        if path.exists():
            item = json.loads(path.read_text())
            if (item["batch"] != key or item["settings"] != job or
                    item["checksum"] != _digest(item["record"])):
                raise ValueError(f"记录损坏或与当前场景不符 {path}")
            if "result" in item["record"]:
                _validate(job, item["record"]["result"], ABI)
                records[i] = item["record"]

    print(f"已完成 {len(records)} 场，待运行 {len(jobs)-len(records)} 场", flush=True)
    if len(records) < len(jobs) and jobs[0]["lifecycle"] == "full":
        from .native_slot import load_native_sim_lib
        load_native_sim_lib()
    check_current()
    try:
        for i, job in enumerate(jobs):
            if i in records:
                continue
            try:
                result = asdict(run_onboard_sim2sim(folder, **job))
                _validate(job, result, ABI)
                record = {"result": result}
                _digest(record)  # Reject non-finite measurements before writing.
                outcome = f"{result['training_outcome']} / {result['stop_reason']} / {result['park_status']}"
            except (ValueError, RuntimeError, FloatingPointError, OverflowError) as exc:
                outcome = f"{type(exc).__name__} {exc}"
                record = {"error": outcome}
            check_current()
            write_json(root / f"{i:05}.json",
                       dict(batch=key, settings=job, record=record, checksum=_digest(record)))
            records[i] = record
            print(f"[{i+1}/{len(jobs)}] {job['terrain']} L{job['level']} V{job['variant']} "
                  f"seed={job['navigation_seed']}  {outcome}", flush=True)
            if len(records) % 16 == 0:
                report(root, jobs, records)
    finally:
        total = report(root, jobs, records)
    n = total["evaluated"]
    print(f"有效 {n}/{len(jobs)}  错误 {total['errors']}  训练通关 {total['training_passed']}  "
          f"流程通过 {total['flow_passed']}  停车 {total['parking_passed']}  两项均通过 {total['both_passed']}")
    if total["errors"] or total["pending"]:
        return 2
    return 0 if total["both_passed"] == n else 1
