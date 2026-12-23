"""탐색 결과 요약: windows.csv(eval_clips.py --windows 의 출력) + conditions.xlsx(또는 csv) 를 합쳐서
클립별 최대 창 확률, 연속 창 길이(홀드), 조건별 요약을 한 번에 뽑는다. (12/16)

사용법 (맥 등 openpyxl 이 있는 곳에서; Jetson 에서 windows.csv 만 복사해 오면 된다):
    python3 explore_report.py --windows eval_win_fp32_new/windows.csv --conditions conditions.xlsx
선택: --theta 0.1,0.2,0.3   --out explore_report.csv   --set explore|old|final|all (기본 all)

읽는 법:
  max_p        : 클립 안 모든 2초 창 중 가장 큰 p(lighting fire)
  run@θ        : p >= θ 인 창이 끊기지 않고 이어진 최대 개수 (N 값의 근거. 창 간격 0.5초)
  묶음 요약    : 조명(light), 초 종류(candle_type), 초 위치(candle_pos), 화력(flame_subj), 세트별
세트 구분(클립 번호): 100 미만 = old(기존 30), 100번대 = explore(탐색/튜닝), 200번대 = final(최종 평가).
이 스크립트는 통계 검정을 하지 않는다. 개수가 적을 때는 개수와 중앙값을 그대로 보고 판단한다.
idle 클립의 오탐 칸은 '쉬운 부정 예시'가 많으면 의미가 약하다 (5분 부정 영상으로 따로 본다).
"""
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


def clip_set(stem):
    m = re.match(r"[a-zA-Z]+_(\d+)", stem)
    n = int(m.group(1)) if m else -1
    return "final" if n >= 200 else ("explore" if n >= 100 else "old")


def read_conditions(path):
    """{클립 이름(확장자 없음): {열: 값}} — xlsx 는 모든 시트에서 'clip' 머리글이 있는 것을 읽는다."""
    path = Path(path)
    rows = {}
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("clip"):
                    rows[Path(r["clip"]).stem] = r
        return rows
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise SystemExit("openpyxl 이 필요합니다:  python3 -m pip install openpyxl   (또는 conditions 를 csv 로 저장해서 쓰세요)")
    wb = load_workbook(path, data_only=True)
    for ws in wb:
        it = ws.iter_rows(values_only=True)
        head = next(it, None)
        if not head or "clip" not in head:
            continue
        for vals in it:
            r = {h: ("" if v is None else str(v)) for h, v in zip(head, vals) if h}
            if r.get("clip"):
                rows[Path(r["clip"]).stem] = r
    return rows


def read_windows(path):
    per = defaultdict(list)          # 클립 -> [(t, p)]
    kind = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stem = Path(r["clip"]).stem
            per[stem].append((float(r["t_start_s"]), float(r["p_lighting_fire"])))
            kind[stem] = r.get("class", "")
    for v in per.values():
        v.sort()
    return per, kind


def longest_run(ps, theta):
    best = cur = 0
    for p in ps:
        cur = cur + 1 if p >= theta else 0
        best = max(best, cur)
    return best


def fmt(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--conditions", default=None, help="conditions.xlsx 또는 csv (없으면 조건별 요약 생략)")
    ap.add_argument("--theta", default="0.1,0.2,0.3")
    ap.add_argument("--out", default="explore_report.csv")
    ap.add_argument("--set", default="all", choices=["all", "old", "explore", "final"])
    a = ap.parse_args()
    thetas = [float(x) for x in a.theta.split(",")]
    per, kind = read_windows(a.windows)
    cond = read_conditions(a.conditions) if a.conditions else {}

    rows = []
    for stem in sorted(per):
        st = clip_set(stem)
        if a.set != "all" and st != a.set:
            continue
        ts, ps = zip(*per[stem])
        mx = max(ps)
        c = cond.get(stem, {})
        row = {"clip": stem, "class": kind.get(stem) or stem.split("_")[0], "set": st,
               "light": c.get("light", ""), "candle_type": c.get("candle_type", ""),
               "candle_pos": c.get("candle_pos", ""), "flame": c.get("flame_subj", ""),
               "max_p": mx, "t_at_max": ts[ps.index(mx)]}
        for th in thetas:
            row[f"run@{th:g}"] = longest_run(ps, th)
        rows.append(row)
    if not rows:
        raise SystemExit("조건에 맞는 클립이 없습니다 (--set 값이나 windows.csv 를 확인하세요)")

    cols = ["clip", "class", "set", "light", "candle_type", "candle_pos", "flame", "max_p", "t_at_max"] + [f"run@{t:g}" for t in thetas]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r[c]) for c in cols])

    fire = [r for r in rows if r["class"] == "fire"]
    idle = [r for r in rows if r["class"] != "fire"]
    print(f"\n[클립별] fire {len(fire)}개 (전체는 {a.out})")
    print("clip, set, light, candle, pos, flame, max_p, 최대시각(s), " + ", ".join(f"run@{t:g}" for t in thetas))
    for r in fire:
        print(", ".join([r["clip"], r["set"], r["light"], r["candle_type"], r["candle_pos"], r["flame"], fmt(r["max_p"]),
                         fmt(r["t_at_max"], 2)] + [str(r[f"run@{t:g}"]) for t in thetas]))

    t0 = thetas[0]
    t1 = thetas[1] if len(thetas) > 1 else thetas[0]

    def summarize(key):
        g = defaultdict(list)
        for r in fire:
            g[r[key] or "(미기록)"].append(r)
        print(f"\n[{key} 별 요약, fire]  n, 최대p 중앙값, 최대p>={t0:g}, >={t1:g}, run@{t0:g}>=2, >=3")
        for k, v in sorted(g.items()):
            m = [r["max_p"] for r in v]
            print(f"  {k}: n={len(v)}, 중앙값={statistics.median(m):.3f}, "
                  f">={t0:g}: {sum(x >= t0 for x in m)}, >={t1:g}: {sum(x >= t1 for x in m)}, "
                  f"run>=2: {sum(r[f'run@{t0:g}'] >= 2 for r in v)}, run>=3: {sum(r[f'run@{t0:g}'] >= 3 for r in v)}")

    if fire:
        for key in ("set", "light", "candle_type", "candle_pos", "flame"):
            if any(r[key] for r in fire) or key == "set":
                summarize(key)

    if idle:
        print(f"\n[idle {len(idle)}개] 오탐: 최대 p 가 θ 이상인 클립 수 / 연속 N창 이상인 클립 수 (idle 이 쉬우면 의미 약함)")
        for th in thetas:
            n1 = sum(r["max_p"] >= th for r in idle)
            n2 = sum(r[f"run@{th:g}"] >= 2 for r in idle)
            n3 = sum(r[f"run@{th:g}"] >= 3 for r in idle)
            print(f"  θ={th:g}: 최대p>=θ {n1}/{len(idle)}, run>=2 {n2}, run>=3 {n3}")
        print(f"  idle 최대 p: 중앙값 {statistics.median([r['max_p'] for r in idle]):.3f}, 최댓값 {max(r['max_p'] for r in idle):.3f}")

    print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
