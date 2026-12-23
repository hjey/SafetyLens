#!/usr/bin/env python3
"""
ONNX 모델의 구조를 사람이 읽을 수 있게 출력한다. (읽기 전용: 모델을 바꾸지 않는다)

무엇을 보여 주나:
  1) 노드 수, 연산 종류별 개수, 파라미터(가중치) 수, 입력과 출력의 모양
  2) Conv 노드의 분류: 공간(1xkxk), 시간(kx1x1), 점별(1x1x1), 일반 3D, 그리고 깊이별(depthwise) 여부
  3) 활성화 함수와 Squeeze-Excitation(SE) 흔적이 있는지 (연산 이름으로만 판단)
  4) (--nodes) 모델의 모든 노드를 순서대로: 번호, 연산, 출력 모양, Conv 상세

왜 만들었나:
  TensorRT가 노드를 합쳐서 층(layer)으로 줄이는지, INT8로 민감한 연산(HardSwish, Sigmoid 등)이
  있는지를 알려면 "원래 모델이 어떤 노드로 이루어졌는지"를 먼저 알아야 한다.

사용:
  python3 inspect_model.py movinet_a0_folded.onnx
  python3 inspect_model.py movinet_a0_folded.onnx --nodes
  python3 inspect_model.py movinet_a0_folded.onnx --nodes --csv structure_folded.csv

주의:
  - 이 스크립트의 분석 부분은 가짜 데이터로 시험했지만, onnx 파일을 읽는 부분(load)은
    작성 환경에 onnx 패키지가 없어 실제 모델로 실행해 보지 못했다. 오류가 나면 출력을 알려 달라.
  - 출력 모양은 onnx의 shape inference 결과다. 알 수 없으면 '?'로 표시한다.
"""
import argparse
import csv
import sys
from collections import Counter


# ---------------------------------------------------------------- 읽기 (onnx 필요)
def load(path):
    import numpy as np  # noqa: F401  (onnx가 내부에서 쓴다)
    import onnx
    from onnx import shape_inference

    model = onnx.load(path)
    try:
        inferred = shape_inference.infer_shapes(model)
    except Exception as e:  # 모양 추정 실패해도 구조는 보여 준다
        print(f"[경고] shape inference 실패: {e}", file=sys.stderr)
        inferred = model
    g = inferred.graph

    def dims(t):
        out = []
        for d in t.type.tensor_type.shape.dim:
            out.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
        return out

    shapes = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.type.HasField("tensor_type"):
            shapes[vi.name] = dims(vi)
    inits = {i.name: list(i.dims) for i in g.initializer}

    nodes = []
    for n in g.node:
        attrs = {}
        for a in n.attribute:
            if a.name in ("kernel_shape", "strides", "pads", "dilations", "group"):
                attrs[a.name] = list(a.ints) if a.ints else a.i
        nodes.append({"op": n.op_type, "name": n.name, "inputs": list(n.input),
                      "outputs": list(n.output), "attrs": attrs})

    io = {"inputs": [(i.name, shapes.get(i.name, ["?"])) for i in g.input if i.name not in inits],
          "outputs": [(o.name, shapes.get(o.name, ["?"])) for o in g.output]}
    return nodes, shapes, inits, io


# ---------------------------------------------------------------- 분석 (순수 파이썬)
def prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def conv_info(node, inits):
    """Conv 하나의 입출력 채널, 커널, 그룹, 파라미터 수, 종류를 구한다."""
    w = inits.get(node["inputs"][1]) if len(node["inputs"]) > 1 else None
    if not w:
        return None
    group = node["attrs"].get("group", 1) or 1
    k = node["attrs"].get("kernel_shape") or w[2:]
    out_ch, in_per_group = w[0], w[1]
    in_ch = in_per_group * group
    params = prod(w)
    if len(node["inputs"]) > 2 and node["inputs"][2] in inits:
        params += prod(inits[node["inputs"][2]])
    depthwise = group > 1 and group == in_ch
    if all(x == 1 for x in k):
        orient = "점별(1x1x1)"
    elif len(k) == 3 and k[0] == 1 and k[1] > 1:
        orient = "공간(1xkxk)"
    elif len(k) == 3 and k[0] > 1 and k[1] == 1 and k[2] == 1:
        orient = "시간(kx1x1)"
    else:
        orient = "일반"
    kind = ("깊이별 " if depthwise else "") + orient
    return {"in": in_ch, "out": out_ch, "k": "x".join(str(x) for x in k), "group": group,
            "params": params, "kind": kind}


def summarize(nodes, shapes, inits, io):
    ops = Counter(n["op"] for n in nodes)
    total_params = sum(prod(s) for s in inits.values())
    convs = []
    for idx, n in enumerate(nodes):
        if n["op"] == "Conv":
            ci = conv_info(n, inits)
            if ci:
                ci["idx"] = idx
                ci["out_shape"] = shapes.get(n["outputs"][0], ["?"])
                convs.append(ci)
    kinds = Counter(c["kind"] for c in convs)
    conv_params = sum(c["params"] for c in convs)

    acts = [a for a in ("Relu", "Clip", "HardSwish", "HardSigmoid", "Sigmoid", "Swish", "Gelu", "LeakyRelu")
            if ops.get(a)]
    se_hint = bool(ops.get("GlobalAveragePool") or ops.get("ReduceMean")) and \
        bool(ops.get("Sigmoid") or ops.get("HardSigmoid")) and bool(ops.get("Mul"))
    return {"ops": ops, "total_params": total_params, "convs": convs, "kinds": kinds,
            "conv_params": conv_params, "acts": acts, "se_hint": se_hint, "n": len(nodes), "io": io}


def fmt_shape(s):
    return "(" + ",".join(str(x) for x in s) + ")"


def print_summary(s):
    print(f"노드 수: {s['n']}")
    for name, shp in s["io"]["inputs"]:
        print(f"입력: {name} {fmt_shape(shp)}")
    for name, shp in s["io"]["outputs"]:
        print(f"출력: {name} {fmt_shape(shp)}")
    print(f"전체 파라미터(가중치 값의 개수): {s['total_params']:,}")
    print("\n연산 종류별 개수 (많은 순):")
    for op, c in s["ops"].most_common():
        print(f"  {op:<22}{c:>5}")
    print(f"\nConv 노드 {len(s['convs'])}개 (파라미터 {s['conv_params']:,}개, 전체의 "
          f"{(100 * s['conv_params'] / s['total_params']) if s['total_params'] else 0:.1f}%)")
    for kind, c in s["kinds"].most_common():
        print(f"  {kind:<20}{c:>5}")
    print("\n활성화 함수 연산:", ", ".join(s["acts"]) if s["acts"] else "(이름이 알려진 활성화 연산 없음)")
    print("Squeeze-Excitation 흔적(전역 평균 + Sigmoid 계열 + Mul):", "있음" if s["se_hint"] else "없음")
    if "HardSwish" in s["ops"] or s["se_hint"]:
        print("  -> 참고: MoViNet 원 구조는 HardSwish와 SE를 쓰고, TensorFlow 팀의 양자화용 변형은 "
              "이를 ReLU6 대체와 SE 제거로 바꿨다고 한다. 우리 모델이 어느 쪽인지 위 결과로 판단할 것.")


def node_rows(nodes, shapes, inits):
    rows = []
    for idx, n in enumerate(nodes):
        shp = fmt_shape(shapes.get(n["outputs"][0], ["?"])) if n["outputs"] else ""
        note = ""
        if n["op"] == "Conv":
            ci = conv_info(n, inits)
            if ci:
                note = f"{ci['kind']} {ci['k']} {ci['in']}->{ci['out']} g={ci['group']} 파라미터 {ci['params']:,}"
        elif n["op"] == "Pad":
            note = "패딩(합치기 대상)"
        rows.append([idx, n["op"], (n["name"] or "")[-40:], shp, note])
    return rows


def print_nodes(rows):
    print("\n번호  연산                 출력 모양                  비고")
    for r in rows:
        print(f"{r[0]:>4}  {r[1]:<20} {r[3]:<26} {r[4]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path")
    ap.add_argument("--nodes", action="store_true", help="모든 노드를 순서대로 출력")
    ap.add_argument("--csv", help="노드 표를 CSV로 저장")
    a = ap.parse_args()

    nodes, shapes, inits, io = load(a.onnx_path)
    s = summarize(nodes, shapes, inits, io)
    print_summary(s)
    rows = node_rows(nodes, shapes, inits)
    if a.nodes:
        print_nodes(rows)
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")  # \r\n이 아니라 \n (awk 출력이 깨지지 않도록)
            w.writerow(["idx", "op", "name", "out_shape", "note"])
            w.writerows(rows)
        print(f"\nCSV 저장: {a.csv}")


if __name__ == "__main__":
    main()
