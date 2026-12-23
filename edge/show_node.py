#!/usr/bin/env python3
"""show_node.py - ONNX 안에서 이름에 어떤 문자열이 들어간 노드의 앞뒤 연결을 보여 준다 (읽기 전용).

사용:
  python3 show_node.py movinet_a0_int8_conv.onnx "b1_l0/res/res.0/AveragePool"
  python3 show_node.py movinet_a0_int8_conv.onnx "Constant_25"   # 상수가 어디로 가는지

각 노드에 대해 입력을 만든 노드(앞)와 출력을 쓰는 노드(뒤)를 2단계까지 보여 준다.
"""
import sys
import onnx


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    model = onnx.load(sys.argv[1], load_external_data=False)
    key = sys.argv[2]
    g = model.graph
    prod = {}      # 텐서 이름 -> 만든 노드
    cons = {}      # 텐서 이름 -> 쓰는 노드들
    for n in g.node:
        for o in n.output:
            prod[o] = n
        for i in n.input:
            cons.setdefault(i, []).append(n)
    inits = {t.name for t in g.initializer}

    def label(n):
        return f"{n.op_type}  {n.name}"

    def up(n, depth, pad):
        for i in n.input:
            if not i:
                continue
            p = prod.get(i)
            if p is None:
                print(f"{pad}<- ({'가중치/상수' if i in inits else '입력'}) {i}")
            else:
                print(f"{pad}<- {label(p)}")
                if depth > 1:
                    up(p, depth - 1, pad + "    ")

    def down(n, depth, pad):
        for o in n.output:
            for c in cons.get(o, []):
                print(f"{pad}-> {label(c)}")
                if depth > 1:
                    down(c, depth - 1, pad + "    ")

    hits = [n for n in g.node if key in n.name or any(key in o for o in n.output)]
    if not hits:
        print("일치하는 노드가 없습니다:", key)
        return
    for n in hits[:10]:
        print("=" * 60)
        print("노드:", label(n))
        for a in n.attribute:
            if a.name in ("kernel_shape", "strides", "pads", "count_include_pad", "ceil_mode"):
                print("  속성", a.name, onnx.helper.get_attribute_value(a))
        print("[앞]")
        up(n, 2, "  ")
        print("[뒤]")
        down(n, 2, "  ")
    if len(hits) > 10:
        print(f"... 일치 {len(hits)}개 중 10개만 표시")


if __name__ == "__main__":
    main()
