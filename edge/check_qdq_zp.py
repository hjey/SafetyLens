"""QDQ ONNX 의 영점(zero-point)과 Q/DQ 구성을 읽기만 한다 (파일을 바꾸지 않는다).

왜: TensorRT 는 Q/DQ 를 INT8 정수 연산으로 묶어 실행하는데, 문서는 '대칭(영점 0)' 방식을 전제로 설명한다.
    활성값 영점이 0 이 아니면 TRT 가 기대와 다르게 처리할 수 있어, 엔진을 만들기 전에 확인한다.
    (영점이 0 이어야만 한다는 것은 아직 확인하지 못했다. 이 스크립트는 사실만 보여 준다.)

사용:  python3 check_qdq_zp.py movinet_a0_int8.onnx
출력:  QuantizeLinear / DequantizeLinear 개수, 영점 자료형, 0 이 아닌 영점 개수(가중치/활성값 구분), 눈금(scale) 범위.
"""
import sys
from collections import Counter

import numpy as np
import onnx
from onnx import numpy_helper


def main(path):
    m = onnx.load(path)
    g = m.graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:                      # Constant 노드로 들어간 값도 읽는다
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    init[n.output[0]] = numpy_helper.to_array(a.t)
    ops = Counter(n.op_type for n in g.node)
    print(f"모델: {path}\n노드 {len(g.node)}개, Q {ops['QuantizeLinear']}개, DQ {ops['DequantizeLinear']}개")

    # 가중치 쪽 DQ 는 입력이 initializer, 활성값 쪽 Q/DQ 는 입력이 다른 노드의 출력
    stat = {"가중치": [], "활성값": []}
    dtypes = Counter()
    for n in g.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        kind = "가중치" if (n.op_type == "DequantizeLinear" and n.input[0] in init) else "활성값"
        sc = init.get(n.input[1])
        zp = init.get(n.input[2]) if len(n.input) > 2 else None
        dtypes[(kind, str(zp.dtype) if zp is not None else "영점 없음(=0)")] += 1
        stat[kind].append((n.name, sc, zp))

    for kind, lst in stat.items():
        nz = [(nm, zp) for nm, sc, zp in lst if zp is not None and np.any(zp != 0)]
        scs = np.concatenate([np.atleast_1d(sc).ravel() for _, sc, _ in lst if sc is not None]) if lst else np.array([])
        print(f"\n[{kind}] Q/DQ {len(lst)}개")
        if len(scs):
            print(f"  눈금(scale) 범위: {scs.min():.3g} ~ {scs.max():.3g}")
        print(f"  영점이 0 이 아닌 것: {len(nz)}개")
        for nm, zp in nz[:8]:
            print(f"    {nm}: 영점 {np.unique(zp)[:5]}")
        if len(nz) > 8:
            print(f"    ... 외 {len(nz) - 8}개")
    print("\n영점 자료형:", dict(dtypes))
    print("\n읽는 법: 활성값 영점이 전부 0 이면 대칭 방식. 0 이 아닌 것이 있으면 비대칭(uint8 활성값 등)이라서,")
    print("TRT 엔진 정확도가 이상하면 이 점을 먼저 의심한다 (대칭으로 다시 양자화하는 방법은 그때 정한다).")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
