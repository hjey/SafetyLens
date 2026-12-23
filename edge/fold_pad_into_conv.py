"""
ONNX 모델에서 "Pad -> Conv" 패턴을 Conv 자체의 pads 속성으로 합친다.

왜 하나:
  TensorRT 10.3이 MoViNet ONNX를 변환할 때 첫 층의 Pad를 Conv와 합치는 단계
  (SliceConvolutionFusion on /conv1/Pad)에서 내부 오류로 멈춘다.
  TensorRT가 합치기 전에 우리가 미리 합쳐 두면 그 단계를 피할 수 있을지 시험하는 용도.

하는 일:
  - Pad(모드 constant, 값 0, N/C 축 패딩 없음, 음수 패딩 없음)가 Conv 하나에만 연결돼 있으면
    그 패딩을 Conv의 pads에 더하고 Pad 노드를 제거한다.
  - 조건에 안 맞는 Pad(예: AveragePool 앞)는 건드리지 않는다.
  - 합친 뒤 onnx 검사와 onnxruntime(CPU) 출력 비교(원본 vs 합친 것)를 한다.

사용:
  python3 fold_pad_into_conv.py movinet_a0_static_opt.onnx movinet_a0_folded.onnx

주의: 이 스크립트는 작성자가 실제 모델 파일로 실행해 보지 못했다.
      반드시 끝의 '출력 최대 차이'가 아주 작은지(예: 1e-5 이하) 확인할 것.
"""

import sys
import logging
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fold_pad")


def merge_pads(conv_pads, pad_begins, pad_ends):
    """
    Conv의 기존 pads(공간 축 기준 [b1,b2,b3,e1,e2,e3])에
    Pad 노드의 공간 축 패딩(begins=[t,h,w], ends=[t,h,w])을 더해 새 pads를 돌려준다.
    """
    n = len(pad_begins)
    assert len(pad_ends) == n and len(conv_pads) == 2 * n
    return [conv_pads[i] + pad_begins[i] for i in range(n)] + [
        conv_pads[n + i] + pad_ends[i] for i in range(n)
    ]


def get_const_array(name, initializers, const_nodes):
    """텐서 이름이 initializer 또는 Constant 노드의 값이면 numpy 배열로, 아니면 None."""
    if name in initializers:
        return numpy_helper.to_array(initializers[name])
    if name in const_nodes:
        node = const_nodes[name]
        for attr in node.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
    return None


def fold(model):
    graph = model.graph
    initializers = {i.name: i for i in graph.initializer}
    const_nodes = {
        n.output[0]: n for n in graph.node if n.op_type == "Constant" and len(n.output) == 1
    }

    consumers = {}
    for n in graph.node:
        for inp in n.input:
            consumers.setdefault(inp, []).append(n)
    graph_outputs = {o.name for o in graph.output}

    removed_pads = []
    skipped = Counter()

    for pad in list(graph.node):
        if pad.op_type != "Pad":
            continue

        # 모드 확인 (기본값 constant)
        mode = "constant"
        for a in pad.attribute:
            if a.name == "mode":
                mode = a.s.decode()
        if mode != "constant":
            skipped["mode!=constant"] += 1
            continue

        pads = get_const_array(pad.input[1], initializers, const_nodes) if len(pad.input) > 1 else None
        if pads is None:
            skipped["pads 상수 아님"] += 1
            continue

        # 채울 값 확인 (없으면 0)
        if len(pad.input) > 2 and pad.input[2]:
            cval = get_const_array(pad.input[2], initializers, const_nodes)
            if cval is None or float(np.asarray(cval).reshape(-1)[0]) != 0.0:
                skipped["채움값 0 아님"] += 1
                continue
        if len(pad.input) > 3 and pad.input[3]:
            skipped["axes 입력 있음"] += 1
            continue

        pads = [int(x) for x in np.asarray(pads).reshape(-1)]
        if len(pads) != 10:  # 5차원(N,C,T,H,W)만 처리
            skipped["5차원 아님"] += 1
            continue
        begins, ends = pads[:5], pads[5:]
        if min(pads) < 0:
            skipped["음수 패딩"] += 1
            continue
        if begins[0] or begins[1] or ends[0] or ends[1]:
            skipped["N/C 축 패딩"] += 1
            continue

        out = pad.output[0]
        users = consumers.get(out, [])
        if out in graph_outputs or len(users) != 1 or users[0].op_type != "Conv" or users[0].input[0] != out:
            skipped["Conv 하나에만 연결 아님"] += 1
            continue
        conv = users[0]

        # Conv 속성 확인
        auto_pad = "NOTSET"
        conv_pads = [0] * 6
        for a in conv.attribute:
            if a.name == "auto_pad":
                auto_pad = a.s.decode()
            if a.name == "pads":
                conv_pads = list(a.ints)
        if auto_pad != "NOTSET" or len(conv_pads) != 6:
            skipped["Conv가 3D pads 아님/auto_pad"] += 1
            continue

        new_pads = merge_pads(conv_pads, begins[2:], ends[2:])

        # Conv 속성 갱신, 입력 교체
        for a in list(conv.attribute):
            if a.name == "pads":
                conv.attribute.remove(a)
        conv.attribute.append(helper.make_attribute("pads", new_pads))
        conv.input[0] = pad.input[0]
        graph.node.remove(pad)
        removed_pads.append(pad.name)

    return removed_pads, skipped


def verify(original_path, folded_path):
    import onnxruntime as ort

    sess_a = ort.InferenceSession(original_path, providers=["CPUExecutionProvider"])
    sess_b = ort.InferenceSession(folded_path, providers=["CPUExecutionProvider"])

    inp = sess_a.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    rng = np.random.default_rng(0)
    x = rng.random(shape).astype(np.float32)

    a = sess_a.run(None, {inp.name: x})[0]
    b = sess_b.run(None, {inp.name: x})[0]
    diff = float(np.abs(a - b).max())
    same_top1 = int(a.argmax()) == int(b.argmax())
    log.info(f"출력 최대 차이: {diff:.8f} (원본 vs 합친 것), top-1 동일: {same_top1}")
    return diff


def main():
    if len(sys.argv) != 3:
        sys.exit("사용법: python3 fold_pad_into_conv.py 입력.onnx 출력.onnx")
    src, dst = sys.argv[1], sys.argv[2]

    model = onnx.load(src)
    before = Counter(n.op_type for n in model.graph.node)

    removed, skipped = fold(model)

    onnx.checker.check_model(model)
    onnx.save(model, dst)

    after = Counter(n.op_type for n in model.graph.node)
    log.info(f"합친 Pad: {len(removed)}개")
    log.info(f"건드리지 않은 Pad 사유: {dict(skipped)}")
    log.info(f"Pad 개수: {before['Pad']} -> {after['Pad']}")
    log.info(f"저장: {dst}")

    try:
        verify(src, dst)
    except Exception as e:  # 검증이 실패해도 저장 결과는 남긴다
        log.warning(f"출력 비교를 건너뜀/실패: {e!r}")


if __name__ == "__main__":
    main()
