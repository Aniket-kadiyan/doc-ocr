#!/usr/bin/env python
"""Seal a trained YOLO-OBB ``best.onnx`` into ``models/callout_detector.bin``.

    python scripts/pack_callout_detector.py <best.onnx>

Dev-only: needs the ``onnx`` package, which the application does not. The
float32 weights are stored as float16 behind Cast nodes, which onnxruntime
folds back to float32 when the session loads, so inference is unchanged and
the shipped file is half the size (under GitHub's 100 MB file limit).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from callout_detector import MODEL_PATH, seal  # noqa: E402


def halve_weights(model: onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph
    casts = []
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 16:
            continue
        half = numpy_helper.from_array(
            numpy_helper.to_array(init).astype(np.float16), init.name + "_f16"
        )
        init.CopyFrom(half)
        casts.append(helper.make_node("Cast", [half.name], [half.name[:-4]], to=TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def main() -> int:
    model = halve_weights(onnx.load(sys.argv[1]))
    onnx.checker.check_model(model)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_bytes(seal(model.SerializeToString()))
    print(f"sealed {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
