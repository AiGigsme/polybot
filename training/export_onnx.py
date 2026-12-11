#!/usr/bin/env python3
"""Convert polybot MlpPolicy JSON weights -> ONNX (requires `onnx` + numpy).

In the real training workflow the trainer (PyTorch/PPO in Isaac Lab) exports
ONNX directly; this converter exists so the pure-Rust JSON path and the
ONNX Runtime path can be proven numerically identical on the same weights,
and so a policy can be moved between laptop (JSON) and Jetson (ONNX).

Graph: input[1,obs] -> per layer (MatMul(W^T) + Add(bias) + Tanh?) -> output[1,act]
Layer activations allowed: "tanh" / "linear" (matches policy.rs).

Usage:
  pip install onnx numpy
  python3 export_onnx.py policy.json policy.onnx
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f:
        pol = json.load(f)
    obs_dim, act_dim = pol["obs_dim"], pol["act_dim"]

    initializers = []
    nodes = []
    x = "input"
    for li, layer in enumerate(pol["layers"]):
        w = np.asarray(layer["weights"], dtype=np.float32)  # [out][in]
        b = np.asarray(layer["bias"], dtype=np.float32)
        wt = w.T.copy()  # MatMul wants [in][out]
        w_name, b_name = f"W{li}", f"B{li}"
        initializers.append(helper.make_tensor(w_name, TensorProto.FLOAT, wt.shape, wt.tobytes(), raw=True))
        initializers.append(helper.make_tensor(b_name, TensorProto.FLOAT, b.shape, b.tobytes(), raw=True))
        mm, ad = f"mm{li}", f"add{li}"
        nodes.append(helper.make_node("MatMul", [x, w_name], [mm]))
        nodes.append(helper.make_node("Add", [mm, b_name], [ad]))
        if layer.get("activation") == "tanh":
            tn = f"tanh{li}"
            nodes.append(helper.make_node("Tanh", [ad], [tn]))
            x = tn
        else:
            x = ad
    # Bake output_scale into the graph (as a real trainer export would):
    # the Rust ONNX path then applies only the neutral offset, exactly like
    # MlpPolicy (neutral + scale * net(obs)) with scale already applied here.
    scale = float(pol.get("output_scale", 1.0))
    initializers.append(
        helper.make_tensor("out_scale", TensorProto.FLOAT, [1], np.asarray([scale], dtype=np.float32).tobytes(), raw=True)
    )
    nodes.append(helper.make_node("Mul", [x, "out_scale"], ["scaled"]))
    nodes.append(helper.make_node("Identity", ["scaled"], ["output"]))

    graph = helper.make_graph(
        nodes,
        "polybot_policy",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, act_dim])],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="polybot export_onnx.py", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # broadly compatible with ONNX Runtime builds
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"wrote {dst} (obs={obs_dim} act={act_dim}, {len(pol['layers'])} layers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
