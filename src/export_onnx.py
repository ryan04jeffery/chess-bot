"""Export the trained network to ONNX (for the browser) and check it gives the same answers.

Writes runs/onnx/model-{fp32,fp16,int8}.onnx and copies fp16 (the website's) to web/public/model/.
Then runs PyTorch and ONNX Runtime on the same validation positions and compares:
  - the largest difference in any output number
  - how often the top move agrees
  - top-1 accuracy of each version against the real moves

    python src/export_onnx.py
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

from encoding import NUM_PLANES
from model import ChessNet
from train import load_split, to_tensors

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "onnx"  # all versions; the one the website uses is copied to WEB
WEB = ROOT / "web" / "public" / "model" / "model-fp16.onnx"


def export(model_path: Path) -> Path:
    model = ChessNet()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "model-fp32.onnx"
    dummy = torch.zeros(1, NUM_PLANES, 8, 8)
    torch.onnx.export(
        model, (dummy,), path,
        input_names=["planes"], output_names=["policy", "value"],
        dynamic_axes={"planes": {0: "batch"}, "policy": {0: "batch"}, "value": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    return path


def to_fp16_weights(src: Path) -> Path:
    """Store weights at half precision, but keep the maths in fp32: each weight is converted back
    when loaded. Halves the download; works on every browser backend."""
    m = onnx.load(src)
    new_inits, nodes = [], []
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size > 16:
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "_fp16")
            new_inits.append(half)
            nodes.append(onnx.helper.make_node("Cast", [half.name], [init.name], to=onnx.TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    for i, node in enumerate(nodes):
        m.graph.node.insert(i, node)
    onnx.checker.check_model(m)
    dst = src.with_name("model-fp16.onnx")
    onnx.save(m, dst)
    return dst


def to_int8_weights(src: Path) -> Path:
    """Store big weights as 8-bit integers plus one scale per output channel (a quarter of the
    size); DequantizeLinear turns them back into fp32 when loaded. Maths stays fp32."""
    m = onnx.load(src)
    new_inits, nodes = [], []
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size > 1024:
            flat = arr.reshape(arr.shape[0], -1)
            scale = np.abs(flat).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8).reshape(arr.shape)
            qi = numpy_helper.from_array(q, init.name + "_q")
            si = numpy_helper.from_array(scale.astype(np.float32), init.name + "_scale")
            new_inits += [qi, si]
            nodes.append(onnx.helper.make_node("DequantizeLinear", [qi.name, si.name], [init.name], axis=0))
        else:
            new_inits.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    for i, node in enumerate(nodes):
        m.graph.node.insert(i, node)
    onnx.checker.check_model(m)
    dst = src.with_name("model-int8.onnx")
    onnx.save(m, dst)
    return dst


def compare(model_path: Path, onnx_paths, n: int = 20_000):
    torch_model = ChessNet()
    torch_model.load_state_dict(torch.load(model_path, map_location="cpu"))
    torch_model.eval()
    planes, moves, values = load_split("val", None)
    idx = np.sort(np.random.default_rng(7).choice(len(moves), n, replace=False))
    x, y_move, _ = to_tensors(planes[idx], moves[idx], values[idx], "cpu")
    with torch.no_grad():
        ref_policy, ref_value = torch_model(x)
    ref_policy, ref_value = ref_policy.numpy(), ref_value.numpy()
    ref_top = ref_policy.argmax(1)
    print(f"PyTorch           top-1 {np.mean(ref_top == y_move.numpy()):.2%}")
    for path in onnx_paths:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        pol, val = [], []
        for i in range(0, n, 2048):
            p, v = sess.run(None, {"planes": x[i:i + 2048].numpy()})
            pol.append(p)
            val.append(v)
        pol, val = np.concatenate(pol), np.concatenate(val)
        top = pol.argmax(1)
        size = path.stat().st_size / 1e6
        print(f"{path.name:<17} top-1 {np.mean(top == y_move.numpy()):.2%}   "
              f"same top move as PyTorch {np.mean(top == ref_top):.2%}   "
              f"max policy diff {np.abs(pol - ref_policy).max():.4f}   "
              f"max value diff {np.abs(val - ref_value).max():.4f}   {size:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "runs" / "run02-20M" / "model.pt"))
    args = p.parse_args()
    fp32 = export(Path(args.model))
    fp16 = to_fp16_weights(fp32)
    int8 = to_int8_weights(fp32)
    WEB.parent.mkdir(parents=True, exist_ok=True)
    WEB.write_bytes(fp16.read_bytes())
    compare(Path(args.model), [fp32, fp16, int8])
