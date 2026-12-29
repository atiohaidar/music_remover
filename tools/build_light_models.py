"""
Builds the light models used by the Chrome extension from the public originals.

  spleeter_vocal_mask.onnx  Spleeter 2-stems (Deezer, MIT). The vocal and the accompaniment
                            U-Nets are merged into one graph that returns the vocal mask
                            v^2 / (v^2 + a^2) directly. Any frame count that is a multiple
                            of 64 works, so it can run on short live windows.
  mdx9703_live.onnx         UVR_MDXNET_1_9703 (UVR, MIT), same graph with a free frame count:
                            any multiple of 32 works.
  Kim_Vocal_2_live.onnx     Kim Vocal 2 (Kimberley Jensen, free to use), same treatment.
  dpdfnet2_live.onnx        DPDFNet-2 48 kHz (Ceva, Apache-2.0) for live speech, float32, with
                            its start state added as the output `state_init`.

Weights of all but the last are stored as float16 and cast back to float32 when the model loads: half the
download, no float16 maths at run time, so it runs the same on WASM and WebGPU.

Usage: python tools/build_light_models.py <dir with the originals> <output dir>
Needs: numpy, onnx, onnxruntime
"""

import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def fold_constants(path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    with tempfile.TemporaryDirectory() as tmp:
        opts.optimized_model_filepath = os.path.join(tmp, "folded.onnx")
        ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        return onnx.load(opts.optimized_model_filepath)


def halve_weights(model):
    """Store large float32 initializers as float16 followed by a Cast to float32."""
    graph = model.graph
    casts = []
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < 1024:
            continue
        assert np.abs(arr).max() < 65000, init.name
        name = init.name
        init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name + "_f16"))
        casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
    old = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + old)
    return model


def unet_nodes(path, prefix):
    """Spleeter U-Net without its transposes, with crop Slices folded into ConvTranspose."""
    graph = fold_constants(path).graph
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    nodes = [n for n in graph.node if n.op_type != "Transpose"]
    alias = {}
    for n in graph.node:
        if n.op_type == "Transpose" and n.input[0] == "x":
            alias[n.output[0]] = "mag"
    crop = {}
    kept = []
    producer = {o: n for n in nodes for o in n.output}
    for n in nodes:
        if n.op_type != "Slice":
            kept.append(n)
            continue
        starts, ends, axes = (consts[i].tolist() for i in n.input[1:4])
        root = alias.get(n.input[0], n.input[0])
        assert producer[root].op_type == "ConvTranspose" and len(axes) == 1
        assert starts[0] >= 0 and (ends[0] < 0 or ends[0] > 1 << 30), (starts, ends)
        end_crop = -ends[0] if ends[0] < 0 else 0
        crop.setdefault(root, {})[axes[0]] = (starts[0], end_crop)
        alias[n.output[0]] = root
    out = None
    used = set()
    for n in kept:
        if n.op_type == "ConvTranspose" and n.output[0] in crop:
            c = crop[n.output[0]]
            attrs = [a for a in n.attribute if a.name != "pads"]
            del n.attribute[:]
            n.attribute.extend(attrs)
            (h0, h1), (w0, w1) = c.get(2, (0, 0)), c.get(3, (0, 0))
            n.attribute.append(helper.make_attribute("pads", [h0, w0, h1, w1]))
        ins = []
        for i in n.input:
            i = alias.get(i, i)
            used.add(i)
            ins.append(i if i == "mag" else prefix + i)
        del n.input[:]
        n.input.extend(ins)
        n.output[0] = prefix + n.output[0]
        n.name = prefix + n.name
        out = n.output[0]
    inits = [numpy_helper.from_array(a, prefix + k) for k, a in consts.items() if k in used]
    return kept, inits, out


def build_spleeter(vocals, accompaniment, dest):
    vn, vi, vo = unet_nodes(vocals, "v/")
    an, ai, ao = unet_nodes(accompaniment, "a/")
    nodes = vn + an + [
        helper.make_node("Mul", [vo, vo], ["v2"]),
        helper.make_node("Mul", [ao, ao], ["a2"]),
        helper.make_node("Add", ["v2", "a2"], ["sum"]),
        helper.make_node("Add", ["sum", "eps"], ["den"]),
        helper.make_node("Div", ["v2", "den"], ["mask"]),
    ]
    eps = numpy_helper.from_array(np.array(1e-10, np.float32), "eps")
    shape = [1, 2, "frames", 1024]
    graph = helper.make_graph(
        nodes, "spleeter_vocal_mask",
        [helper.make_tensor_value_info("mag", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("mask", TensorProto.FLOAT, shape)],
        vi + ai + [eps])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
    halve_weights(model)
    onnx.checker.check_model(model)
    onnx.save(model, dest)


def check_spleeter(vocals, accompaniment, dest):
    x = np.abs(np.random.default_rng(0).normal(size=(2, 1, 512, 1024))).astype(np.float32)
    run = lambda p, feed: ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, feed)[0]
    v, a = (run(p, {"x": x}) for p in (vocals, accompaniment))
    ref = (v ** 2 / (v ** 2 + a ** 2 + 1e-10))[:, 0]
    got = run(dest, {"mag": x[:, 0][None]})[0]
    err = np.abs(ref.reshape(got.shape) - got)
    print(f"  mask difference from the original: mean {err.mean():.2e}, max {err.max():.2e}")
    assert err.mean() < 2e-3


def build_live(src, dest):
    model = onnx.load(src)
    meta = {p.key: p.value for p in model.metadata_props}
    state = np.zeros(int(meta["state_size"]), np.float32)
    start = np.array(
        [float(x) for key in ("erb_norm_init", "spec_norm_init") for x in meta[key].split(",")], np.float32)
    state[:len(start)] = start
    model.graph.initializer.append(numpy_helper.from_array(state, "state_init_value"))
    model.graph.node.append(helper.make_node("Identity", ["state_init_value"], ["state_init"]))
    model.graph.output.append(helper.make_tensor_value_info("state_init", TensorProto.FLOAT, [len(state)]))
    onnx.checker.check_model(model)
    onnx.save(model, dest)


def main():
    src, dst = sys.argv[1:3]
    os.makedirs(dst, exist_ok=True)
    voc, acc = (os.path.join(src, f) for f in ("sp_vocals.onnx", "sp_accompaniment.onnx"))
    out = os.path.join(dst, "spleeter_vocal_mask.onnx")
    build_spleeter(voc, acc, out)
    check_spleeter(voc, acc, out)
    for name, live in (("UVR_MDXNET_1_9703", "mdx9703_live"), ("Kim_Vocal_2", "Kim_Vocal_2_live")):
        mdx = halve_weights(fold_constants(os.path.join(src, name + ".onnx")))
        for value in (*mdx.graph.input, *mdx.graph.output):
            value.type.tensor_type.shape.dim[3].dim_param = "frames"
        del mdx.graph.value_info[:]
        onnx.save(mdx, os.path.join(dst, live + ".onnx"))
    build_live(os.path.join(src, "dpdfnet2_48khz_hr.onnx"), os.path.join(dst, "dpdfnet2_live.onnx"))
    for f in sorted(os.listdir(dst)):
        print(f"  {f}: {os.path.getsize(os.path.join(dst, f)) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
