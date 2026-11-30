#!/usr/bin/env python3
"""Verify PartyMimic deploy ONNX against its exporter-generated PyTorch check vector."""
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort

model = Path(sys.argv[1] if len(sys.argv) > 1 else "results/p0/deploy/g1_mlp.onnx").resolve()
check = model.with_suffix(".check.npz")
with np.load(check, allow_pickle=False) as z:
    names = [x.name for x in ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]).get_inputs()]
    feed = {name: z[name] for name in names}
    expected = z["action"]
sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
actual = sess.run(["action"], feed)[0]
delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
print("model", model)
print("providers", sess.get_providers())
print("inputs", [(x.name, x.shape, x.type) for x in sess.get_inputs()])
print("output_shape", actual.shape)
print("max_abs_diff", float(delta.max(initial=0.0)))
print("mean_abs_diff", float(delta.mean()))
if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
    raise SystemExit("DEPLOY_ONNX_INFERENCE=FAIL")
print("DEPLOY_ONNX_INFERENCE=PASS")
