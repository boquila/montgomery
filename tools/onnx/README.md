# ONNX export environment

The Rust `export --format onnx` command loads the checkpoint and writes the exact loaded parameters to a
private SafeTensors snapshot. These scripts reconstruct the graph with the family's PyTorch adapter,
export it, run ONNX checker and strict shape inference, execute it with ONNX Runtime CPU, compare
the named outputs, and write the sidecar. They do not download weights, install packages, or use a
floating `ultralytics` wheel.

Release archives include `tools/onnx` beside the executable. Extract the archive and run the
environment setup below from its root, or supply an existing interpreter via `--python`.
When moving the binary on its own, set `MONTGOMERY_ONNX_ROOT` to a matching Montgomery
checkout containing `tools/onnx/export.py`. Source builds use their build checkout by default.

The Ultralytics checkout belongs next to the Montgomery checkout. Its revision must be
`461196cf09175b64c9b9bd8babebf081c0540520`.

```powershell
uv venv --python 3.13 .montgomery-local/.venv
uv pip install --python .montgomery-local/.venv/Scripts/python.exe -r tools/onnx/requirements.lock.txt ../ultralytics
```

Linux/macOS use `.montgomery-local/.venv/bin/python`. The command installs the export dependencies and the
requirements of the pinned Ultralytics checkout. For EfficientNetV2, DINOv3 or YOLOX alone, omit `../ultralytics`.
DINOv3 uses the adapter included with Montgomery. YOLOX requires the official `0.1.1rc0`
source checkout at `.montgomery-local/yolox-ref/YOLOX-0.1.1rc0` or an explicit `--yolox-repo`; the bridge
checks the SHA-256 of every graph source file it copies, so an ancestor Git repository cannot be
mistaken for the pinned checkout.

Portable exports run each deterministic input through the exact loaded Burn graph, the pinned
PyTorch reconstruction, and ONNX Runtime. The sidecar records full-tensor maximum, mean, RMS, and
relative errors. Detection-only numerical exceptions are task-semantic and explicit: YOLOX and
legacy YOLOv3-Tiny boxes are gated at the documented 0.25 confidence threshold,
and NMS-free top-k rows below that threshold may reorder between runtimes. Shapes, dtypes,
finiteness, probability tolerances, all confidence-relevant rows, and the complete ungated error
statistics remain mandatory. `--no-verify` skips the extra Burn comparison, never ONNX Runtime.

`--reproducible` omits timestamps, so repeated exports to the same filename are byte-identical.
Every export records a canonical digest over sorted tensor names, dtypes, shapes, and values.
SafeTensors' own container hash is retained only for private bridge integrity because metadata-map
order is not a stable content identity.

With the release CLI built, run the point state import and ONNX Runtime regression with
`.montgomery-local/.venv/Scripts/python.exe tools/onnx/test_point.py` (use the environment's Python on other platforms).
