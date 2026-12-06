"""ONNX emission, structural validation, ORT execution, metadata and sidecar publication."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, shape_inference
from safetensors.numpy import load_file as load_safetensors

from compare import (
    compare_end2end_detections,
    compare_output,
    compare_scored_boxes,
)

STANDARD_OPERATORS = {
    "Abs", "Add", "AveragePool", "BatchNormalization", "Cast", "Ceil", "Clip", "Concat",
    "Constant", "ConstantOfShape", "Conv", "ConvTranspose", "Div", "Equal", "Erf", "Exp",
    "Expand", "Flatten", "Floor", "Gather", "GatherElements", "GatherND", "Gemm",
    "GlobalAveragePool", "Greater", "Identity", "Less", "MatMul", "Max", "MaxPool", "Min",
    "Mod", "Mul", "Neg", "NonZero", "Pad", "Pow", "Range", "Reciprocal", "ReduceMax", "ReduceMean",
    "ReduceSum", "Relu", "Reshape", "Resize", "ScatterND", "Shape", "Sigmoid", "Slice",
    "Softmax", "Split", "Sqrt", "Squeeze", "Sub", "Tile", "TopK", "Transpose", "Unsqueeze",
    "Where", "LayerNormalization", "DepthToSpace", "Sin", "Cos",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _outputs(value) -> tuple[torch.Tensor, ...]:
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, (tuple, list)) and all(isinstance(item, torch.Tensor) for item in value):
        return tuple(value)
    raise RuntimeError(f"export wrapper returned unsupported output type {type(value)!r}")


def _metadata(manifest: dict) -> dict[str, str]:
    result = {
        "montgomery.schema": "onnx-metadata-v1",
        "montgomery.model_id": manifest["model_id"],
        "montgomery.family": manifest["family"],
        "montgomery.task": manifest["task"],
        "montgomery.profile": manifest["profile"],
        "montgomery.input.layout": manifest["input"]["layout"],
        "montgomery.input.preprocessing": manifest["input"]["preprocessing"],
        "montgomery.input.color": manifest["input"]["color"],
        "montgomery.input.range": ",".join(str(value) for value in manifest["input"]["range"]),
        "montgomery.input.shape": ",".join(str(value) for value in manifest["input"]["shape"]),
        "montgomery.stride": str(manifest["stride"]),
        "montgomery.class_names": json.dumps(manifest["class_names"], separators=(",", ":")),
        "montgomery.checkpoint.sha256": manifest["checkpoint_sha256"],
        "montgomery.weights.sha256": manifest["weights_sha256"],
        "montgomery.exporter.version": "bridge-v1",
        "montgomery.git.commit": manifest["montgomery_git_commit"],
        "montgomery.graph_source": (
            f'{manifest["graph_source"]["kind"]}@{manifest["graph_source"]["expected_revision"]}'
        ),
        "montgomery.nms": str(manifest["nms"]).lower(),
        "model_license": manifest["license"],
        "model_notice": manifest["notice"],
    }
    if manifest["task"] == "point-detect":
        result["montgomery.point-stride"] = str(manifest["point_stride"])
        if manifest["graph_source"]["kind"] != "montgomery":
            result["montgomery.graph_source"] += f'+montgomery@{manifest["montgomery_git_commit"]}'
    if manifest.get("box_format"):
        result["montgomery.box.format"] = manifest["box_format"]
        result["montgomery.box.space"] = "model-input-pixels"
    if manifest["task"] == "segment":
        result.update(
            {
                "montgomery.mask.coefficients": "32",
                "montgomery.mask.coefficients_raw": "true",
                "montgomery.mask.prototype_stride": "4",
                "montgomery.mask.threshold": "logit>0",
            }
        )
    if not manifest["reproducible"]:
        result["montgomery.exported_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return result


def _set_metadata(model: onnx.ModelProto, metadata: dict[str, str]) -> None:
    del model.metadata_props[:]
    for key, value in sorted(metadata.items()):
        item = model.metadata_props.add()
        item.key = key
        item.value = value


def _expected_ranks(manifest: dict, names: list[str]) -> dict[str, int]:
    if manifest["profile"] == "ultralytics":
        return {name: (4 if name == "output1" else 3 if manifest["task"] != "classify" else 2) for name in names}
    ranks = {"image_embedding": 2, "patch_embeddings": 4, "heatmap": 4, "offsets": 4, "boxes": 3, "scores": 3, "coefficients": 3, "prototypes": 4,
             "logits": 2, "probabilities": 2}
    return {name: ranks[name] for name in names}


def validate_model(path: Path, manifest: dict, output_names: list[str]) -> tuple[onnx.ModelProto, list[str]]:
    if manifest["tensor_audit"]["scalar_count"] * 4 >= 2**31:
        # The protobuf size limit applies to in-memory checking, even for an external-data graph.
        onnx.checker.check_model(str(path), full_check=True)
        inferred_path = path.with_suffix(".inferred.onnx")
        shape_inference.infer_shapes_path(str(path), str(inferred_path), check_type=True, strict_mode=True, data_prop=True)
        onnx.checker.check_model(str(inferred_path), full_check=True)
        inferred = onnx.load(str(inferred_path), load_external_data=False)
        model = inferred
    else:
        model = onnx.load(str(path), load_external_data=True)
        onnx.checker.check_model(model, full_check=True)
        inferred = shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
        onnx.checker.check_model(inferred, full_check=True)
    if [item.name for item in model.graph.input] != ["images"]:
        raise RuntimeError(f"ONNX input contract mismatch: {[item.name for item in model.graph.input]}")
    actual_names = [item.name for item in model.graph.output]
    if actual_names != output_names:
        raise RuntimeError(f"ONNX output names mismatch: expected {output_names}, got {actual_names}")
    ranks = _expected_ranks(manifest, output_names)
    for item in inferred.graph.output:
        tensor_type = item.type.tensor_type
        if tensor_type.elem_type != TensorProto.FLOAT:
            raise RuntimeError(f"{item.name}: expected float32 output")
        if len(tensor_type.shape.dim) != ranks[item.name]:
            raise RuntimeError(f"{item.name}: expected rank {ranks[item.name]}")
        if manifest["task"] == "embeddings":
            batch, _, height, width = manifest["input"]["shape"]
            from dinov3_specs import ENCODERS
            encoder = ENCODERS[manifest["scale"]]
            expected = [batch, encoder.width]
            if item.name == "patch_embeddings":
                expected.extend([height // encoder.stride, width // encoder.stride])
            actual = [dim.dim_value for dim in tensor_type.shape.dim]
            if actual != expected:
                raise RuntimeError(f"{item.name}: expected embedding shape {expected}, got {actual}")
        if manifest["task"] == "point-detect":
            batch, _, height, width = manifest["input"]["shape"]
            stride = manifest["point_stride"]
            expected = [batch, 1 if item.name == "heatmap" else 2, height // stride, width // stride]
            actual = [dim.dim_value for dim in tensor_type.shape.dim]
            if actual != expected:
                raise RuntimeError(f"{item.name}: expected point grid {expected}, got {actual}")
    initializers = [item.name for item in model.graph.initializer]
    if len(initializers) != len(set(initializers)):
        raise RuntimeError("ONNX initializer names are not unique")
    metadata_keys = [item.key for item in model.metadata_props]
    if len(metadata_keys) != len(set(metadata_keys)):
        raise RuntimeError("ONNX metadata keys are not unique")
    operators = sorted({f"{node.domain or 'ai.onnx'}::{node.op_type}" for node in model.graph.node})
    bad_domains = sorted({node.domain for node in model.graph.node if node.domain not in {"", "ai.onnx"}})
    bad_ops = sorted({node.op_type for node in model.graph.node if node.op_type not in STANDARD_OPERATORS})
    if bad_domains or bad_ops:
        raise RuntimeError(f"unexpected ONNX operators/domains: domains={bad_domains}, operators={bad_ops}")
    return model, operators


def _cases(shape: list[int]) -> Iterable[tuple[str, np.ndarray]]:
    yield "zeros", np.zeros(shape, dtype=np.float32)
    indices = np.arange(np.prod(shape), dtype=np.uint64)
    hashed = (indices * np.uint64(1_103_515_245) + np.uint64(12_345)) & np.uint64(0x00FF_FFFF)
    yield "random-index-hash", (hashed.astype(np.float32) / np.float32(16_777_215.0)).reshape(shape)
    _, _, height, width = shape
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    grid_y, grid_x = np.indices((height, width))
    structured = np.stack((xx, yy, (((grid_x // 16) + (grid_y // 16)) % 2).astype(np.float32)))
    yield "gradient-checkerboard", np.broadcast_to(structured, shape).copy()


def validate_runtime(
    wrapper: torch.nn.Module,
    path: Path,
    manifest: dict,
    output_names: list[str],
) -> list[dict[str, object]]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    reports: list[dict[str, object]] = []
    burn_references = {item["case"]: item for item in manifest.get("burn_references", [])}
    for case_name, input_array in _cases(manifest["input"]["shape"]):
        with torch.no_grad():
            expected = _outputs(wrapper(torch.from_numpy(input_array)))
        actual = session.run(output_names, {"images": input_array})
        if len(expected) != len(actual):
            raise RuntimeError(f"{case_name}: output count mismatch")
        burn = None
        if burn_references:
            reference = burn_references.get(case_name)
            if reference is None:
                raise RuntimeError(f"missing Burn reference for validation case {case_name}")
            reference_path = path.parent / reference["file"]
            if file_sha256(reference_path) != reference["sha256"]:
                raise RuntimeError(f"Burn reference hash mismatch for {case_name}")
            burn = load_safetensors(str(reference_path))
            if sorted(burn) != sorted(output_names):
                raise RuntimeError(
                    f"{case_name}: Burn reference outputs {sorted(burn)} do not match {output_names}"
                )
        for name, torch_value, ort_value in zip(output_names, expected, actual):
            torch_array = torch_value.detach().cpu().numpy()
            score_index = output_names.index("scores") if "scores" in output_names else None
            torch_scores = (
                expected[score_index].detach().cpu().numpy() if score_index is not None else None
            )
            if burn is not None:
                if manifest["family"] in {"yolox", "yolov3-tiny"} and name == "boxes":
                    burn_report = compare_scored_boxes(
                        name,
                        burn[name],
                        torch_array,
                        burn["scores"],
                        torch_scores,
                        tolerance=0.125 if manifest["family"] == "yolox" else 1e-2,
                    )
                else:
                    tolerance = (
                        2e-3
                        if manifest["family"] in {"yolox", "yolov3-tiny"} and name == "scores"
                        else None
                    )
                    burn_report = compare_output(name, burn[name], torch_array, tolerance)
                burn_report["case"] = case_name
                burn_report["comparison"] = "burn-vs-pytorch"
                reports.append(burn_report)
            if (
                manifest["profile"] == "ultralytics"
                and manifest["family"] in {"yolov10", "yolo26"}
                and manifest["task"] in {"detect", "segment"}
                and name == "output0"
            ):
                report = compare_end2end_detections(torch_array, ort_value)
            elif manifest["family"] in {"yolox", "yolov3-tiny"} and name == "boxes":
                report = compare_scored_boxes(
                    name,
                    torch_array,
                    ort_value,
                    torch_scores,
                    actual[score_index],
                    tolerance=0.125 if manifest["family"] == "yolox" else 1e-2,
                )
            else:
                tolerance = (
                    2e-3
                    if manifest["family"] in {"yolox", "yolov3-tiny"} and name == "scores"
                    else None
                )
                report = compare_output(name, torch_array, ort_value, tolerance)
            report["case"] = case_name
            report["comparison"] = "pytorch-vs-onnxruntime"
            reports.append(report)
    return reports


def attach_external_weights(graph, wrapper, output):
    """Stream parameter inputs into one ONNX external-data file without a multi-GB protobuf."""
    state = wrapper.state_dict()
    data_path = output.with_name(output.name + ".data")
    with data_path.open("wb") as stream:
        for value in list(graph.graph.input):
            if value.name == "images":
                continue
            array = state[value.name].detach().cpu().contiguous().numpy()
            tensor = graph.graph.initializer.add()
            tensor.name = value.name
            tensor.dims.extend(array.shape)
            tensor.data_type = onnx.helper.np_dtype_to_tensor_dtype(array.dtype)
            tensor.data_location = TensorProto.EXTERNAL
            for key, entry in (("location", data_path.name), ("offset", stream.tell()), ("length", array.nbytes)):
                item = tensor.external_data.add()
                item.key, item.value = key, str(entry)
            stream.write(memoryview(array).cast("B"))
            graph.graph.input.remove(value)


def export_and_validate(
    wrapper: torch.nn.Module,
    manifest: dict,
    workdir: Path,
    output_names: list[str],
    versions: dict[str, str],
) -> None:
    output = (workdir / manifest["output_file"]).resolve()
    sidecar = (workdir / manifest["sidecar_file"]).resolve()
    if output.parent != workdir.resolve() or sidecar.parent != workdir.resolve():
        raise RuntimeError("manifest output path escapes the private export directory")
    shape = manifest["input"]["shape"]
    sample = torch.zeros(shape, dtype=torch.float32)
    with torch.no_grad():
        dry_outputs = _outputs(wrapper(sample))
    if len(dry_outputs) != len(output_names):
        raise RuntimeError("dry run output count does not match the declared contract")

    large = manifest["tensor_audit"]["scalar_count"] * 4 >= 2**31
    if large and manifest["external_data"] == "never":
        raise ValueError("this model exceeds the ONNX protobuf limit, use --external-data auto or always")
    if large and manifest["simplify"]:
        raise ValueError("in-memory ONNX simplification exceeds the protobuf limit for this model")
    torch.onnx.export(
        wrapper,
        (sample,),
        str(output),
        input_names=["images"],
        output_names=output_names,
        opset_version=int(manifest["opset"]),
        export_params=not large,
        do_constant_folding=not large,
        training=torch.onnx.TrainingMode.EVAL,
        dynamic_axes=None,
        dynamo=False,
    )
    model = onnx.load(str(output), load_external_data=not large)
    if large:
        attach_external_weights(model, wrapper, output)
    _set_metadata(model, _metadata(manifest))
    onnx.save(model, str(output))

    if manifest["simplify"]:
        try:
            import onnxslim
        except ImportError as error:
            raise RuntimeError("--simplify requires the pinned optional onnxslim package") from error
        if onnxslim.__version__.split("+", 1)[0] != "0.1.82":
            raise RuntimeError(
                f"--simplify requires onnxslim 0.1.82, got {onnxslim.__version__}"
            )
        simplified = onnxslim.slim(onnx.load(str(output)))
        _set_metadata(simplified, _metadata(manifest))
        onnx.save(simplified, str(output))

    external = large or manifest["external_data"] == "always" or (
        manifest["external_data"] == "auto" and output.stat().st_size >= 1_500_000_000
    )
    if external and not large:
        model = onnx.load(str(output), load_external_data=True)
        onnx.save_model(
            model,
            str(output),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=output.name + ".data",
            size_threshold=0,
            convert_attribute=False,
        )

    checked, operators = validate_model(output, manifest, output_names)
    # ONNX Runtime execution is a mandatory release gate. ``verify`` controls generation of the
    # additional exact-loaded-Burn references for the portable profile.
    parity = validate_runtime(wrapper, output, manifest, output_names)
    artifacts = []
    for path in [output, Path(str(output) + ".data")]:
        if not path.is_file():
            continue
        artifacts.append({"filename": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
    final = {
        "schema": "montgomery-onnx-artifact-v1",
        "model_id": manifest["model_id"],
        "family": manifest["family"],
        "task": manifest["task"],
        "scale": manifest["scale"],
        "class_names": manifest["class_names"],
        "checkpoint": {
            "filename": manifest["checkpoint_file"],
            "sha256": manifest["checkpoint_sha256"],
            "state": manifest["checkpoint_state"],
        },
        "weights_snapshot_sha256": manifest["weights_sha256"],
        "versions": {
            **versions,
            "montgomery": manifest["montgomery_version"],
            "montgomery_git_commit": manifest["montgomery_git_commit"],
            "montgomery_git_dirty": manifest["montgomery_git_dirty"],
            "graph_source": manifest["graph_source"]["expected_revision"],
        },
        "opset": int(manifest["opset"]),
        "ir_version": checked.ir_version,
        "input": manifest["input"],
        "outputs": [
            {"name": value.name, "dtype": "float32", "shape": [dim.dim_value or dim.dim_param or None for dim in value.type.tensor_type.shape.dim]}
            for value in checked.graph.output
        ],
        "profile": manifest["profile"],
        "precision": manifest["precision"],
        "box_format": manifest.get("box_format"),
        "nms": manifest["nms"],
        "postprocessing": postprocessing(manifest),
        "license": manifest["license"],
        "notice": manifest["notice"],
        "operator_inventory": operators,
        "simplified": bool(manifest["simplify"]),
        "external_data": external,
        "validation": {"onnx_checker": True, "strict_shape_inference": True, "onnxruntime_cpu": True, "burn_reference": bool(manifest["burn_references"]), "cases": parity},
        "artifacts": artifacts,
        "reproducibility": {"timestamp_omitted": bool(manifest["reproducible"]), "dirty_source": manifest["montgomery_git_dirty"]},
    }
    if manifest["task"] == "point-detect":
        final["point_stride"] = manifest["point_stride"]
    if not manifest["reproducible"]:
        final["exported_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    sidecar.write_text(json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def postprocessing(manifest: dict) -> list[str]:
    family = manifest["family"]
    if manifest["task"] == "point-detect":
        return [
            "sigmoid heatmap logits and apply the confidence floor",
            "add offsets (dx, dy) to (column, row) and multiply by point_stride",
            "invert the letterbox and exclude coordinates outside the source",
            "select local 3x3 peaks among valid cells, breaking ties in row-major order",
            "keep up to 300 peaks per image by descending score and return source-pixel XY",
        ]
    if manifest["task"] == "embeddings":
        descriptor = "pooled stage features" if manifest["scale"].startswith("convnext-") else "CLS token"
        return [f"image_embedding is the LayerNorm output of the {descriptor}",
                "patch_embeddings is the spatial NCHW patch grid"]
    if manifest["task"] == "semantic":
        return ["bilinear upsample logits to the letterboxed canvas with align_corners=false", "crop letterbox padding", "bilinear resize to the source image", "per-pixel argmax over classes"]
    if manifest["task"] == "depth":
        return ["bilinear upsample depth to the letterboxed canvas with align_corners=false", "crop letterbox padding", "bilinear resize to the source image", "depth stays in float meters"]
    if family == "yolox":
        steps = ["multiply objectness by each class probability", "convert XYWH to XYXY", "confidence filter", "class-aware greedy NMS", "reverse top-left padding geometry"]
    elif family in {"yolov10", "yolo26"}:
        steps = ["best class per anchor", "top-k anchors by best score", "top-k flattened anchor/class pairs", "gather boxes/classes/scores", "confidence filter", "no NMS", "limit to 300", "reverse letterbox geometry"]
    else:
        steps = ["choose class scores", "confidence filter", "class-aware greedy NMS", "convert XYWH to XYXY when declared", "reverse letterbox geometry"]
    if manifest["task"] == "segment":
        steps += ["gather raw coefficients", "coefficients @ prototypes", "bilinear upsample with align_corners=false", "threshold logits > 0", "crop to box", "drop empty masks", "sample canvas mask into source pixels"]
    return steps
