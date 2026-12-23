"""Export the best MLD24 MobileNetV3-Small checkpoint to ONNX."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/mobilenetv3_small_mld24_best.pth"),
        help="Best trained checkpoint",
    )
    parser.add_argument("--output", type=Path, default=Path("plantvision.onnx"))
    parser.add_argument(
        "--requested-name",
        type=Path,
        default=Path("plantvision.onyx"),
        help="Also copy the ONNX model to the requested filename",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_to_idx = checkpoint["class_to_idx"]
    model = models.mobilenet_v3_small(weights=None)
    final_layer = model.classifier[-1]
    if not isinstance(final_layer, nn.Linear):
        raise TypeError("Unexpected MobileNetV3-Small classifier layout")
    model.classifier[-1] = nn.Linear(final_layer.in_features, len(class_to_idx))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    example_input = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        example_input,
        str(args.output),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    onnx_model = onnx.load(str(args.output))
    metadata = {
        "architecture": "mobilenet_v3_small",
        "class_to_idx": json.dumps(class_to_idx, sort_keys=True),
        "input_size": "224",
        "input_color": "RGB",
        "normalization_mean": json.dumps(checkpoint["normalization"]["mean"]),
        "normalization_std": json.dumps(checkpoint["normalization"]["std"]),
        "validation_accuracy": str(checkpoint["validation_accuracy"]),
    }
    del onnx_model.metadata_props[:]
    for key, value in metadata.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(args.output))

    requested_path = args.requested_name
    if requested_path.resolve() != args.output.resolve():
        requested_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.output, requested_path)

    print(f"ONNX model: {args.output.resolve()}")
    if requested_path.resolve() != args.output.resolve():
        print(f"Requested-name copy: {requested_path.resolve()}")
    print(f"Classes: {', '.join(name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1]))}")
    print(f"Best validation accuracy: {checkpoint['validation_accuracy']:.4%}")


if __name__ == "__main__":
    main()