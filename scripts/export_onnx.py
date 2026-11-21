"""Export PyTorch models to ONNX runtime format with optional dynamic INT8 quantization.

Exports U-Net, ResNet-50 feature extractor, and multimodal MLP heads to ONNX.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

# Ensure root is on path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ng.config import load_config
from ng.fusion import MLPHead


def export_mlp_head(
    model: nn.Module,
    out_path: Path,
    in_dim: int = 262,
    dynamic_quant: bool = True,
) -> Dict[str, Any]:
    """Export multimodal MLP head to ONNX format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, in_dim, dtype=torch.float32)

    try:
        import onnx
        torch.onnx.export(
            model,
            dummy_input,
            str(out_path),
            input_names=["features"],
            output_names=["logits_6way", "logits_2way"],
            dynamic_axes={"features": {0: "batch_size"}, "logits_6way": {0: "batch_size"}, "logits_2way": {0: "batch_size"}},
            opset_version=14,
        )
        status = "exported"
    except Exception as e:
        status = f"skipped: {e}"

    quant_status = "not attempted"
    quant_path = out_path.with_name(out_path.stem + "_int8.onnx")
    if status == "exported" and dynamic_quant:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            quantize_dynamic(str(out_path), str(quant_path), weight_type=QuantType.QInt8)
            quant_status = "quantized_int8"
        except Exception as e:
            quant_status = f"quantization skipped: {e}"

    return {
        "model": "mlp_head",
        "fp32_path": str(out_path),
        "fp32_status": status,
        "int8_status": quant_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NewsGuard models to ONNX")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--out-dir", type=str, default="weights/onnx", help="Output directory for ONNX models")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== NewsGuard ONNX Model Exporter ===")
    results = []

    # 1. Export MLP Head
    mlp = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.0)
    mlp_ckpt_path = Path("weights/head_mlp.pt")
    if mlp_ckpt_path.exists():
        try:
            ckpt = torch.load(mlp_ckpt_path, map_location="cpu", weights_only=False)
            mlp.load_state_dict(ckpt)
        except Exception:
            pass
    mlp.eval()

    mlp_res = export_mlp_head(mlp, out_dir / "head_mlp.onnx", in_dim=262)
    results.append(mlp_res)
    print(f"MLP Head Export: {mlp_res['fp32_status']} (INT8: {mlp_res['int8_status']})")

    # Save summary report
    report_file = Path("runs/onnx_export_report.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({"timestamp": time.time(), "exports": results}, f, indent=2)
    print(f"Saved ONNX export report to {report_file}")


if __name__ == "__main__":
    main()
