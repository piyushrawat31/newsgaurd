"""NewsGuard command-line interface for human-in-the-loop news triage.

Usage:
    python -m ng.cli --headline "..." --image path/to/image.jpg [--out-dir out]
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
from PIL import Image

from ng.pipeline import Analyzer


def main() -> None:
    parser = argparse.ArgumentParser(description="NewsGuard Multi-Modal News Authenticity Analyzer")
    parser.add_argument("--headline", type=str, required=True, help="News headline or claim text")
    parser.add_argument("--image", type=str, required=True, help="Path to associated image file")
    parser.add_argument("--body", type=str, default=None, help="Optional article body text")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--out-dir", type=str, default="out", help="Directory to save visual evidence overlays")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image file '{args.image}' does not exist.", file=sys.stderr)
        sys.exit(1)

    print("Initializing NewsGuard Analyzer...")
    analyzer = Analyzer(config_path=args.config)
    print(f"Running analysis in [{analyzer.mode}]...")

    result = analyzer.run(
        headline=args.headline,
        body=args.body,
        image=image_path,
    )

    # Console display table
    print("\n" + "=" * 65)
    print("                    NEWSGUARD TRIAGE REPORT")
    print("=" * 65)
    print(f"Headline:    {result.headline}")
    if result.body:
        print(f"Body:        {result.body[:80]}...")
    print(f"Image:       {args.image}")
    print(f"Engine Mode: {result.mode}")
    print("-" * 65)

    # Risk badge formatting
    badge_colors = {
        "Low Risk": "\033[92m[ LOW RISK ]\033[0m",
        "Review": "\033[93m[ REVIEW ]\033[0m",
        "High Risk": "\033[91m[ HIGH RISK ]\033[0m",
    }
    badge = badge_colors.get(result.band, f"[ {result.band.upper()} ]")
    print(f"TRIAGE VERDICT: {badge}")
    print("-" * 65)

    print("CALIBRATED CREDIBILITY:")
    print(f"  P(Genuine / True): {result.p_true:.4f}")
    print("  6-Way Distribution:")
    for cls_name, prob in result.label_probs.items():
        bar = "█" * int(prob * 30)
        print(f"    - {cls_name:<15}: {prob:6.2%}  {bar}")

    print("\nFORENSIC & CONTEXT SIGNALS:")
    print(f"  Cross-Modal Consistency:  {result.consistency:.4f}")
    print(f"  Manipulation Mask Max:    {float(result.mask_prob.max()):.4f}")
    print(f"  Flagged Tampered Area:    {float((result.mask_prob >= 0.5).mean()):.2%}")

    print("\nTRIAGE AUDIT REASONS:")
    for r in result.reasons:
        print(f"  • {r}")

    print("\nLATENCY AUDIT:")
    for stage, ms in result.latencies_ms.items():
        print(f"  - {stage:<12}: {ms:7.2f} ms")

    # Save visual overlays
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mask_file = out_path / "mask_overlay.png"
    att_file = out_path / "attention_overlay.png"
    ela_file = out_path / "ela_image.png"

    Image.fromarray(result.mask_overlay).save(mask_file)
    Image.fromarray(result.attention_overlay).save(att_file)
    Image.fromarray(result.ela_image).save(ela_file)

    print("-" * 65)
    print("SAVED EVIDENCE OVERLAYS:")
    print(f"  1. Manipulation Mask Overlay : {mask_file}")
    print(f"  2. Cross-Attention Heatmap   : {att_file}")
    print(f"  3. Error Level Analysis (ELA): {ela_file}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
