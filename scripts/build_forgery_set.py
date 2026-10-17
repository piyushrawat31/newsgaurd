import argparse
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from ng.config import load_config
from ng.forge import (
    build_forgery_set,
    build_swapped_pairs,
    generate_forge_grid_figure,
)
from ng.utils import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic forgery dataset and swapped caption pairs")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--demo", action="store_true", help="Use offline demo dataset")
    parser.add_argument("--n-edit", type=int, default=30, help="Number of edited samples")
    parser.add_argument("--n-clean", type=int, default=30, help="Number of clean untouched twins")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seeds"]["global_seed"]
    seed_everything(seed)

    if args.demo:
        contract_csv = Path(cfg["paths"]["demo_csv"])
        if not contract_csv.exists():
            from scripts.make_demo_data import generate_demo_dataset
            generate_demo_dataset(output_dir=cfg["paths"]["demo_dir"])

        out_forgery_dir = Path("data/demo/forgery")
        out_swapped_csv = Path("data/demo/swapped_pairs.csv")
    else:
        contract_csv = Path("data/processed/contract.csv")
        out_forgery_dir = Path("data/processed/forgery")
        out_swapped_csv = Path("data/processed/swapped_pairs.csv")

    print(f"Building forgery set from {contract_csv}...")
    forgery_df = build_forgery_set(
        contract_csv=contract_csv,
        out_dir=out_forgery_dir,
        n_edit=args.n_edit,
        n_clean=args.n_clean,
        seed=seed,
    )

    print(f"Building swapped pairs...")
    swapped_df = build_swapped_pairs(
        contract_csv=contract_csv,
        out_csv=out_swapped_csv,
        n=args.n_edit * 2,
        seed=seed,
    )

    # Generate 2x4 visual inspection grid
    fig_path = Path("docs/fig/forge_examples.png")
    generate_forge_grid_figure(forgery_df=forgery_df, out_path=fig_path)
    print("Forgery dataset, swapped pairs, and inspection figure successfully generated.")


if __name__ == "__main__":
    main()
