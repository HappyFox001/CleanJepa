"""Export a trained world-model checkpoint as safetensors weights plus a JSON config.

    python recipes/export_safetensors.py --ckpt runs/grid9_l1/epoch_10.pt --out runs/grid9_l1/export

The result is framework-neutral: `model.safetensors` holds one tensor per parameter and
`config.json` holds the training args, resolved image sizes, action statistics and provenance, so
a non-PyTorch runtime can rebuild the world model without `torch.load`.
"""

import argparse
from pathlib import Path

from cleanjepa import export_world_model_safetensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, type=Path, help="Training or inference checkpoint (.pt).")
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    args = parser.parse_args()
    export_world_model_safetensors(args.ckpt, args.out)
    print(f"exported {args.ckpt} -> {args.out}/model.safetensors + config.json")


if __name__ == "__main__":
    main()
