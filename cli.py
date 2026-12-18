"""CLI: run land-cover segmentation on one image and print CORINE fields.

    python cli.py IMAGE [--weights PATH] [--backend smp_unet] [--device auto]
                  [--tile 512] [--pretty]

Prints the Voyager-ready fields as JSON (plus a detail block with --pretty).
"""

__version__ = "1"
__build__ = "1"

import argparse
import json
import sys

from landcover_seg import segment_image


def main(argv=None):
    ap = argparse.ArgumentParser(description="OEM->CORINE land-cover segmentation")
    ap.add_argument("image", help="path to an aerial RGB image (tif/png/jpg)")
    ap.add_argument("--backend", default="segformer", help="backend name (see backends.py)")
    ap.add_argument("--weights", default=None, help="HF model id or local weights path")
    ap.add_argument("--scheme", default=None, help="crosswalk scheme: ade20k|oem (else inferred)")
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    ap.add_argument("--tile", type=int, default=None, help="tile size override")
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--max-dim", type=int, default=None, help="decimate read so longest side ~= this")
    ap.add_argument("--pretty", action="store_true", help="include detail + indent")
    args = ap.parse_args(argv)

    from backends import get_backend  # imported late so core has no torch dependency

    backend = get_backend(args.backend, weights=args.weights, device=args.device, scheme=args.scheme)
    result = segment_image(
        args.image, backend, tile=args.tile, overlap=args.overlap, max_dim=args.max_dim
    )

    if args.pretty:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result["fields"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
