"""One full G3 update from the archived CPU mesh predecessor, no skipped steps."""

import argparse
from pathlib import Path

from audit_live import sha
from device_profile import Root
from linked_step import open_device, run

# isort: split
from power_tt import Power


def bound(previous, n):
    table = Path(__file__).resolve().parent.parent / "p150-distributed/cpu23.tsv"
    if not 4 <= n <= 100:
        raise ValueError("snapshot range")
    step, _, stamp = table.read_text().splitlines()[n - 4].split()
    if step != str(n - 1) or sha(previous) != stamp:
        raise ValueError("wrong predecessor")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("n", type=int)
    cli.add_argument("--device-mask", action="store_true")
    cli.add_argument("--device-projection", action="store_true")
    cli.add_argument("--device-dcore", action="store_true")
    cli.add_argument("--device-layer", action="store_true")
    cli.add_argument("--device-grad", action="store_true")
    args = cli.parse_args()
    bound(args.previous, args.n)
    dst = args.out / f"step{args.n}"
    dst.mkdir()
    rt = open_device()
    try:
        run(
            rt,
            args.n,
            args.previous,
            dst,
            device_root=Root(rt.device),
            device_power=Power(rt.device),
            device_shift=True,
            device_mask=args.device_mask,
            device_projection=args.device_projection,
            device_dcore=args.device_dcore,
            device_layer=args.device_layer,
            device_grad=args.device_grad,
        )
    finally:
        rt.close()
