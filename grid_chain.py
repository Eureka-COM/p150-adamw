"""Train from the fixture, using only the immediately preceding state to resume."""

import argparse
from pathlib import Path

from linked_step import open_device, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, choices=range(1, 101), default=3)
    p.add_argument("--device-root", action="store_true")
    p.add_argument("--device-power", action="store_true")
    p.add_argument("--device-shift", action="store_true")
    p.add_argument("--device-mask", action="store_true")
    p.add_argument("--device-projection", action="store_true")
    args = p.parse_args()
    if args.device_shift and not args.device_power:
        p.error("device shift requires device power")
    if args.device_mask and not args.device_shift:
        p.error("device mask requires device shift")
    rt = open_device()
    try:
        root = None
        if args.device_root:
            from device_profile import Root

            root = Root(rt.device)
        power = None
        if args.device_power:
            if root is None:
                raise ValueError("enable device root with device power")
            from power_tt import Power

            power = Power(rt.device)
        previous = None
        for n in range(1, args.steps + 1):
            folder = args.out / f"step{n}"
            folder.mkdir()
            run(
                rt,
                n,
                previous,
                folder,
                device_root=root,
                device_power=power,
                device_shift=args.device_shift,
                device_mask=args.device_mask,
                device_projection=args.device_projection,
            )
            previous = folder / "result.safetensors"
    finally:
        rt.close()
