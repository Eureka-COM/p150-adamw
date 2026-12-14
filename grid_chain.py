"""Train from the fixture, using only the immediately preceding state to resume."""

import argparse
from pathlib import Path

from linked_step import open_device, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--previous", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--steps", type=int, choices=range(1, 101), default=3)
    p.add_argument("--device-root", action="store_true")
    p.add_argument("--device-power", action="store_true")
    p.add_argument("--device-shift", action="store_true")
    p.add_argument("--device-mask", action="store_true")
    p.add_argument("--device-projection", action="store_true")
    p.add_argument("--device-dcore", action="store_true")
    p.add_argument("--device-layer", action="store_true")
    p.add_argument("--device-grad", action="store_true")
    p.add_argument("--device-states", action="store_true")
    p.add_argument("--device-weights", action="store_true")
    p.add_argument("--device-constants", action="store_true")
    p.add_argument(
        "--fill",
        choices=("host", "device"),
        help="Trace explicit G3 FP32 literal arrays, generated on host or device",
    )
    args = p.parse_args()
    if args.fill and not (args.device_weights and args.device_constants):
        p.error("fill experiment requires weights and constants")
    if args.device_constants and not args.device_root:
        p.error("device constants require device root")
    if args.device_weights and not args.device_states:
        p.error("device weights require state carry")
    if args.device_states and not args.device_grad:
        p.error("device states require device gradients")
    if args.device_grad and not args.device_layer:
        p.error("device gradients require layer")
    if args.device_shift and not args.device_power:
        p.error("device shift requires device power")
    if args.device_mask and not args.device_shift:
        p.error("device mask requires device shift")
    if args.device_layer and not args.device_dcore:
        p.error("device layer requires dcore")
    if args.device_dcore and not args.device_projection:
        p.error("device dcore requires projection")
    if args.device_projection and not args.device_mask:
        p.error("device projection requires mask")
    from audit_grid_chain import check_predecessor

    if not 1 <= args.first <= args.steps:
        p.error("invalid interval")
    check_predecessor(args.first, args.previous, args.sha256)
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
        from device_states import DeviceStates

        carry = DeviceStates(rt, args.first) if args.device_states else None
        previous = args.previous
        for n in range(args.first, args.steps + 1):
            folder = args.out / f"step{n}"
            folder.mkdir()
            if args.fill:
                from device_fill import FillLog

                rt.g3_fill = FillLog(rt, n, args.fill)
            run(
                rt,
                n,
                previous,
                folder,
                device_root=root,
                device_power=power,
                device_shift=args.device_shift,
                device_mask=args.device_mask,
                device_dcore=args.device_dcore,
                device_layer=args.device_layer,
                device_grad=args.device_grad,
                carry=carry,
                device_weights=args.device_weights,
                device_constants=args.device_constants,
                device_projection=args.device_projection,
            )
            previous = folder / "result.safetensors"
    finally:
        rt.close()
