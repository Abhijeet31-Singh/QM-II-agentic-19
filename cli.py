from __future__ import annotations

import argparse
import json
from pathlib import Path

from cvrp import parse_vrp_file, solve


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local CVRP benchmark solver.")
    parser.add_argument("file", type=Path, help="compatible standard CVRP .vrp input")
    parser.add_argument("--time", type=float, default=30.0, help="optimization limit in seconds (maximum 30)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--reference", type=float, help="optional comparison objective for gap reporting")
    parser.add_argument("--out", type=Path, help="optional path to write the result JSON")
    args = parser.parse_args()

    if args.reference is not None and args.reference <= 0:
        parser.error("--reference must be positive")
    try:
        instance = parse_vrp_file(args.file)
        result = solve(instance, time_limit=args.time, seed=args.seed)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    verdict = "Feasible" if result.validation.get("feasible") else "No feasible solution found within limits"
    print(f"Instance: {instance.name}")
    print(f"Customers: {len(instance.customers)}")
    print(f"Capacity: {result.settings['capacity']}")
    print(f"Vehicle lower bound: {(instance.total_demand + instance.capacity - 1) // instance.capacity}")
    construction_costs = [
        row["distance"]
        for row in result.construction_costs
        if row["method"] == "Clarke-Wright"
    ]
    print(f"Best Clarke-Wright construction: {min(construction_costs) if construction_costs else 'n/a'}")
    print(f"Distance: {result.distance if result.distance is not None else 'n/a'}")
    print(f"Vehicles: {result.vehicles}")
    print(f"Elapsed optimization time: {result.elapsed:.3f} s")
    print(f"Best found at: {result.best_found_at if result.best_found_at is not None else 'n/a'} s")
    print(f"Iterations: {result.iterations}")
    print(f"Validator: {verdict}")
    if result.validation.get("reasons"):
        print("Validation details: " + "; ".join(result.validation["reasons"]))
    if args.reference is not None:
        if result.distance is not None:
            gap = (result.distance - args.reference) / args.reference * 100.0
            print(f"Gap: {gap:.3f}%")
        else:
            print("Gap: n/a (no independently validated feasible route set)")

    payload = {
        "instance": instance.name,
        "result": result.to_dict(),
        "reference": args.reference,
        "gap_pct": (
            (result.distance - args.reference) / args.reference * 100.0
            if args.reference is not None and args.reference > 0 and result.distance is not None
            else None
        ),
    }
    if args.out:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote result: {args.out}")
    return 0 if result.validation.get("feasible") else 2


if __name__ == "__main__":
    raise SystemExit(main())
