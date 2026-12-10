from __future__ import annotations

from dataclasses import dataclass
import math

from .distance import euclidean_edge_distance
from .parser import VRPInstance


@dataclass(frozen=True)
class ValidationResult:
    feasible: bool
    distance: int
    route_loads: tuple[int, ...]
    reasons: tuple[str, ...]


def validate_solution(
    instance: VRPInstance,
    routes: list[list[int]] | tuple[tuple[int, ...], ...],
    reported_distance: int | None = None,
    capacity: int | None = None,
    max_vehicles: int | None = None,
    demand_scale: float = 1.0,
) -> ValidationResult:
    reasons: list[str] = []
    effective_capacity = instance.capacity if capacity is None else int(capacity)
    if effective_capacity <= 0:
        reasons.append("capacity must be positive")
    if not math.isfinite(demand_scale) or demand_scale <= 0:
        reasons.append("demand scale must be finite and positive")
        demand_scale = 1.0
    if max_vehicles is not None and max_vehicles < 0:
        reasons.append("maximum vehicles cannot be negative")

    seen: list[int] = []
    loads: list[int] = []
    distance = 0
    for route_number, route in enumerate(routes, start=1):
        if not route:
            reasons.append(f"route {route_number} is empty")
            continue
        if route[0] != instance.depot or route[-1] != instance.depot:
            reasons.append(f"route {route_number} must start and end at depot {instance.depot}")
        if len(route) < 3 or (len(route) == 2 and route[0] == route[-1]):
            reasons.append(f"route {route_number} has no customer")
            continue

        route_customers: list[int] = []
        valid_edges: list[tuple[int, int]] = []
        for position, node_id in enumerate(route):
            if node_id not in instance.coordinates:
                reasons.append(f"route {route_number} contains unknown node ID {node_id}")
                continue
            if node_id == instance.depot:
                if position not in (0, len(route) - 1):
                    reasons.append(f"route {route_number} visits depot inside the route")
            else:
                route_customers.append(node_id)
            if position > 0 and route[position - 1] in instance.coordinates:
                valid_edges.append((route[position - 1], node_id))
        for left, right in valid_edges:
            distance += euclidean_edge_distance(
                instance.coordinates[left], instance.coordinates[right]
            )

        scaled_load = sum(math.ceil(instance.demands[node_id] * demand_scale) for node_id in route_customers)
        loads.append(scaled_load)
        if scaled_load > effective_capacity:
            reasons.append(
                f"route {route_number} load {scaled_load} exceeds capacity {effective_capacity}"
            )
        seen.extend(route_customers)

    expected = set(instance.customers)
    seen_set = set(seen)
    duplicates = sorted(node_id for node_id in seen_set if seen.count(node_id) > 1)
    missing = sorted(expected - seen_set)
    unexpected = sorted(seen_set - expected)
    if duplicates:
        reasons.append(f"duplicate customer IDs: {duplicates[:12]}")
    if missing:
        reasons.append(f"missing customer IDs: {missing[:12]}")
    if unexpected:
        reasons.append(f"non-customer IDs in customer positions: {unexpected[:12]}")
    nonempty_routes = sum(1 for route in routes if len(route) > 2)
    if max_vehicles is not None and nonempty_routes > max_vehicles:
        reasons.append(f"uses {nonempty_routes} vehicles; maximum is {max_vehicles}")
    if reported_distance is not None and distance != reported_distance:
        reasons.append(f"reported distance {reported_distance} differs from independently computed {distance}")
    return ValidationResult(not reasons, distance, tuple(loads), tuple(reasons))
