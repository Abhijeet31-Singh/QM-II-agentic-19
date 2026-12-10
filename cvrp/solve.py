from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable

import numpy as np

from .distance import distance_matrix
from .parser import VRPInstance
from .validator import validate_solution


ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass
class SolveResult:
    routes: list[list[int]]
    starting_routes: list[list[int]]
    starting_distance: int | None
    distance: int | None
    vehicles: int
    elapsed: float
    best_found_at: float | None
    iterations: int
    convergence_history: list[tuple[float, int]]
    snapshots: list[dict[str, Any]]
    construction_costs: list[dict[str, Any]]
    improvement_pct: float | None
    settings: dict[str, Any]
    mode: str
    validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _route_cost(route: list[int], distances: np.ndarray) -> int:
    if not route:
        return 0
    total = int(distances[0, route[0]]) + int(distances[route[-1], 0])
    for left, right in zip(route, route[1:]):
        total += int(distances[left, right])
    return total


def _solution_cost(routes: list[list[int]], distances: np.ndarray) -> int:
    return sum(_route_cost(route, distances) for route in routes)


def _build_neighbours(
    distances: np.ndarray,
    count: int = 30,
    deadline: float | None = None,
) -> list[np.ndarray]:
    node_count = distances.shape[0]
    result: list[np.ndarray] = []
    for node in range(node_count):
        if deadline is not None and time.perf_counter() >= deadline:
            result.extend(np.empty(0, dtype=np.int32) for _ in range(node_count - len(result)))
            break
        row = distances[node]
        candidates = np.argpartition(row, min(count + 1, node_count - 1))[: min(count + 1, node_count)]
        candidates = candidates[candidates != node]
        candidates = candidates[np.argsort(row[candidates], kind="stable")][:count]
        result.append(candidates.astype(np.int32, copy=False))
    return result


def _orient_at_end(route: list[int], node: int) -> list[int] | None:
    if route[-1] == node:
        return route
    if route[0] == node:
        return route[::-1]
    return None


def _orient_at_start(route: list[int], node: int) -> list[int] | None:
    if route[0] == node:
        return route
    if route[-1] == node:
        return route[::-1]
    return None


def _clarke_wright(
    distances: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    lam: float,
    deadline: float,
    max_vehicles: int | None,
) -> list[list[int]]:
    customer_count = len(demands) - 1
    if customer_count == 0:
        return []
    if any(int(demands[node]) > capacity for node in range(1, len(demands))):
        return []
    left, right = np.triu_indices(customer_count, 1)
    left_nodes, right_nodes = left + 1, right + 1
    savings = (
        distances[0, left_nodes].astype(np.float64)
        + distances[0, right_nodes].astype(np.float64)
        - lam * distances[left_nodes, right_nodes]
    )
    order = np.argsort(-savings, kind="stable")
    routes: dict[int, list[int]] = {node: [node] for node in range(1, len(demands))}
    owners = list(range(len(demands)))
    loads = demands.astype(np.int64).tolist()
    active = set(routes)
    for edge_index in order:
        if time.perf_counter() >= deadline:
            break
        i, j = int(left_nodes[edge_index]), int(right_nodes[edge_index])
        first_owner, second_owner = owners[i], owners[j]
        if first_owner == second_owner or first_owner not in active or second_owner not in active:
            continue
        if loads[first_owner] + loads[second_owner] > capacity:
            continue
        route_a = _orient_at_end(routes[first_owner], i)
        route_b = _orient_at_start(routes[second_owner], j)
        if route_a is None or route_b is None:
            route_a = _orient_at_end(routes[second_owner], i)
            route_b = _orient_at_start(routes[first_owner], j)
            if route_a is None or route_b is None:
                continue
            first_owner, second_owner = second_owner, first_owner
        merged = route_a + route_b
        routes[first_owner] = merged
        loads[first_owner] += loads[second_owner]
        active.remove(second_owner)
        routes.pop(second_owner)
        for node in merged:
            owners[node] = first_owner
    result = list(routes.values())
    if max_vehicles is not None and len(result) > max_vehicles:
        return []
    return result


def _sweep_construction(
    instance: VRPInstance,
    demands: np.ndarray,
    capacity: int,
    max_vehicles: int | None,
) -> list[list[int]]:
    depot_x, depot_y = instance.coordinates[instance.depot]
    customer_ids = list(range(1, instance.dimension))
    customer_ids.sort(
        key=lambda node: math.atan2(
            instance.coordinates[instance.node_ids[node]][1] - depot_y,
            instance.coordinates[instance.node_ids[node]][0] - depot_x,
        )
    )
    routes: list[list[int]] = []
    current: list[int] = []
    load = 0
    for node in customer_ids:
        demand = int(demands[node])
        if demand > capacity:
            return []
        if current and load + demand > capacity:
            routes.append(current)
            current, load = [], 0
        current.append(node)
        load += demand
    if current:
        routes.append(current)
    if max_vehicles is not None and len(routes) > max_vehicles:
        return []
    return routes


def _segment_delta(
    route: list[int],
    start: int,
    length: int,
    replacement: list[int],
    distances: np.ndarray,
) -> int:
    before = route[start - 1] if start else 0
    after_index = start + length
    after = route[after_index] if after_index < len(route) else 0
    old_segment = route[start : start + length]
    old_cost = int(distances[before, old_segment[0]]) + int(distances[old_segment[-1], after])
    for left, right in zip(old_segment, old_segment[1:]):
        old_cost += int(distances[left, right])
    new_cost = int(distances[before, replacement[0]]) + int(distances[replacement[-1], after])
    for left, right in zip(replacement, replacement[1:]):
        new_cost += int(distances[left, right])
    return new_cost - old_cost


def _apply_move(routes: list[list[int]], move: tuple[Any, ...]) -> None:
    kind = move[0]
    if kind == "two_opt":
        _, route_index, start, end = move
        routes[route_index][start : end + 1] = reversed(routes[route_index][start : end + 1])
    elif kind == "or_opt":
        _, route_index, start, length, gap, reverse = move
        route = routes[route_index]
        segment = route[start : start + length]
        if reverse:
            segment.reverse()
        reduced = route[:start] + route[start + length :]
        routes[route_index] = reduced[:gap] + segment + reduced[gap:]
    elif kind == "relocate":
        _, source_index, position, target_index, gap = move
        source, target = routes[source_index], routes[target_index]
        customer = source.pop(position)
        target.insert(gap, customer)
        if not source:
            routes.remove(source)
    elif kind == "swap":
        _, first_index, first_position, second_index, second_position = move
        routes[first_index][first_position], routes[second_index][second_position] = (
            routes[second_index][second_position],
            routes[first_index][first_position],
        )
    elif kind == "two_opt_star":
        _, first_index, first_cut, second_index, second_cut = move
        first, second = routes[first_index], routes[second_index]
        new_first = first[:first_cut] + second[second_cut:]
        new_second = second[:second_cut] + first[first_cut:]
        routes[first_index], routes[second_index] = new_first, new_second
    elif kind == "cross":
        _, first_index, first_start, first_length, second_index, second_start, second_length, reverse_a, reverse_b = move
        first, second = routes[first_index], routes[second_index]
        segment_a = first[first_start : first_start + first_length]
        segment_b = second[second_start : second_start + second_length]
        if reverse_a:
            segment_b.reverse()
        if reverse_b:
            segment_a.reverse()
        routes[first_index] = first[:first_start] + segment_b + first[first_start + first_length :]
        routes[second_index] = second[:second_start] + segment_a + second[second_start + second_length :]


def _local_search(
    routes: list[list[int]],
    distances: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    neighbours: list[np.ndarray],
    deadline: float,
    max_passes: int = 1,
    quick: bool = False,
) -> list[list[int]]:
    if not routes:
        return routes
    if quick:
        neighbours = [row[:12] for row in neighbours]
    routes = [route[:] for route in routes if route]
    for _ in range(max_passes):
        if time.perf_counter() >= deadline:
            break
        route_loads = [sum(int(demands[node]) for node in route) for route in routes]
        prefix_loads: list[list[int]] = []
        for route in routes:
            prefix = [0]
            for node in route:
                prefix.append(prefix[-1] + int(demands[node]))
            prefix_loads.append(prefix)
        positions: dict[int, tuple[int, int]] = {}
        for route_index, route in enumerate(routes):
            for position, node in enumerate(route):
                positions[node] = route_index, position

        best_delta = 0
        best_move: tuple[Any, ...] | None = None

        for route_index, route in enumerate(routes):
            length = len(route)
            for start in range(length - 1):
                if time.perf_counter() >= deadline:
                    break
                before, first = (route[start - 1] if start else 0), route[start]
                for last in neighbours[before]:
                    end_pair = positions.get(int(last))
                    if end_pair is None or end_pair[0] != route_index:
                        continue
                    end = end_pair[1]
                    if end <= start or end >= length:
                        continue
                    after = route[end + 1] if end + 1 < length else 0
                    delta = (
                        int(distances[before, last])
                        + int(distances[first, after])
                        - int(distances[before, first])
                        - int(distances[last, after])
                    )
                    if delta < best_delta:
                        best_delta = delta
                        best_move = ("two_opt", route_index, start, end)

            for start in range(length):
                if time.perf_counter() >= deadline:
                    break
                for segment_length in (1, 2, 3):
                    if start + segment_length > length:
                        break
                    segment = route[start : start + segment_length]
                    before = route[start - 1] if start else 0
                    after = route[start + segment_length] if start + segment_length < length else 0
                    removed_delta = (
                        int(distances[before, after])
                        - int(distances[before, segment[0]])
                        - int(distances[segment[-1], after])
                    )
                    for reverse in ((False,) if segment_length == 1 else (False, True)):
                        oriented = segment[::-1] if reverse else segment
                        candidates = set(int(node) for node in neighbours[oriented[0]])
                        candidates.update(int(node) for node in neighbours[oriented[-1]])
                        gaps: set[int] = set()
                        for anchor in candidates:
                            if anchor == 0:
                                gaps.update((0, length - segment_length))
                                continue
                            anchor_pair = positions.get(anchor)
                            if anchor_pair is None or anchor_pair[0] != route_index:
                                continue
                            anchor_position = anchor_pair[1]
                            if start <= anchor_position < start + segment_length:
                                continue
                            reduced_position = (
                                anchor_position - segment_length
                                if anchor_position >= start + segment_length
                                else anchor_position
                            )
                            gaps.add(reduced_position)
                            gaps.add(reduced_position + 1)
                        for gap in gaps:
                            if time.perf_counter() >= deadline:
                                break
                            if gap < 0 or gap > length - segment_length:
                                continue
                            previous = route[start - 1] if gap <= start else route[gap + segment_length - 1]
                            following_index = gap if gap <= start else gap + segment_length
                            following = route[following_index] if following_index < length else 0
                            insert_delta = (
                                int(distances[previous, oriented[0]])
                                + int(distances[oriented[-1], following])
                                - int(distances[previous, following])
                            )
                            delta = removed_delta + insert_delta
                            if delta < best_delta:
                                best_delta = delta
                                best_move = ("or_opt", route_index, start, segment_length, gap, reverse)

        for route_index, route in enumerate(routes):
            for position, customer in enumerate(route):
                if time.perf_counter() >= deadline:
                    break
                previous = route[position - 1] if position else 0
                following = route[position + 1] if position + 1 < len(route) else 0
                remove_delta = (
                    int(distances[previous, following])
                    - int(distances[previous, customer])
                    - int(distances[customer, following])
                )
                for near in neighbours[customer]:
                    near = int(near)
                    target = positions.get(near)
                    if target is None or target[0] == route_index:
                        continue
                    target_index, anchor_position = target
                    if route_loads[target_index] + int(demands[customer]) <= capacity:
                        target_route = routes[target_index]
                        for gap in (anchor_position, anchor_position + 1):
                            before = target_route[gap - 1] if gap else 0
                            after = target_route[gap] if gap < len(target_route) else 0
                            delta = (
                                remove_delta
                                + int(distances[before, customer])
                                + int(distances[customer, after])
                                - int(distances[before, after])
                            )
                            if delta < best_delta:
                                best_delta = delta
                                best_move = ("relocate", route_index, position, target_index, gap)

                for other in neighbours[customer]:
                    other = int(other)
                    other_location = positions.get(other)
                    if other_location is None or other_location[0] <= route_index:
                        continue
                    other_index, other_position = other_location
                    if (
                        route_loads[route_index] - int(demands[customer]) + int(demands[other])
                        > capacity
                        or route_loads[other_index] - int(demands[other]) + int(demands[customer])
                        > capacity
                    ):
                        continue
                    first_route, second_route = routes[route_index], routes[other_index]
                    first_before = first_route[position - 1] if position else 0
                    first_after = first_route[position + 1] if position + 1 < len(first_route) else 0
                    second_before = second_route[other_position - 1] if other_position else 0
                    second_after = (
                        second_route[other_position + 1]
                        if other_position + 1 < len(second_route)
                        else 0
                    )
                    delta = (
                        int(distances[first_before, other])
                        + int(distances[other, first_after])
                        - int(distances[first_before, customer])
                        - int(distances[customer, first_after])
                        + int(distances[second_before, customer])
                        + int(distances[customer, second_after])
                        - int(distances[second_before, other])
                        - int(distances[other, second_after])
                    )
                    if delta < best_delta:
                        best_delta = delta
                        best_move = ("swap", route_index, position, other_index, other_position)

                for other in neighbours[customer]:
                    other = int(other)
                    other_location = positions.get(other)
                    if other_location is None or other_location[0] <= route_index:
                        continue
                    second_index, second_position = other_location
                    first_route, second_route = routes[route_index], routes[second_index]
                    for first_length in (1, 2):
                        if position + first_length > len(first_route):
                            continue
                        segment_a = first_route[position : position + first_length]
                        for second_length in (1, 2):
                            if first_length == second_length == 1 or second_position + second_length > len(second_route):
                                continue
                            segment_b = second_route[second_position : second_position + second_length]
                            demand_a = sum(int(demands[node]) for node in segment_a)
                            demand_b = sum(int(demands[node]) for node in segment_b)
                            if (
                                route_loads[route_index] - demand_a + demand_b > capacity
                                or route_loads[second_index] - demand_b + demand_a > capacity
                            ):
                                continue
                            for reverse_a in (False, True):
                                for reverse_b in (False, True):
                                    replacement_a = segment_b[::-1] if reverse_a else segment_b
                                    replacement_b = segment_a[::-1] if reverse_b else segment_a
                                    delta = _segment_delta(
                                        first_route, position, first_length, replacement_a, distances
                                    ) + _segment_delta(
                                        second_route,
                                        second_position,
                                        second_length,
                                        replacement_b,
                                        distances,
                                    )
                                    if delta < best_delta:
                                        best_delta = delta
                                        best_move = (
                                            "cross",
                                            route_index,
                                            position,
                                            first_length,
                                            second_index,
                                            second_position,
                                            second_length,
                                            reverse_a,
                                            reverse_b,
                                        )

        if time.perf_counter() < deadline:
            for first_index, route in enumerate(routes):
                for cut in range(1, len(route)):
                    if time.perf_counter() >= deadline:
                        break
                    before = route[cut - 1]
                    first_tail_load = prefix_loads[first_index][-1] - prefix_loads[first_index][cut]
                    for predecessor in neighbours[before]:
                        predecessor = int(predecessor)
                        location = positions.get(predecessor)
                        if location is None or location[0] <= first_index:
                            continue
                        second_index, predecessor_position = location
                        second = routes[second_index]
                        second_cut = predecessor_position + 1
                        if second_cut >= len(second):
                            continue
                        second_tail_load = (
                            prefix_loads[second_index][-1] - prefix_loads[second_index][second_cut]
                        )
                        new_first_load = route_loads[first_index] - first_tail_load + second_tail_load
                        new_second_load = route_loads[second_index] - second_tail_load + first_tail_load
                        if new_first_load > capacity or new_second_load > capacity:
                            continue
                        left_after = route[cut]
                        right_after = second[second_cut]
                        delta = (
                            int(distances[before, right_after])
                            + int(distances[predecessor, left_after])
                            - int(distances[before, left_after])
                            - int(distances[predecessor, right_after])
                        )
                        if delta < best_delta:
                            best_delta = delta
                            best_move = (
                                "two_opt_star",
                                first_index,
                                cut,
                                second_index,
                                second_cut,
                            )

        if best_move is None or time.perf_counter() >= deadline:
            break
        _apply_move(routes, best_move)
        routes = [route for route in routes if route]
    return routes


def _insertion_position(
    customer: int,
    routes: list[list[int]],
    loads: list[int],
    demands: np.ndarray,
    capacity: int,
    max_vehicles: int | None,
    neighbours: list[np.ndarray],
    rng: np.random.Generator,
    distances: np.ndarray,
    allow_new_route: bool,
) -> tuple[int | None, int | None]:
    demand = int(demands[customer])
    if demand > capacity:
        return None, None
    positions: dict[int, tuple[int, int]] = {}
    for route_index, route in enumerate(routes):
        for position, node in enumerate(route):
            positions[node] = route_index, position
    candidate_gaps: set[tuple[int, int]] = set()
    for near in neighbours[customer]:
        near = int(near)
        if near == 0:
            for route_index, route in enumerate(routes):
                candidate_gaps.add((route_index, 0))
                candidate_gaps.add((route_index, len(route)))
            continue
        location = positions.get(near)
        if location is None:
            continue
        route_index, position = location
        candidate_gaps.add((route_index, position))
        candidate_gaps.add((route_index, position + 1))

    best: tuple[float, int, int] | None = None
    blink = max(1.0, float(np.median(distances[0, 1:])) * 0.015) if len(demands) > 2 else 1.0
    for route_index, gap in candidate_gaps:
        route = routes[route_index]
        if loads[route_index] + demand > capacity:
            continue
        before = route[gap - 1] if gap else 0
        after = route[gap] if gap < len(route) else 0
        delta = (
            int(distances[before, customer])
            + int(distances[customer, after])
            - int(distances[before, after])
        )
        score = delta + rng.random() * blink
        if best is None or score < best[0]:
            best = score, route_index, gap

    if best is None:
        for route_index, route in enumerate(routes):
            if loads[route_index] + demand > capacity:
                continue
            for gap in range(len(route) + 1):
                before = route[gap - 1] if gap else 0
                after = route[gap] if gap < len(route) else 0
                delta = (
                    int(distances[before, customer])
                    + int(distances[customer, after])
                    - int(distances[before, after])
                )
                score = delta + rng.random() * blink
                if best is None or score < best[0]:
                    best = score, route_index, gap
    if best is not None:
        return best[1], best[2]
    if allow_new_route and (max_vehicles is None or len(routes) < max_vehicles):
        return len(routes), 0
    return None, None


def _ruin_recreate(
    routes: list[list[int]],
    current_cost: int,
    distances: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    max_vehicles: int | None,
    neighbours: list[np.ndarray],
    rng: np.random.Generator,
    deadline: float,
) -> tuple[list[list[int]] | None, int | None]:
    if not routes or time.perf_counter() >= deadline:
        return None, None
    candidate = [route[:] for route in routes]
    target = int(np.clip(round(rng.normal(12, 4)), 5, 24))
    removed: list[int] = []
    while len(removed) < target and candidate and time.perf_counter() < deadline:
        weights = np.asarray([len(route) for route in candidate], dtype=np.float64)
        route_index = int(rng.choice(len(candidate), p=weights / weights.sum()))
        route = candidate[route_index]
        start = int(rng.integers(len(route)))
        span = min(len(route) - start, target - len(removed), int(rng.integers(3, 9)))
        removed.extend(route[start : start + span])
        candidate[route_index] = route[:start] + route[start + span :]
        if not candidate[route_index]:
            candidate.pop(route_index)
    if not removed or time.perf_counter() >= deadline:
        return None, None

    strategy = int(rng.integers(4))
    if strategy == 0:
        rng.shuffle(removed)
    elif strategy == 1:
        removed.sort(key=lambda node: int(demands[node]), reverse=True)
    elif strategy == 2:
        removed.sort(key=lambda node: int(distances[0, node]), reverse=True)
    else:
        removed.sort(key=lambda node: int(distances[0, node]))

    loads = [sum(int(demands[node]) for node in route) for route in candidate]
    for customer in removed:
        if time.perf_counter() >= deadline:
            return None, None
        route_index, gap = _insertion_position(
            customer,
            candidate,
            loads,
            demands,
            capacity,
            max_vehicles,
            neighbours,
            rng,
            distances,
            allow_new_route=True,
        )
        if route_index is None or gap is None:
            return None, None
        if route_index == len(candidate):
            candidate.append([customer])
            loads.append(int(demands[customer]))
        else:
            candidate[route_index].insert(gap, customer)
            loads[route_index] += int(demands[customer])
    candidate_cost = _solution_cost(candidate, distances)
    return candidate, candidate_cost


def _route_elimination(
    routes: list[list[int]],
    distances: np.ndarray,
    demands: np.ndarray,
    capacity: int,
    max_vehicles: int | None,
    neighbours: list[np.ndarray],
    rng: np.random.Generator,
    deadline: float,
) -> list[list[int]] | None:
    if len(routes) <= 1 or time.perf_counter() >= deadline:
        return None
    chosen = min(
        range(len(routes)),
        key=lambda index: (sum(int(demands[node]) for node in routes[index]), len(routes[index])),
    )
    candidate = [route[:] for index, route in enumerate(routes) if index != chosen]
    removed = routes[chosen][:]
    loads = [sum(int(demands[node]) for node in route) for route in candidate]
    removed.sort(key=lambda node: int(demands[node]), reverse=True)
    for customer in removed:
        if time.perf_counter() >= deadline:
            return None
        route_index, gap = _insertion_position(
            customer,
            candidate,
            loads,
            demands,
            capacity,
            max_vehicles,
            neighbours,
            rng,
            distances,
            allow_new_route=False,
        )
        if route_index is None or gap is None:
            return None
        candidate[route_index].insert(gap, customer)
        loads[route_index] += int(demands[customer])
    return candidate


def solve(
    instance: VRPInstance,
    time_limit: float = 30.0,
    seed: int = 42,
    capacity: int | None = None,
    max_vehicles: int | None = None,
    demand_scale: float = 1.0,
    progress_callback: ProgressCallback | None = None,
) -> SolveResult:
    if not math.isfinite(time_limit) or time_limit <= 0 or time_limit > 30:
        raise ValueError("time_limit must be greater than 0 and no more than 30 seconds")
    if not math.isfinite(demand_scale) or demand_scale <= 0:
        raise ValueError("demand_scale must be finite and positive")
    if max_vehicles is not None and max_vehicles < 0:
        raise ValueError("max_vehicles cannot be negative")
    effective_capacity = instance.capacity if capacity is None else int(capacity)
    if effective_capacity <= 0:
        raise ValueError("capacity must be positive")

    started = time.perf_counter()
    safety_margin = min(0.7, max(0.01, time_limit * 0.03))
    deadline = started + max(0.001, time_limit - safety_margin)
    demands = np.zeros(instance.dimension, dtype=np.int64)
    for index, node_id in enumerate(instance.node_ids[1:], start=1):
        demands[index] = math.ceil(instance.demands[node_id] * demand_scale)
    settings = {
        "time_limit": time_limit,
        "seed": seed,
        "capacity": effective_capacity,
        "max_vehicles": max_vehicles,
        "demand_scale": demand_scale,
        "distance": "EUC_2D integer edge rounding",
        "fleet": "homogeneous",
        "objective": "total distance",
        "local_search_neighbors": 30,
        "quick_construction_neighbors": 12,
        "ruin_size_mean": 12,
        "ruin_size_std": 4,
        "annealing_temperature_fraction": 0.002,
        "annealing_cooling_factor": 0.9995,
    }
    is_benchmark = (
        effective_capacity == instance.capacity
        and max_vehicles is None
        and demand_scale == 1.0
    )
    mode = "benchmark" if is_benchmark and capacity is None else "scenario"
    distances = distance_matrix(instance)
    neighbours = _build_neighbours(
        distances,
        count=min(30, max(1, instance.dimension - 1)),
        deadline=deadline,
    )
    rng = np.random.default_rng(seed)
    construction_costs: list[dict[str, Any]] = []
    candidates: list[tuple[str, float | None, list[list[int]], int, float]] = []

    # A feasible singleton incumbent protects the run while construction proceeds.
    singleton = [[node] for node in range(1, instance.dimension)]
    if (
        all(int(demands[node]) <= effective_capacity for node in range(1, instance.dimension))
        and (max_vehicles is None or len(singleton) <= max_vehicles)
    ):
        candidates.append(
            ("singleton fallback", None, singleton, _solution_cost(singleton, distances), time.perf_counter() - started)
        )

    construction_deadline = min(deadline, started + min(5.5, max(0.01, (deadline - started) * 0.25)))
    lambdas = (0.6, 0.8, 1.0, 1.2, 1.4)
    for lam in lambdas:
        if time.perf_counter() >= construction_deadline:
            break
        route_set = _clarke_wright(
            distances, demands, effective_capacity, lam, construction_deadline, max_vehicles
        )
        if not route_set:
            continue
        construction_cost = _solution_cost(route_set, distances)
        construction_costs.append(
            {
                "method": "Clarke-Wright",
                "lambda": lam,
                "distance": construction_cost,
                "vehicles": len(route_set),
                "elapsed": time.perf_counter() - started,
            }
        )
        candidates.append(
            ("Clarke-Wright", lam, route_set, construction_cost, time.perf_counter() - started)
        )
        improved = _local_search(
            route_set,
            distances,
            demands,
            effective_capacity,
            neighbours,
            construction_deadline,
            max_passes=1,
            quick=True,
        )
        if improved and all(
            sum(int(demands[node]) for node in route) <= effective_capacity for route in improved
        ):
            candidates.append(
                (
                    "Clarke-Wright local",
                    lam,
                    improved,
                    _solution_cost(improved, distances),
                    time.perf_counter() - started,
                )
            )

    if time.perf_counter() < construction_deadline:
        sweep = _sweep_construction(instance, demands, effective_capacity, max_vehicles)
        if sweep:
            sweep_cost = _solution_cost(sweep, distances)
            construction_costs.append(
                {
                    "method": "Sweep",
                    "lambda": None,
                    "distance": sweep_cost,
                    "vehicles": len(sweep),
                    "elapsed": time.perf_counter() - started,
                }
            )
            candidates.append(("Sweep", None, sweep, sweep_cost, time.perf_counter() - started))
            improved = _local_search(
                sweep,
                distances,
                demands,
                effective_capacity,
                neighbours,
                construction_deadline,
                max_passes=1,
                quick=True,
            )
            if improved:
                candidates.append(
                    ("Sweep local", None, improved, _solution_cost(improved, distances), time.perf_counter() - started)
                )

    current_routes: list[list[int]] = []
    current_cost: int | None = None
    best_routes: list[list[int]] = []
    best_cost: int | None = None
    best_found_at: float | None = None
    if candidates:
        candidates.sort(key=lambda candidate: candidate[3])
        _, _, current_routes, current_cost, best_found_at = candidates[0]
        current_routes = [route[:] for route in current_routes]
        best_routes, best_cost = [route[:] for route in current_routes], current_cost

    best_history: list[tuple[float, int]] = []
    snapshots: list[dict[str, Any]] = []
    if best_cost is not None:
        best_history.append((time.perf_counter() - started, best_cost))

    callback_interval = 0.3
    last_callback = 0.0
    last_snapshot = 0.0
    iterations = 0
    best_construction = min(
        (entry["distance"] for entry in construction_costs if entry["method"] == "Clarke-Wright"),
        default=None,
    )
    starting_route_set = next(
        (
            [route[:] for route in candidate[2]]
            for candidate in sorted(candidates, key=lambda item: item[3])
            if candidate[0] == "Clarke-Wright"
        ),
        [],
    )
    starting_distance = (
        _solution_cost(starting_route_set, distances) if starting_route_set else None
    )
    current_temperature = max(2.0, float(current_cost or 1) * 0.002)
    while current_cost is not None and best_cost is not None and time.perf_counter() < deadline:
        iteration_started = time.perf_counter()
        proposal, proposal_cost = _ruin_recreate(
            current_routes,
            current_cost,
            distances,
            demands,
            effective_capacity,
            max_vehicles,
            neighbours,
            rng,
            deadline,
        )
        iterations += 1
        if proposal is not None and proposal_cost is not None:
            if proposal_cost < current_cost or rng.random() < math.exp(
                max(-40.0, (current_cost - proposal_cost) / max(current_temperature, 1e-9))
            ):
                current_routes, current_cost = proposal, proposal_cost
            if proposal_cost < best_cost:
                polished = _local_search(
                    proposal,
                    distances,
                    demands,
                    effective_capacity,
                    neighbours,
                    deadline,
                    max_passes=1,
                )
                polished_cost = _solution_cost(polished, distances)
                if polished_cost < best_cost and all(
                    sum(int(demands[node]) for node in route) <= effective_capacity
                    for route in polished
                ):
                    best_routes, best_cost = [route[:] for route in polished], polished_cost
                    current_routes, current_cost = [route[:] for route in polished], polished_cost
                    best_found_at = time.perf_counter() - started
                    best_history.append((best_found_at, best_cost))
                    snapshots.append(
                        {
                            "time": best_found_at,
                            "distance": best_cost,
                            "routes": [
                                [instance.node_ids[node] for node in [0, *route, 0]]
                                for route in best_routes
                            ],
                        }
                    )

        if iterations % 40 == 0 and current_cost is not None and len(current_routes) > 1:
            eliminated = _route_elimination(
                current_routes,
                distances,
                demands,
                effective_capacity,
                max_vehicles,
                neighbours,
                rng,
                deadline,
            )
            if eliminated:
                eliminated_cost = _solution_cost(eliminated, distances)
                if eliminated_cost <= current_cost:
                    current_routes, current_cost = eliminated, eliminated_cost
                    if eliminated_cost < best_cost:
                        best_routes, best_cost = [route[:] for route in eliminated], eliminated_cost
                        best_found_at = time.perf_counter() - started
                        best_history.append((best_found_at, best_cost))

        current_temperature *= 0.9995
        if iterations % 2500 == 0:
            current_temperature = max(current_temperature, float(current_cost) * 0.00015)
        elapsed_now = time.perf_counter() - started
        if best_cost is not None and elapsed_now - last_snapshot >= 1.0:
            if not snapshots or snapshots[-1]["distance"] != best_cost:
                snapshots.append(
                    {
                        "time": elapsed_now,
                        "distance": best_cost,
                        "routes": [
                            [instance.node_ids[node] for node in [0, *route, 0]]
                            for route in best_routes
                        ],
                    }
                )
            last_snapshot = elapsed_now
        if progress_callback is not None and elapsed_now - last_callback >= callback_interval and time.perf_counter() < deadline:
            progress_callback(
                {
                    "phase": "search",
                    "elapsed": elapsed_now,
                    "time_limit": time_limit,
                    "best_distance": best_cost,
                    "best_found_at": best_found_at,
                    "iterations": iterations,
                }
            )
            last_callback = elapsed_now
        if time.perf_counter() - iteration_started < 0.0002:
            current_temperature *= 0.999

    if best_cost is not None and (
        not snapshots or snapshots[-1]["distance"] != best_cost
    ):
        snapshots.append(
            {
                "time": time.perf_counter() - started,
                "distance": best_cost,
                "routes": [
                    [instance.node_ids[node] for node in [0, *route, 0]]
                    for route in best_routes
                ],
            }
        )
    elapsed = time.perf_counter() - started
    final_routes = [
        [instance.node_ids[node] for node in [0, *route, 0]] for route in best_routes
    ]
    final_starting_routes = [
        [instance.node_ids[node] for node in [0, *route, 0]]
        for route in starting_route_set
    ]
    validation = validate_solution(
        instance,
        final_routes,
        reported_distance=best_cost,
        capacity=effective_capacity,
        max_vehicles=max_vehicles,
        demand_scale=demand_scale,
    )
    if progress_callback is not None:
        progress_callback(
            {
                "phase": "complete",
                "elapsed": elapsed,
                "time_limit": time_limit,
                "best_distance": best_cost,
                "best_found_at": best_found_at,
                "iterations": iterations,
            }
        )
    improvement = (
        100.0 * (best_construction - best_cost) / best_construction
        if best_construction and best_cost is not None
        else None
    )
    return SolveResult(
        routes=final_routes,
        starting_routes=final_starting_routes,
        starting_distance=starting_distance,
        distance=validation.distance if validation.feasible else None,
        vehicles=len(final_routes),
        elapsed=elapsed,
        best_found_at=best_found_at,
        iterations=iterations,
        convergence_history=best_history,
        snapshots=snapshots,
        construction_costs=construction_costs,
        improvement_pct=improvement,
        settings=settings,
        mode=mode,
        validation={
            "feasible": validation.feasible,
            "reasons": list(validation.reasons),
            "route_loads": list(validation.route_loads),
            "distance": validation.distance,
        },
    )
