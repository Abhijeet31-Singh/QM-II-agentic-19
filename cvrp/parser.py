from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
import math


@dataclass(frozen=True)
class VRPInstance:
    name: str
    dimension: int
    edge_weight_type: str
    capacity: int
    depot: int
    coordinates: dict[int, tuple[float, float]]
    demands: dict[int, int]
    node_ids: tuple[int, ...]

    @property
    def customers(self) -> tuple[int, ...]:
        return tuple(node_id for node_id in self.node_ids if node_id != self.depot)

    @property
    def total_demand(self) -> int:
        return sum(self.demands[node_id] for node_id in self.customers)


def parse_vrp_file(path: str | Path) -> VRPInstance:
    file_path = Path(path)
    return parse_vrp_text(file_path.read_text(encoding="utf-8-sig"), file_path.name)


def parse_vrp_text(text: str, source_name: str = "uploaded file") -> VRPInstance:
    header: dict[str, str] = {}
    coordinates: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    depots: list[int] = []
    section: str | None = None
    seen_sections: set[str] = set()
    depot_terminated = False

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "EOF":
            break
        if upper in {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}:
            if upper in seen_sections:
                raise ValueError(f"{source_name}:{line_number}: duplicate {upper}")
            seen_sections.add(upper)
            section = upper
            continue

        if section == "NODE_COORD_SECTION":
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"{source_name}:{line_number}: expected node ID and two coordinates")
            try:
                node_id = int(fields[0])
                x, y = float(fields[1]), float(fields[2])
            except ValueError as exc:
                raise ValueError(f"{source_name}:{line_number}: invalid coordinate row") from exc
            if node_id in coordinates:
                raise ValueError(f"{source_name}:{line_number}: duplicate coordinate ID {node_id}")
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(f"{source_name}:{line_number}: coordinates must be finite")
            coordinates[node_id] = (x, y)
            continue

        if section == "DEMAND_SECTION":
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"{source_name}:{line_number}: expected node ID and demand")
            try:
                node_id, demand = int(fields[0]), int(fields[1])
            except ValueError as exc:
                raise ValueError(f"{source_name}:{line_number}: invalid demand row") from exc
            if node_id in demands:
                raise ValueError(f"{source_name}:{line_number}: duplicate demand ID {node_id}")
            demands[node_id] = demand
            continue

        if section == "DEPOT_SECTION":
            fields = line.split()
            for field in fields:
                try:
                    node_id = int(field)
                except ValueError as exc:
                    raise ValueError(f"{source_name}:{line_number}: invalid depot ID") from exc
                if node_id == -1:
                    depot_terminated = True
                    section = None
                    break
                depots.append(node_id)
            continue

        if ":" not in line:
            raise ValueError(f"{source_name}:{line_number}: expected a header key/value or section")
        key, value = line.split(":", 1)
        key = key.strip().upper()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"{source_name}:{line_number}: empty header key or value")
        if key in header:
            raise ValueError(f"{source_name}:{line_number}: duplicate header {key}")
        header[key] = value

    required_headers = ("DIMENSION", "CAPACITY", "EDGE_WEIGHT_TYPE")
    missing_headers = [key for key in required_headers if key not in header]
    if missing_headers:
        raise ValueError(f"{source_name}: missing header(s): {', '.join(missing_headers)}")

    try:
        dimension = int(header["DIMENSION"])
        capacity = int(header["CAPACITY"])
    except ValueError as exc:
        raise ValueError(f"{source_name}: DIMENSION and CAPACITY must be integers") from exc
    if dimension < 2:
        raise ValueError(f"{source_name}: DIMENSION must include a depot and at least one customer")
    if capacity <= 0:
        raise ValueError(f"{source_name}: CAPACITY must be positive")

    edge_weight_type = header["EDGE_WEIGHT_TYPE"].upper()
    if edge_weight_type != "EUC_2D":
        raise ValueError(
            f"{source_name}: unsupported EDGE_WEIGHT_TYPE {edge_weight_type!r}; only EUC_2D is supported"
        )
    if "TYPE" in header and header["TYPE"].upper() != "CVRP":
        raise ValueError(f"{source_name}: unsupported TYPE {header['TYPE']!r}; only CVRP is supported")

    required_sections = {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}
    missing_sections = sorted(required_sections - seen_sections)
    if missing_sections:
        raise ValueError(f"{source_name}: missing section(s): {', '.join(missing_sections)}")
    if not depot_terminated:
        raise ValueError(f"{source_name}: DEPOT_SECTION must end with -1")
    if len(coordinates) != dimension:
        raise ValueError(
            f"{source_name}: DIMENSION is {dimension}, but {len(coordinates)} coordinate IDs were read"
        )
    if len(demands) != dimension:
        raise ValueError(
            f"{source_name}: DIMENSION is {dimension}, but {len(demands)} demand IDs were read"
        )
    coordinate_ids, demand_ids = set(coordinates), set(demands)
    if coordinate_ids != demand_ids:
        missing_demands = sorted(coordinate_ids - demand_ids)
        missing_coordinates = sorted(demand_ids - coordinate_ids)
        raise ValueError(
            f"{source_name}: coordinate/demand IDs differ "
            f"(missing demands: {missing_demands[:8]}, missing coordinates: {missing_coordinates[:8]})"
        )
    if len(depots) != 1:
        raise ValueError(f"{source_name}: expected exactly one depot ID before -1")
    depot = depots[0]
    if depot not in coordinates:
        raise ValueError(f"{source_name}: depot ID {depot} has no coordinate/demand record")
    if demands[depot] != 0:
        raise ValueError(f"{source_name}: depot demand must be zero")

    for node_id, demand in demands.items():
        if demand < 0:
            raise ValueError(f"{source_name}: node {node_id} has negative demand")
        if node_id != depot and demand > capacity:
            raise ValueError(
                f"{source_name}: node {node_id} demand {demand} exceeds capacity {capacity}"
            )

    node_ids = (depot,) + tuple(node_id for node_id in coordinates if node_id != depot)
    return VRPInstance(
        name=header.get("NAME", Path(source_name).stem),
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        capacity=capacity,
        depot=depot,
        coordinates=coordinates,
        demands=demands,
        node_ids=node_ids,
    )
