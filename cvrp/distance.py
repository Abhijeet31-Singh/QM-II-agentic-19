from __future__ import annotations

import math

import numpy as np

from .parser import VRPInstance


def distance_matrix(instance: VRPInstance) -> np.ndarray:
    points = np.asarray([instance.coordinates[node_id] for node_id in instance.node_ids], dtype=np.float64)
    delta = points[:, None, :] - points[None, :, :]
    distances = np.floor(np.sqrt(np.sum(delta * delta, axis=2)) + 0.5)
    return distances.astype(np.int32)


def euclidean_edge_distance(
    first: tuple[float, float],
    second: tuple[float, float],
) -> int:
    dx, dy = first[0] - second[0], first[1] - second[1]
    return math.floor(math.sqrt(dx * dx + dy * dy) + 0.5)
