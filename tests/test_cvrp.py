from __future__ import annotations

import time
import unittest

import numpy as np

from cvrp.distance import distance_matrix
from cvrp.parser import parse_vrp_text
from cvrp.solve import _clarke_wright
from cvrp.validator import validate_solution


TINY = """\
NAME : tiny
TYPE : CVRP
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 4
NODE_COORD_SECTION
1 0 0
2 1 0
3 2 0
4 0 1
DEMAND_SECTION
1 0
2 2
3 2
4 2
DEPOT_SECTION
1
-1
EOF
"""


class ParserTests(unittest.TestCase):
    def test_whitespace_original_ids_and_required_sections(self) -> None:
        text = TINY.replace("NAME : tiny", "NAME\t:\ttiny").replace(
            "DIMENSION : 4", "DIMENSION   :\t4"
        )
        instance = parse_vrp_text(text, "odd-name.vrp")
        self.assertEqual(instance.depot, 1)
        self.assertEqual(instance.node_ids, (1, 2, 3, 4))
        self.assertEqual(instance.customers, (2, 3, 4))

    def test_missing_section_mismatched_dimension_and_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing section"):
            parse_vrp_text(TINY.replace("DEMAND_SECTION\n1 0\n2 2\n3 2\n4 2\n", ""))
        with self.assertRaisesRegex(ValueError, "DIMENSION"):
            parse_vrp_text(TINY.replace("DIMENSION : 4", "DIMENSION : 5"))
        with self.assertRaisesRegex(ValueError, "duplicate coordinate"):
            parse_vrp_text(TINY.replace("4 0 1\n", "3 0 1\n"))

    def test_unsupported_distance_and_invalid_demands(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported EDGE_WEIGHT_TYPE"):
            parse_vrp_text(TINY.replace("EUC_2D", "GEO"))
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            parse_vrp_text(TINY.replace("2 2\n", "2 5\n", 1))
        with self.assertRaisesRegex(ValueError, "negative demand"):
            parse_vrp_text(TINY.replace("2 2\n", "2 -1\n", 1))

    def test_depot_must_be_terminated_and_have_zero_demand(self) -> None:
        with self.assertRaisesRegex(ValueError, "end with -1"):
            parse_vrp_text(TINY.replace("-1\nEOF", "EOF"))
        with self.assertRaisesRegex(ValueError, "depot demand must be zero"):
            parse_vrp_text(TINY.replace("1 0\n2 2", "1 1\n2 2"))


class DistanceAndSolverTests(unittest.TestCase):
    def test_euc_2d_rounds_each_edge_half_up(self) -> None:
        text = TINY.replace("DIMENSION : 4", "DIMENSION : 2").replace(
            "CAPACITY : 4", "CAPACITY : 10"
        )
        text = text.replace("2 1 0", "2 2.5 0")
        text = text.replace("3 2 0\n4 0 1\n", "")
        text = text.replace("3 2\n4 2\n", "")
        instance = parse_vrp_text(text)
        matrix = distance_matrix(instance)
        self.assertEqual(int(matrix[0, 1]), 3)
        validated = validate_solution(instance, [[1, 2, 1]])
        self.assertTrue(validated.feasible, validated.reasons)
        self.assertEqual(validated.distance, 6)

    def test_clarke_wright_merges_feasible_endpoints(self) -> None:
        instance = parse_vrp_text(TINY)
        matrix = distance_matrix(instance)
        demand = np.asarray([0, 2, 2, 2], dtype=np.int64)
        routes = _clarke_wright(
            matrix, demand, 4, 1.0, time.perf_counter() + 2.0, None
        )
        self.assertEqual(len(routes), 2)
        self.assertEqual(sorted(node for route in routes for node in route), [1, 2, 3])
        self.assertTrue(all(sum(int(demand[node]) for node in route) <= 4 for route in routes))


class ValidatorTests(unittest.TestCase):
    def test_duplicate_and_missing_customers_are_rejected(self) -> None:
        instance = parse_vrp_text(TINY)
        duplicate = validate_solution(instance, [[1, 2, 3, 2, 1]])
        missing = validate_solution(instance, [[1, 2, 1], [1, 3, 1]])
        self.assertFalse(duplicate.feasible)
        self.assertTrue(any("duplicate customer" in reason for reason in duplicate.reasons))
        self.assertFalse(missing.feasible)
        self.assertTrue(any("missing customer" in reason for reason in missing.reasons))

    def test_capacity_and_reported_distance_are_independently_checked(self) -> None:
        instance = parse_vrp_text(TINY)
        overloaded = validate_solution(instance, [[1, 2, 3, 4, 1]])
        mismatched_distance = validate_solution(
            instance, [[1, 2, 1], [1, 3, 1], [1, 4, 1]], reported_distance=0
        )
        self.assertFalse(overloaded.feasible)
        self.assertTrue(any("exceeds capacity" in reason for reason in overloaded.reasons))
        self.assertFalse(mismatched_distance.feasible)
        self.assertTrue(any("reported distance" in reason for reason in mismatched_distance.reasons))


if __name__ == "__main__":
    unittest.main()
