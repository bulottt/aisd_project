import unittest

import numpy as np
import pandas as pd

from app.anomaly_detection import find_purchase_anomalies, iqr_mask
from app.binary_heap import BinaryMaxHeap
from app.binary_search import binary_search_first
from app.bootstrap_analysis import analyze_user_spending, bootstrap
from app.hash_map import MyHashMap
from app.minhash_lsh import MinHashLSH, build_user_product_profiles, jaccard
from app.pagerank import build_purchase_graph, pagerank
from app.segment_tree import SegmentTree


class TestHashMap(unittest.TestCase):
    def test_put_get_update_and_remove(self):
        table = MyHashMap(4)
        table.put("a", 10)
        self.assertEqual(table.get("a"), 10)
        table.put("a", 20)
        self.assertEqual(table.get("a"), 20)
        self.assertEqual(len(table), 1)
        self.assertTrue(table.remove("a"))
        self.assertFalse(table.remove("a"))

    def test_collisions(self):
        table = MyHashMap(8)
        for key in (1, 9, 17, 25):
            table.put(key, key * 10)
        self.assertEqual([table.get(key) for key in (1, 9, 17, 25)], [10, 90, 170, 250])

    def test_resize_keeps_all_values(self):
        table = MyHashMap(4)
        for key, value in ((1, "A"), (2, "B"), (3, "C"), (4, "D")):
            table.put(key, value)
        self.assertEqual(table.capacity, 8)
        self.assertEqual([table.get(key) for key in (1, 2, 3, 4)], ["A", "B", "C", "D"])


class TestBinarySearch(unittest.TestCase):
    def test_finds_existing_value(self):
        self.assertEqual(binary_search_first([1, 3, 5, 7, 9], 7), 3)

    def test_returns_first_duplicate(self):
        self.assertEqual(binary_search_first([1, 2, 2, 2, 4], 2), 1)

    def test_returns_none_for_missing_value(self):
        self.assertIsNone(binary_search_first([1, 3, 5, 7], 4))

    def test_empty_list(self):
        self.assertIsNone(binary_search_first([], 10))


class TestSegmentTree(unittest.TestCase):
    def setUp(self):
        self.tree = SegmentTree([2, 5, 1, 4, 3, 7, 6, 8])

    def test_build_and_range_sum(self):
        self.assertEqual(self.tree.tree[1], 36)
        self.assertEqual(self.tree.query(2, 6), 21)

    def test_update_changes_range_sum(self):
        self.tree.update(3, 10)
        self.assertEqual(self.tree.query(0, 7), 42)
        self.assertEqual(self.tree.query(2, 6), 27)

    def test_invalid_range_returns_zero(self):
        self.assertEqual(self.tree.query(-1, 4), 0)
        self.assertEqual(self.tree.query(5, 3), 0)


class TestBinaryMaxHeap(unittest.TestCase):
    def test_pop_returns_values_in_descending_order(self):
        heap = BinaryMaxHeap()
        for value in (3, 10, 1, 7, 5):
            heap.push((value, str(value)))
        self.assertEqual([heap.pop()[0] for _ in range(5)], [10, 7, 5, 3, 1])
        self.assertTrue(heap.is_empty())

    def test_peek_does_not_remove_item(self):
        heap = BinaryMaxHeap()
        heap.push((5, "purchase"))
        self.assertEqual(heap.peek(), (5, "purchase"))
        self.assertEqual(len(heap), 1)


class TestPageRank(unittest.TestCase):
    def test_scores_sum_to_one(self):
        graph = {
            "user:1": {"product:1": 1},
            "product:1": {"user:1": 1, "user:2": 1},
            "user:2": {"product:1": 1},
        }
        scores = pagerank(graph)
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
        self.assertEqual(set(scores), set(graph))

    def test_builds_user_product_graph(self):
        frame = pd.DataFrame({
            "user_id": ["u1", "u1", "u2"],
            "product_id": ["p1", "p1", "p1"],
        })
        graph = build_purchase_graph(frame)
        self.assertEqual(graph["user:u1"]["product:p1"], 2)
        self.assertEqual(graph["product:p1"]["user:u1"], 2)
        self.assertEqual(graph["user:u2"]["product:p1"], 1)


class TestBootstrap(unittest.TestCase):
    def test_results_are_reproducible_with_seed(self):
        values = [10, 20, 30, 40]
        first = bootstrap(values, repeats=100, seed=7)
        second = bootstrap(values, repeats=100, seed=7)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 100)

    def test_rejects_insufficient_values(self):
        with self.assertRaises(ValueError):
            bootstrap([10], repeats=10)

    def test_calculates_spending_per_user_for_selected_year(self):
        frame = pd.DataFrame({
            "user_id": ["u1", "u1", "u2", "u2", "u3"],
            "price": [10, 5, 20, 10, 100],
            "quantity": [2, 1, 1, 2, 1],
            "created_at": [
                "2025-01-01", "2025-02-01", "2025-03-01",
                "2025-04-01", "2024-01-01",
            ],
        })
        result = analyze_user_spending(frame, year=2025, repeats=50, seed=3)
        self.assertEqual(result["users_count"], 2)
        self.assertEqual(result["purchases_count"], 4)
        self.assertAlmostEqual(result["mean"], 32.5)
        self.assertLessEqual(result["ci_low"], result["ci_high"])


class TestMinHashLSH(unittest.TestCase):
    def test_profiles_contain_unique_products(self):
        frame = pd.DataFrame({
            "user_id": ["u1", "u1", "u1", "u2"],
            "product_id": ["p1", "p1", "p2", "p3"],
        })
        profiles = build_user_product_profiles(frame, min_products=2)
        self.assertEqual(profiles, {"u1": {"p1", "p2"}})

    def test_jaccard_similarity(self):
        self.assertAlmostEqual(jaccard({"a", "b", "c"}, {"b", "c", "d"}), 0.5)
        self.assertEqual(jaccard(set(), set()), 1.0)

    def test_finds_user_with_identical_profile(self):
        profiles = {
            "u1": {"p1", "p2", "p3"},
            "u2": {"p1", "p2", "p3"},
            "u3": {"p4", "p5", "p6"},
        }
        model = MinHashLSH(profiles, num_perm=32, band_width=4, seed=11)
        results, candidate_count = model.find_similar("u1", limit=10)
        self.assertGreaterEqual(candidate_count, 1)
        match = next(item for item in results if item["user_id"] == "u2")
        self.assertEqual(match["similarity"], 1.0)
        self.assertEqual(match["common_products"], 3)

    def test_unknown_user_raises_key_error(self):
        model = MinHashLSH({"u1": {"p1", "p2"}}, num_perm=8, band_width=2)
        with self.assertRaises(KeyError):
            model.find_similar("missing")


class TestAnomalyDetection(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "purchase_id": [f"p{i}" for i in range(31)],
            "quantity": [1] * 30 + [100],
            "price": [10.0] * 30 + [1000.0],
            "category": ["general"] * 31,
        })

    def test_iqr_marks_extreme_value(self):
        mask = iqr_mask(pd.Series([10, 11, 9, 10, 12, 1000]))
        self.assertTrue(bool(mask.iloc[-1]))
        self.assertFalse(bool(mask.iloc[0]))

    def test_finds_and_ranks_unusual_purchases(self):
        result = find_purchase_anomalies(
            self.frame, top_k=5, n_estimators=50,
            max_samples=32, contamination=0.05, random_state=4,
        )
        self.assertEqual(result["rows_count"], 31)
        self.assertEqual(len(result["top"]), 5)
        self.assertEqual(result["top"][0]["purchase_id"], "p30")
        self.assertEqual(result["top"][0]["total_amount"], 100000.0)
        self.assertTrue(all(row["rank"] >= 1 for row in result["top"]))

    def test_rejects_non_positive_top_k(self):
        with self.assertRaises(ValueError):
            find_purchase_anomalies(self.frame, top_k=0)


if __name__ == "__main__":
    unittest.main()
