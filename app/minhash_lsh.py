from collections import defaultdict
import random

import numpy as np
import pandas as pd


def build_user_product_profiles(dataframe, min_products=2):
    required = {"user_id", "product_id"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют столбцы: {sorted(missing)}")

    pairs = dataframe[["user_id", "product_id"]].dropna().drop_duplicates()
    profiles = pairs.groupby("user_id")["product_id"].agg(set).to_dict()
    return {
        str(user): {str(product) for product in products}
        for user, products in profiles.items()
        if len(products) >= min_products
    }


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _next_prime(number):
    def is_prime(value):
        if value < 2:
            return False
        if value % 2 == 0:
            return value == 2
        divisor = 3
        while divisor * divisor <= value:
            if value % divisor == 0:
                return False
            divisor += 2
        return True

    candidate = max(2, int(number))
    while not is_prime(candidate):
        candidate += 1
    return candidate


def _make_hash_functions(num_perm, prime, seed):
    rng = random.Random(seed)
    pairs = set()
    while len(pairs) < num_perm:
        pairs.add((rng.randrange(1, prime), rng.randrange(0, prime)))
    ordered = sorted(pairs)
    # Перемешиваем не по значению, а фиксированным генератором, сохраняя reproducibility.
    rng.shuffle(ordered)
    a = np.asarray([pair[0] for pair in ordered], dtype=np.int64)
    b = np.asarray([pair[1] for pair in ordered], dtype=np.int64)
    return a, b


def minhash_signature(item_ids, a, b, prime):
    item_ids = np.asarray(list(item_ids), dtype=np.int64)
    if item_ids.size == 0:
        raise ValueError("Нельзя построить MinHash-подпись для пустого множества")
    values = (item_ids[:, None] * a[None, :] + b[None, :]) % prime
    return tuple(int(value) for value in values.min(axis=0))


def bands_of(signature, width):
    if width <= 0:
        raise ValueError("Ширина полосы должна быть положительной")
    return [tuple(signature[i:i + width]) for i in range(0, len(signature), width)]


def build_lsh_index(signatures, width):
    if width <= 0:
        raise ValueError("Ширина полосы должна быть положительной")
    index = defaultdict(set)
    for object_id, signature in signatures.items():
        for band_number, part in enumerate(bands_of(signature, width)):
            index[(band_number, part)].add(object_id)
    return index


def find_candidates(object_id, signatures, index, width):
    if object_id not in signatures:
        raise KeyError(f"Объект {object_id!r} отсутствует в подписях")
    candidates = set()
    for band_number, part in enumerate(bands_of(signatures[object_id], width)):
        candidates.update(index.get((band_number, part), set()))
    candidates.discard(object_id)
    return candidates


class MinHashLSH:
    def __init__(self, profiles, num_perm=128, band_width=4, seed=42):
        if num_perm <= 0:
            raise ValueError("num_perm должен быть положительным")
        if band_width <= 0:
            raise ValueError("band_width должен быть положительным")
        if not profiles:
            raise ValueError("Нет пользовательских профилей для MinHash")

        self.profiles = {str(key): set(value) for key, value in profiles.items()}
        self.num_perm = int(num_perm)
        self.band_width = int(band_width)
        self.product_to_id = {
            product: i
            for i, product in enumerate(sorted({p for values in self.profiles.values() for p in values}), start=1)
        }
        self.prime = _next_prime(max(1_000_003, len(self.product_to_id) + 1))
        self.a, self.b = _make_hash_functions(self.num_perm, self.prime, seed)

        self.signatures = {}
        for user, products in self.profiles.items():
            ids = [self.product_to_id[p] for p in products]
            self.signatures[user] = minhash_signature(ids, self.a, self.b, self.prime)

        self.index = build_lsh_index(self.signatures, self.band_width)

    @property
    def band_count(self):
        return (self.num_perm + self.band_width - 1) // self.band_width

    def find_similar(self, user_id, limit=10, min_similarity=0.0):
        user_id = str(user_id)
        if user_id not in self.profiles:
            raise KeyError(f"Пользователь {user_id!r} не найден или у него меньше двух товаров")

        candidates = find_candidates(user_id, self.signatures, self.index, self.band_width)
        query_products = self.profiles[user_id]
        results = []
        for candidate in candidates:
            similarity = jaccard(query_products, self.profiles[candidate])
            if similarity >= min_similarity:
                results.append({
                    "user_id": candidate,
                    "similarity": float(similarity),
                    "common_products": int(len(query_products & self.profiles[candidate])),
                    "products_count": int(len(self.profiles[candidate])),
                })

        results.sort(key=lambda item: (-item["similarity"], item["user_id"]))
        return results[:limit], len(candidates)
