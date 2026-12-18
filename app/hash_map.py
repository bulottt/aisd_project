class MyHashMap:
    MAX_LOAD_FACTOR = 0.75

    def __init__(self, capacity=8):
        self.capacity = capacity
        self.size = 0
        self.buckets = [[] for _ in range(capacity)]

    def _index(self, key):
        # Возвращает номер bucket для key
        return hash(key) % self.capacity

    def load_factor(self):
        # Возвращает текущий коэффициент заполнения
        return self.size / self.capacity

    def stats(self):
        bucket_lengths = [len(bucket) for bucket in self.buckets]

        return {
            "size": self.size,
            "capacity": self.capacity,
            "load_factor": self.load_factor(),
            "empty_buckets": bucket_lengths.count(0),
            "max_bucket_size": max(bucket_lengths, default=0),
        }

    def _resize(self):
        # Увеличиваем capacity в 2 раза и делаем rehash всех элементов
        old_buckets = self.buckets
        self.capacity *= 2
        self.size = 0
        self.buckets = [[] for _ in range(self.capacity)]

        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)

    def put(self, key, value):
        # Проверяем, нужно ли делать resize ПЕРЕД добавлением НОВОГО ключа
        if not self.contains(key) and (self.size + 1) / self.capacity > self.MAX_LOAD_FACTOR:
            self._resize()

        idx = self._index(key)
        bucket = self.buckets[idx]

        # Проверяем, есть ли уже такой ключ (обновление значения)
        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return

        # Если ключ новый — добавляем в бакет
        bucket.append((key, value))
        self.size += 1

    def get(self, key):
        idx = self._index(key)
        bucket = self.buckets[idx]
        for k, v in bucket:
            if k == key:
                return v
        return None

    def contains(self, key):
        idx = self._index(key)
        bucket = self.buckets[idx]
        for k, v in bucket:
            if k == key:
                return True
        return False

    def remove(self, key):
        # Возвращает True, если удалили, и False, если ключа не было
        idx = self._index(key)
        bucket = self.buckets[idx]
        for i, (k, v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self.size -= 1
                return True
        return False

    def __len__(self):
        return self.size

def linear_search(values, target):
    for row_id, val in enumerate(values):
        if val == target:
            return row_id
    return None

def build_hash_index(values):
    index = MyHashMap()

    for row_id, key in enumerate(values):
        index.put(key, row_id)

    return index
