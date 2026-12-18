class SegmentTree:
    def __init__(self, a):
        self.n = len(a)
        self.original_array = list(a)
        if self.n == 0:
            self.tree = []
            return
        self.tree = [0] * (4 * self.n)
        self._build(1, 0, self.n - 1)

    def _build(self, v, tl, tr):
        if tl == tr:
            self.tree[v] = self.original_array[tl]
            return
        tm = (tl + tr) // 2
        self._build(2 * v, tl, tm)
        self._build(2 * v + 1, tm + 1, tr)
        self.tree[v] = self.tree[2 * v] + self.tree[2 * v + 1]

    def query(self, l, r):
        if self.n == 0 or l > r or l < 0 or r >= self.n:
            return 0
        return self._query(1, 0, self.n - 1, l, r)

    def _query(self, v, tl, tr, l, r):
        if l > r:
            return 0
        if l == tl and r == tr:
            return self.tree[v]

        tm = (tl + tr) // 2
        left_res = self._query(2 * v, tl, tm, l, min(r, tm))
        right_res = self._query(2 * v + 1, tm + 1, tr, max(l, tm + 1), r)
        return left_res + right_res

    def update(self, pos, value):
        if pos < 0 or pos >= self.n:
            return
        self.original_array[pos] = value
        self._update(1, 0, self.n - 1, pos, value)

    def _update(self, v, tl, tr, pos, value):
        if tl == tr:
            self.tree[v] = value
            return

        tm = (tl + tr) // 2
        if pos <= tm:
            self._update(2 * v, tl, tm, pos, value)
        else:
            self._update(2 * v + 1, tm + 1, tr, pos, value)

        self.tree[v] = self.tree[2 * v] + self.tree[2 * v + 1]
