class BinaryMaxHeap:
    def __init__(self):
        self.data = []

    def __len__(self):
        return len(self.data)

    def is_empty(self):
        return len(self.data) == 0

    def push(self, item):
        self.data.append(item)
        self._sift_up(len(self.data) - 1)

    def peek(self):
        if self.is_empty():
            raise IndexError("Куча пуста")
        return self.data[0]

    def pop(self):
        if self.is_empty():
            raise IndexError("Куча пуста")

        maximum = self.data[0]
        last = self.data.pop()

        if self.data:
            self.data[0] = last
            self._sift_down(0)

        return maximum

    def _sift_up(self, index):
        while index > 0:
            parent = (index - 1) // 2

            if self.data[parent] >= self.data[index]:
                break

            self.data[parent], self.data[index] = (
                self.data[index], self.data[parent]
            )
            index = parent

    def _sift_down(self, index):
        size = len(self.data)

        while True:
            left = 2 * index + 1
            right = 2 * index + 2
            largest = index

            if left < size and self.data[left] > self.data[largest]:
                largest = left

            if right < size and self.data[right] > self.data[largest]:
                largest = right

            if largest == index:
                break

            self.data[index], self.data[largest] = (
                self.data[largest], self.data[index]
            )
            index = largest
