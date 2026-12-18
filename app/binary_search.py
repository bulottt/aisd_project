def binary_search_first(values, target):
    """
    Находит первое вхождение target в отсортированном по возрастанию массиве.

    Возвращает индекс элемента или None, если target отсутствует.
    Сложность: O(log n).
    """
    left = 0
    right = len(values)  # правая граница не включается

    # Находим позицию первого элемента, который >= target.
    while left < right:
        mid = (left + right) // 2

        if values[mid] < target:
            left = mid + 1
        else:
            right = mid

    # Проверяем, действительно ли найденное значение равно target.
    if left < len(values) and values[left] == target:
        return left

    return None
