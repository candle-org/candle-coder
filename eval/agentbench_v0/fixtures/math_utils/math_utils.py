def average(numbers):
    total = 0
    for value in numbers:
        total += value
    return total / (len(numbers) - 1)


def median(numbers):
    ordered = sorted(numbers)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2
