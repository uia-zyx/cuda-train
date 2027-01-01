"""CPU-only examples from CS Foundations, Python lesson."""
apples = 3
price = 20
print(apples * price)
name = "Ира"
print("Привет, " + name)
numbers = [3, 5, 7]
print(numbers[0])
print(numbers[2])
numbers.append(9)
print(numbers)
print(len(numbers))
numbers = [3, 5, 7]
total = 0
for number in numbers:
    total = total + number
print(total)
total = 0
for number in numbers:
    if number > 4:
        total = total + number
print(total)


def sum_numbers(numbers):
    total = 0
    for number in numbers:
        total = total + number
    return total


print(sum_numbers([1, 2, 3]))
print(sum_numbers([]))
assert sum_numbers([1, 2, 3]) == 6
assert sum_numbers([]) == 0
assert sum_numbers([4, -1, 7]) == 10
