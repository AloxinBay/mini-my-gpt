"""Практические утилиты."""
import math
import random


def roll_dice(sides=6, count=1):
    """Бросить count кубиков с sides гранями."""
    return [random.randint(1, sides) for _ in range(count)]


def shuffle_list(arr):
    """Случайно перемешать список."""
    arr = list(arr)
    for i in range(len(arr) - 1, 0, -1):
        j = random.randint(0, i)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def random_password(length=12):
    """Сгенерировать случайный пароль."""
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%"
    return "".join(random.choice(chars) for _ in range(length))


def celsius_to_fahrenheit(c):
    """Цельсии в Фаренгейты."""
    return c * 9 / 5 + 32


def fahrenheit_to_celsius(f):
    """Фаренгейты в Цельсии."""
    return (f - 32) * 5 / 9


def km_to_miles(km):
    """Километры в мили."""
    return km * 0.621371


def miles_to_km(miles):
    """Мили в километры."""
    return miles / 0.621371


def calculate_bmi(weight_kg, height_m):
    """Расчёт индекса массы тела."""
    if height_m <= 0:
        raise ValueError("Рост должен быть положительным")
    return weight_kg / (height_m ** 2)


def bmi_category(bmi):
    """Категория BMI."""
    if bmi < 18.5:
        return "Недостаточный вес"
    if bmi < 25:
        return "Норма"
    if bmi < 30:
        return "Избыточный вес"
    return "Ожирение"


def compound_interest(principal, rate, years, n=1):
    """Сложные проценты. rate в десятичной (0.05 = 5%)."""
    return principal * (1 + rate / n) ** (n * years)


def distance_2d(x1, y1, x2, y2):
    """Евклидово расстояние между двумя точками."""
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def circle_area(radius):
    """Площадь круга."""
    return math.pi * radius ** 2


def triangle_area(base, height):
    """Площадь треугольника."""
    return 0.5 * base * height


def to_binary(n):
    """Десятичное в двоичное."""
    if n == 0:
        return "0"
    result = ""
    n = abs(n)
    while n > 0:
        result = str(n % 2) + result
        n //= 2
    return result


def from_binary(s):
    """Двоичное в десятичное."""
    return int(s, 2)


def chunks(lst, size):
    """Разбить список на куски размера size."""
    return [lst[i : i + size] for i in range(0, len(lst), size)]


def flatten(nested):
    """Развернуть вложенные списки в один."""
    result = []
    for item in nested:
        if isinstance(item, (list, tuple)):
            result.extend(flatten(item))
        else:
            result.append(item)
    return result


def deep_copy_list(lst):
    """Глубокая копия списка."""
    return [deep_copy_list(item) if isinstance(item, list) else item for item in lst]


def remove_duplicates_keep_order(lst):
    """Удалить дубликаты сохранив порядок."""
    seen = set()
    result = []
    for item in lst:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def group_by(items, key_fn):
    """Сгруппировать элементы по ключу."""
    groups = {}
    for item in items:
        k = key_fn(item)
        if k not in groups:
            groups[k] = []
        groups[k].append(item)
    return groups
