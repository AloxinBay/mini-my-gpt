"""Базовые функции и типы данных."""


def factorial(n):
    """Считает факториал числа n рекурсивно."""
    if n <= 1:
        return 1
    return n * factorial(n - 1)


def fibonacci(n):
    """Возвращает n-е число Фибоначчи."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def is_prime(n):
    """Проверяет, является ли число простым."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(n ** 0.5) + 1, 2):
        if n % i == 0:
            return False
    return True


def gcd(a, b):
    """Наибольший общий делитель алгоритмом Евклида."""
    while b:
        a, b = b, a % b
    return a


def reverse_string(s):
    """Разворот строки."""
    return s[::-1]


def count_words(text):
    """Считает количество слов в тексте."""
    return len(text.split())


def sum_digits(n):
    """Сумма цифр числа."""
    total = 0
    n = abs(n)
    while n > 0:
        total += n % 10
        n //= 10
    return total


def is_palindrome(s):
    """Проверка строки на палиндром."""
    s = s.lower().replace(" ", "")
    return s == s[::-1]


def average(numbers):
    """Среднее арифметическое списка."""
    if not numbers:
        return 0
    return sum(numbers) / len(numbers)


def find_max(numbers):
    """Максимум списка без встроенной max()."""
    if not numbers:
        return None
    result = numbers[0]
    for n in numbers[1:]:
        if n > result:
            result = n
    return result


if __name__ == "__main__":
    print(factorial(5))
    print(fibonacci(10))
    print(is_prime(17))
    print(gcd(12, 18))
    print(reverse_string("hello"))
