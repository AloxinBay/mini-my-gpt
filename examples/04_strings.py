"""Работа со строками."""


def to_uppercase(s):
    """Перевод в верхний регистр."""
    return s.upper()


def to_lowercase(s):
    """Перевод в нижний регистр."""
    return s.lower()


def capitalize_words(s):
    """Каждое слово с большой буквы."""
    return " ".join(word.capitalize() for word in s.split())


def remove_vowels(s):
    """Удалить гласные."""
    vowels = "aeiouAEIOU"
    return "".join(c for c in s if c not in vowels)


def count_vowels(s):
    """Посчитать гласные."""
    vowels = "aeiouAEIOU"
    return sum(1 for c in s if c in vowels)


def count_consonants(s):
    """Посчитать согласные."""
    vowels = "aeiouAEIOU"
    return sum(1 for c in s if c.isalpha() and c not in vowels)


def is_anagram(s1, s2):
    """Проверка анаграммы."""
    return sorted(s1.lower().replace(" ", "")) == sorted(s2.lower().replace(" ", ""))


def char_frequency(s):
    """Частота символов в строке."""
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    return freq


def longest_word(sentence):
    """Самое длинное слово в предложении."""
    words = sentence.split()
    if not words:
        return ""
    return max(words, key=len)


def reverse_words(sentence):
    """Развернуть порядок слов."""
    return " ".join(sentence.split()[::-1])


def remove_duplicates(s):
    """Удалить повторяющиеся символы, сохранив порядок."""
    seen = set()
    result = []
    for c in s:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return "".join(result)


def is_substring(needle, haystack):
    """Проверка, является ли needle подстрокой haystack."""
    return needle in haystack


def common_prefix(strings):
    """Найти общий префикс списка строк."""
    if not strings:
        return ""
    prefix = strings[0]
    for s in strings[1:]:
        while not s.startswith(prefix):
            prefix = prefix[:-1]
            if not prefix:
                return ""
    return prefix


def title_case(s):
    """Заголовочный регистр."""
    return s.title()


def split_camel_case(s):
    """Разделить camelCase на слова."""
    result = []
    current = ""
    for c in s:
        if c.isupper() and current:
            result.append(current)
            current = c.lower()
        else:
            current += c
    if current:
        result.append(current)
    return result
