<?php
// Базовые конструкции PHP

declare(strict_types=1);

function factorial(int $n): int {
    if ($n < 0) {
        throw new InvalidArgumentException('отрицательное');
    }
    $result = 1;
    for ($i = 2; $i <= $n; $i++) {
        $result *= $i;
    }
    return $result;
}

function fibonacci(int $n): int {
    if ($n < 2) return $n;
    [$a, $b] = [0, 1];
    for ($i = 2; $i <= $n; $i++) {
        [$a, $b] = [$b, $a + $b];
    }
    return $b;
}

function isPrime(int $n): bool {
    if ($n < 2) return false;
    if ($n < 4) return true;
    if ($n % 2 === 0) return false;
    for ($i = 3; $i * $i <= $n; $i += 2) {
        if ($n % $i === 0) return false;
    }
    return true;
}

function reverseString(string $s): string {
    return strrev($s);
}

function isPalindrome(string $s): bool {
    $clean = strtolower(preg_replace('/[^A-Za-zА-Яа-я0-9]/u', '', $s));
    return $clean === strrev($clean);
}

// Массивы
$nums = [1, 2, 3, 4, 5];
$squares = array_map(fn($x) => $x * $x, $nums);
$evens = array_filter($nums, fn($x) => $x % 2 === 0);
$sum = array_sum($nums);

// Ассоциативный массив
$user = [
    'name' => 'Alice',
    'age' => 30,
    'email' => 'alice@example.com',
];

foreach ($user as $key => $value) {
    echo "$key: $value\n";
}

// Класс
class Stack {
    private array $items = [];

    public function push(mixed $item): void {
        $this->items[] = $item;
    }

    public function pop(): mixed {
        if (empty($this->items)) {
            throw new RuntimeException('стек пуст');
        }
        return array_pop($this->items);
    }

    public function peek(): mixed {
        return end($this->items) ?: null;
    }

    public function size(): int {
        return count($this->items);
    }
}
