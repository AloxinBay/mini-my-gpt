// Базовые конструкции JavaScript

// Переменные
const PI = 3.14159;
let counter = 0;
var legacy = "старый стиль, не используй";

// Функции
function greet(name) {
    return `Привет, ${name}!`;
}

// Стрелочные функции
const square = (x) => x * x;
const sum = (a, b) => a + b;

// Условия и циклы
function classify(n) {
    if (n > 0) return "положительное";
    else if (n < 0) return "отрицательное";
    return "ноль";
}

function factorial(n) {
    let result = 1;
    for (let i = 2; i <= n; i++) {
        result *= i;
    }
    return result;
}

// Массивы и объекты
const numbers = [1, 2, 3, 4, 5];
const doubled = numbers.map(x => x * 2);
const evens = numbers.filter(x => x % 2 === 0);
const total = numbers.reduce((acc, x) => acc + x, 0);

const user = {
    name: "Alice",
    age: 30,
    greet() {
        return `Я ${this.name}`;
    }
};

// Деструктуризация
const { name, age } = user;
const [first, second, ...rest] = numbers;

// Промисы и async
async function fetchUser(id) {
    const response = await fetch(`/api/users/${id}`);
    if (!response.ok) throw new Error("Ошибка запроса");
    return response.json();
}
