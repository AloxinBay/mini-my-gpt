// Классы и наследование

class Animal {
    constructor(name) {
        this.name = name;
    }

    speak() {
        return `${this.name} издаёт звук`;
    }
}

class Dog extends Animal {
    speak() {
        return `${this.name} лает: гав-гав`;
    }

    fetch(item) {
        return `${this.name} принёс ${item}`;
    }
}

class Stack {
    #items = [];

    push(item) {
        this.#items.push(item);
    }

    pop() {
        if (this.#items.length === 0) {
            throw new Error("стек пуст");
        }
        return this.#items.pop();
    }

    peek() {
        return this.#items[this.#items.length - 1];
    }

    get size() {
        return this.#items.length;
    }

    get isEmpty() {
        return this.#items.length === 0;
    }
}

// Использование
const dog = new Dog("Рекс");
console.log(dog.speak());
console.log(dog.fetch("мяч"));

const stack = new Stack();
stack.push(1);
stack.push(2);
console.log(stack.pop());
console.log(stack.size);
