-- Базовые SQL-запросы (MySQL/PostgreSQL-совместимые)

-- Создание таблиц
CREATE TABLE users (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    age INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE orders (
    id INT PRIMARY KEY AUTO_INCREMENT,
    user_id INT NOT NULL,
    total DECIMAL(10, 2) NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX idx_orders_user ON orders(user_id);
CREATE INDEX idx_orders_status ON orders(status);

-- Вставка
INSERT INTO users (name, email, age) VALUES
    ('Alice', 'alice@example.com', 30),
    ('Bob', 'bob@example.com', 25),
    ('Carol', 'carol@example.com', 35);

INSERT INTO orders (user_id, total, status) VALUES
    (1, 99.99, 'completed'),
    (1, 25.50, 'pending'),
    (2, 150.00, 'completed');

-- Базовая выборка
SELECT * FROM users WHERE age >= 30;

SELECT name, email FROM users ORDER BY age DESC LIMIT 10;

-- Агрегация
SELECT
    u.id,
    u.name,
    COUNT(o.id) AS orders_count,
    COALESCE(SUM(o.total), 0) AS total_spent
FROM users u
LEFT JOIN orders o ON o.user_id = u.id
GROUP BY u.id, u.name
HAVING orders_count > 0
ORDER BY total_spent DESC;

-- JOIN с фильтрацией
SELECT u.name, o.total, o.created_at
FROM users u
INNER JOIN orders o ON o.user_id = u.id
WHERE o.status = 'completed'
  AND o.created_at >= '2024-01-01'
ORDER BY o.created_at DESC;

-- Подзапрос
SELECT name, email
FROM users
WHERE id IN (
    SELECT user_id FROM orders WHERE total > 100
);

-- Обновление
UPDATE orders
SET status = 'shipped'
WHERE status = 'completed' AND created_at < NOW() - INTERVAL 7 DAY;

-- Удаление
DELETE FROM orders WHERE status = 'cancelled';

-- Транзакция
START TRANSACTION;
    UPDATE users SET age = age + 1 WHERE id = 1;
    INSERT INTO orders (user_id, total) VALUES (1, 49.90);
COMMIT;

-- Window-функции
SELECT
    user_id,
    total,
    SUM(total) OVER (PARTITION BY user_id ORDER BY created_at) AS running_total,
    ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at DESC) AS rn
FROM orders;
