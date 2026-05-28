import java.util.*;

public class DataStructures {

    // Связный список
    static class Node<T> {
        T value;
        Node<T> next;

        Node(T value) {
            this.value = value;
        }
    }

    static class LinkedList<T> {
        private Node<T> head;
        private int size = 0;

        public void add(T value) {
            Node<T> node = new Node<>(value);
            if (head == null) {
                head = node;
            } else {
                Node<T> cur = head;
                while (cur.next != null) cur = cur.next;
                cur.next = node;
            }
            size++;
        }

        public int size() { return size; }

        public T get(int index) {
            Node<T> cur = head;
            for (int i = 0; i < index; i++) cur = cur.next;
            return cur.value;
        }
    }

    // Стек
    static class Stack<T> {
        private final List<T> data = new ArrayList<>();

        public void push(T item) { data.add(item); }

        public T pop() {
            if (data.isEmpty()) throw new IllegalStateException("стек пуст");
            return data.remove(data.size() - 1);
        }

        public T peek() {
            if (data.isEmpty()) return null;
            return data.get(data.size() - 1);
        }

        public boolean isEmpty() { return data.isEmpty(); }
    }

    // Бинарный поиск
    public static int binarySearch(int[] arr, int target) {
        int lo = 0, hi = arr.length - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >>> 1;
            if (arr[mid] == target) return mid;
            if (arr[mid] < target) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    }
}
