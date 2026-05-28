// Базовые конструкции Java

public class Basics {

    public static int factorial(int n) {
        if (n < 0) throw new IllegalArgumentException("отрицательное");
        int result = 1;
        for (int i = 2; i <= n; i++) result *= i;
        return result;
    }

    public static long fibonacci(int n) {
        if (n < 2) return n;
        long a = 0, b = 1;
        for (int i = 2; i <= n; i++) {
            long temp = a + b;
            a = b;
            b = temp;
        }
        return b;
    }

    public static boolean isPrime(int n) {
        if (n < 2) return false;
        if (n < 4) return true;
        if (n % 2 == 0) return false;
        for (int i = 3; (long) i * i <= n; i += 2) {
            if (n % i == 0) return false;
        }
        return true;
    }

    public static String reverse(String s) {
        return new StringBuilder(s).reverse().toString();
    }

    public static int gcd(int a, int b) {
        while (b != 0) {
            int temp = b;
            b = a % b;
            a = temp;
        }
        return a;
    }

    public static void main(String[] args) {
        System.out.println(factorial(5));     // 120
        System.out.println(fibonacci(10));    // 55
        System.out.println(isPrime(17));      // true
        System.out.println(reverse("hello")); // olleh
        System.out.println(gcd(12, 18));      // 6
    }
}
