#include <cassert>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

int add(int a, int b) { return a + b; }
template <class T>
T twice(T value) { return value + value; }
struct Point { int x; int y; };
class Counter {
    int value = 0;
public:
    void increment() { ++value; }
    int get() const { return value; }
};

int main() {
    std::cout << 3 + 4 << '\n';
    int n = 3;
    int c = n;
    n = 4;
    std::cout << n << ' ' << c << '\n';
    assert(n == 4 && c == 3);
    int outer = 1;
    { int inner = 2; std::cout << outer + inner << '\n'; }
    int total = 0;
    for (int i = 1; i <= 3; ++i) total = total + i;
    if (total == 6) std::cout << total << '\n';
    assert(total == 6);
    n = 5;
    int result = add(n, 2);
    std::cout << result << ' ' << n << '\n';
    assert(result == 7 && n == 5);
    int x = 7;
    int* p = &x;
    int& r = x;
    *p = 8;
    r = 9;
    std::cout << x << ' ' << *p << ' ' << r << '\n';
    int y = 10;
    p = &y;
    assert(*p == 10 && r == 9);
    r = y;
    assert(x == 10 && &r == &x && p == &y);
    const int* read_only = &x;
    read_only = &y;
    int* const fixed_address = &x;
    *fixed_address = 9;
    const int& read_ref = x;
    assert(*read_only == 10 && *fixed_address == 9 && read_ref == 9);
    int a[4] = {10,20,30,40};
    int* first = &a[0];
    std::cout << *(first + 2) << '\n';
    assert(*(first + 2) == a[2] && a[2] == 30);
    std::vector<int> original(2,7);
    std::vector<int> copy = original;
    copy[0] = 9;
    std::cout << original[0] << ' ' << copy[0] << '\n';
    assert(original[0] == 7 && copy[0] == 9);
    { std::vector<int> v(3,7); assert(v.size() == 3); }
    auto owner = std::make_unique<int[]>(2);
    owner[0] = 7;
    owner[1] = 7;
    auto next = std::move(owner);
    assert(owner == nullptr && next[0] == 7 && next[1] == 7);
    assert(twice(3) == 6 && twice(2.5f) == 5.0f);
    Point point{3,5};
    point.y = 7;
    assert(point.x == 3 && point.y == 7);
    Counter count;
    count.increment();
    assert(count.get() == 1);
    std::cout << "C++ beginner examples: PASS\n";
}
