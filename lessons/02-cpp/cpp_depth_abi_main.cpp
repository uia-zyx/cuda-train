#include "cpp_depth_api.hpp"
#include <cassert>
#include <iostream>
int main() {
    assert(add_numbers(2,5)==7);
    std::cout<<"PASS: separate translation units linked through C language linkage\n";
}
