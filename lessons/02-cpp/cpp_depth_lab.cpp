#include <array>
#include <atomic>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

int calls() { static int n=0; return ++n; }
void lifetime() {
    auto owner=std::make_unique<int>(42);
    int* borrowed=owner.get();
    { int value=5; assert(value==5); }
    assert(calls()==1 && calls()==2);
    assert(*borrowed==42);
}
void reallocation() {
    std::vector<int> v{3,5};
    // Do not dereference a pointer retained from before reserve.
    auto capacity=v.capacity();
    v.reserve(capacity+1);
    assert(v.capacity()>capacity && v.data()[1]==5);
}
void async_raii() {
    std::vector<int> data{4,9};
    auto job=std::async(std::launch::async,[&data]{return data[0]+data[1];});
    assert(job.get()==13);
}
void ownership() {
    auto a=std::make_unique<int>(7);
    auto b=std::move(a);
    assert(!a && *b==7);
    auto shared=std::make_shared<int>(11);
    std::weak_ptr<int> observer=shared;
    {auto other=shared;assert(shared.use_count()==2);}
    assert(shared.use_count()==1);
    shared.reset();
    assert(observer.expired());
}
void inc(int& x){++x;}
int twice_value(int x){return x*2;}
void references(){
    int a=4;
    int b=twice_value(a);
    assert(a==4 && b==8);
    inc(a);
    const int* ptr=&a;
    int* const fixed=&a;
    ++*fixed;
    assert(*ptr==6);
}
struct Record { std::uint8_t kind; std::uint32_t count; };
void layout(){
    static_assert(std::is_standard_layout_v<Record>);
    assert(offsetof(Record,count)%alignof(std::uint32_t)==0);
    assert(sizeof(Record)>=offsetof(Record,count)+sizeof(std::uint32_t));
    std::cout<<"Record sizeof="<<sizeof(Record)<<" alignof="<<alignof(Record)
             <<" offset(count)="<<offsetof(Record,count)<<"\n";
}
void bytes(){
    static_assert(CHAR_BIT==8,"lab assumes eight-bit bytes");
    std::uint32_t v=0x01020304u;
    std::array<unsigned char,4> wire{};
    for(unsigned i=0;i<4;++i)wire[i]=static_cast<unsigned char>((v>>(8*i))&0xffu);
    assert(wire[0]==4 && wire[1]==3 && wire[2]==2 && wire[3]==1);
    std::uint32_t result=0;
    for(unsigned i=0;i<4;++i)result|=std::uint32_t(wire[i])<<(8*i);
    assert(result==v);
    std::uint16_t first=123,second=456;
    std::uint32_t combined=(std::uint32_t(first)<<16)|second;
    assert((combined>>16)==123 && (combined&0xffffu)==456);
}
void locking(){
    int count=0;
    std::mutex m;
    auto work=[&]{for(int i=0;i<10000;++i){std::lock_guard<std::mutex> guard(m);++count;}};
    std::thread a(work),b(work);
    a.join();b.join();
    assert(count==20000);
}
void publication(){
    int data=0;
    std::atomic<bool> ready{false};
    std::thread worker([&]{data=73;ready.store(true,std::memory_order_release);});
    while(!ready.load(std::memory_order_acquire))std::this_thread::yield();
    assert(data==73);
    worker.join();
    std::atomic<unsigned> events{0};
    auto work=[&]{for(unsigned i=0;i<10000;++i)events.fetch_add(1,std::memory_order_relaxed);};
    std::thread a(work),b(work);
    a.join();b.join();
    assert(events.load(std::memory_order_relaxed)==20000);
}
struct alignas(64) Counter { std::atomic<std::uint64_t> value{0}; };
struct Packed { std::atomic<std::uint64_t> value{0}; };
template<class T> void count_independently(){
    T counters[2];
    auto work=[&](unsigned index){for(unsigned i=0;i<10000;++i)
            counters[index].value.fetch_add(1,std::memory_order_relaxed);};
    std::thread a(work,0),b(work,1);
    a.join(); b.join();
    assert(counters[0].value.load()==10000 && counters[1].value.load()==10000);
}
void sharing(){
    static_assert(sizeof(Counter)>=64);
    count_independently<Packed>();count_independently<Counter>();
    std::cout<<"Packed="<<sizeof(Packed)<<" padded="<<sizeof(Counter)
             <<" (correctness only, no timing claim)\n";
}
int safe_div(int a,int b){
    if(b==0)throw std::invalid_argument("zero denominator");
    if(a==std::numeric_limits<int>::min() && b==-1)
        throw std::overflow_error("division overflow");
    return a/b;
}
void exceptions(){
    bool zero=false,overflow=false;
    try{(void)safe_div(8,0);}catch(const std::invalid_argument&){zero=true;}
    try{(void)safe_div(std::numeric_limits<int>::min(),-1);}catch(const std::overflow_error&){overflow=true;}
    assert(zero&&overflow&&safe_div(8,2)==4);
}
template<class T> constexpr T twice(T value){return value+value;}
constexpr std::size_t blocks(std::size_t n,std::size_t block){
    return n/block+(n%block!=0);
}
int kind(int){return 1;}
int kind(double){return 2;}
void templates(){
    static_assert(twice(3)==6);
    static_assert(blocks(1025,256)==5);
    static_assert(blocks(0,256)==0);
    static_assert(blocks(std::numeric_limits<std::size_t>::max(),1)==std::numeric_limits<std::size_t>::max());
    assert(kind(2)==1&&kind(2.0)==2);
}
int main(){
    lifetime();reallocation();async_raii();ownership();references();layout();bytes();
    locking();publication();sharing();exceptions();templates();
    std::cout<<"PASS: 12 independent C++17 CPU exercises\n";
}
