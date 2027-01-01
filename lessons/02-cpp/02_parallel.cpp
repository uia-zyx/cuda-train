#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>
int main(){
  constexpr size_t n=100003; std::vector<int> a(n),b(n),c(n);
  for(size_t i=0;i<n;++i){a[i]=int(i%31); b[i]=int(i%13);}
  auto run=[&](size_t l,size_t r){for(size_t i=l;i<r;++i)c[i]=a[i]+b[i];};
  auto begin=std::chrono::steady_clock::now();
  std::vector<std::thread> w;
  for(size_t k=0;k<4;++k)w.emplace_back(run,n*k/4,n*(k+1)/4);
  for(auto& t:w)t.join();
  for(size_t i=0;i<n;++i)assert(c[i]==a[i]+b[i]);
  std::cout<<"CPU 4 threads, "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()<<" ms (includes threads/validation)\n";
}
