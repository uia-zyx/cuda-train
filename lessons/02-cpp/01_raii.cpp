#include <algorithm>
#include <cassert>
#include <iostream>
#include <memory>
#include <vector>
int main(){
  // Сырые указатели не владеют памятью; unique_ptr и vector освобождают автоматически.
  auto p=std::make_unique<float[]>(7);
  for(int i=0;i<7;++i) p[i]=float(i*i);
  std::unique_ptr<float[]> q=std::move(p);
  assert(!p && q[6]==36);
  std::vector<float> a(q.get(),q.get()+7);
  auto b=a; b[0]=42; assert(a[0]==0);
  std::cout<<"RAII, move, contiguous layout: PASS\n";
}
