#include <cassert>
#include <iostream>
#include <vector>
int main(){
  // Row-major: адрес r*cols+c; прямоугольная матрица подчёркивает разницу размеров.
  const int rows=7,cols=11;std::vector<int>a(rows*cols),b(rows*cols);
  for(int r=0;r<rows;++r)for(int c=0;c<cols;++c)a[r*cols+c]=r*100+c;
  for(int r=0;r<rows;++r)for(int c=0;c<cols;++c)b[c*rows+r]=a[r*cols+c];
  for(int r=0;r<rows;++r)for(int c=0;c<cols;++c)assert(b[c*rows+r]==r*100+c);
  std::cout<<"Rectangular transpose PASS\n";
}
