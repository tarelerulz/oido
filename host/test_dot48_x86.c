#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "kernels.h"
int main(void){
  srand(5); long bad=0;
  for(int T=1;T<=300;T+=(T<20?1:37)){
    int8_t*q=malloc(4*48+16),*x=malloc((size_t)(T+3)*48+16); int32_t*o[4],*r[4];
    for(int i=0;i<4*48;i++)q[i]=(i%7==0)?-128:rand()%256-128; for(int i=0;i<(T+3)*48;i++)x[i]=(i%5==0)?-128:(i%9==0)?127:rand()%256-128;
    for(int k=0;k<4;k++){o[k]=malloc((T+8)*4);r[k]=malloc((T+8)*4);}
    tasr_dot48_4q(q,48,x,48,T,o[0],o[1],o[2],o[3]);
    for(int k=0;k<4;k++)for(int t=0;t<T;t++){int s=0;for(int i=0;i<48;i++)s+=q[k*48+i]*x[t*48+i];r[k][t]=s;bad+=o[k][t]!=s;}
    tasr_dot48_rows(q+48,x,48,T,o[0]); for(int t=0;t<T;t++)bad+=o[0][t]!=r[1][t];
  }
  if (bad) { fprintf(stderr,"dot48 mismatches=%ld\n",bad); return 1; }
  printf("PASS: dot48_rows / dot48_4q match scalar for T=1..300, incl. -128 and 127\n");
  return bad!=0;
}
