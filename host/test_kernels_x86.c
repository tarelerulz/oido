#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned rng = 1234567;
static int8_t sample(void) {
    rng = rng * 1664525u + 1013904223u;
    return (int8_t)((int)(rng >> 24) - 128);
}
static int32_t dot(const int8_t *a, const int8_t *b, int k) {
    int32_t s = 0;
    for (int i = 0; i < k; i++) s += (int32_t)a[i] * b[i];
    return s;
}
int main(void) {
    const int ks[] = {1,7,8,15,16,31,32,48,128,256,704,1024,1056,1536};
    const int ts[] = {1,2,3,4,5,7,8,17,64,65};
    const int ns[] = {1,2,3,16,17};
    int cases = 0;
    for (unsigned ik = 0; ik < sizeof(ks)/sizeof(*ks); ik++)
    for (unsigned it = 0; it < sizeof(ts)/sizeof(*ts); it++)
    for (unsigned in = 0; in < sizeof(ns)/sizeof(*ns); in++) {
        int k=ks[ik], t=ts[it], n=ns[in], ld=k+3;
        // Deliberately unaligned input, padded activation strides, odd tails.
        int8_t *wb=malloc(n*k+1), *xb=malloc(t*ld+1);
        int8_t *w=wb+1, *x=xb+1;
        int32_t *a=malloc(t*n*sizeof(*a)), *rows=malloc(t*sizeof(*rows));
        for (int i=0; i<n*k; i++) w[i]=sample();
        for (int i=0; i<t*ld; i++) x[i]=sample();
        // Also test extreme products where saturating int16 tricks would fail.
        for (int mode=0; mode<3; mode++) {
            if (mode) {
                memset(w, mode==1 ? 128 : 127, n*k);
                memset(x, 128, t*ld);
            }
            tasr_gemm_s8_xr(w,k,n,x,ld,t,a);
            tasr_dot_rows_s8(w,x,ld,t,k,rows);
            for (int r=0; r<t; r++) for (int c=0; c<n; c++) {
                int32_t expected=dot(x+r*ld,w+c*k,k);
                if (a[r*n+c]!=expected || (c==0 && rows[r]!=expected)) {
                    fprintf(stderr,"integer mismatch k=%d t=%d n=%d mode=%d\n",k,t,n,mode);
                    return 1;
                }
            }
        }
        // Model-valid padded dimensions, scaling/bias and partial output range.
        if (k%32==0) {
            float *sc=malloc(n*sizeof(float)), *bias=malloc(n*sizeof(float));
            float *xs=malloc(t*sizeof(float)), *y=malloc(t*(n+2)*sizeof(float));
            int8_t *scratch=malloc(32*k+16);
            int32_t accum[64*16];
            for (int i=0;i<n*k;i++) w[i]=sample();
            for (int i=0;i<t*ld;i++) x[i]=sample();
            for (int i=0;i<n;i++) {sc[i]=(i+1)*0.0001f; bias[i]=(i-3)*0.03f;}
            for (int i=0;i<t;i++) xs[i]=(i+1)*0.0002f;
            for (int i=0;i<t*(n+2);i++) y[i]=123.0f;
            tasr_qlin_t layer={.n=n,.k=k,.kp=k,.bits=8,.blocked=0,.w=w,.s=sc,.b=bias};
            int start=n>2 ? 1 : 0;
            tasr_qlin_range(&layer,x,xs,t,ld,y,n+2,scratch,accum,start,n);
            for (int r=0;r<t;r++) for (int c=0;c<n+2;c++) {
                float expected=(c>=start && c<n) ? (float)dot(x+r*ld,w+c*k,k)*xs[r]*sc[c]+bias[c] : 123.0f;
                if (memcmp(&expected,&y[r*(n+2)+c],sizeof(float))) {
                    fprintf(stderr,"linear mismatch k=%d t=%d n=%d r=%d c=%d\n",k,t,n,r,c);
                    return 1;
                }
            }
            free(sc);free(bias);free(xs);free(y);free(scratch);
        }
        free(wb);free(xb);free(a);free(rows); cases++;
    }
    printf("PASS: %d shapes, random/full-range extremes, exact integer and float results\n",cases);
    return 0;
}
