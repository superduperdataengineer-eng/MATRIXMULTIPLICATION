#pragma once
#include "common.h"
namespace ml {
// 5. Strassen Cutoff Padded Threaded Original (cutoff 128)
// 8. Strassen Padded Threaded with Cutoff Original (cutoff 64)
// Same supplied S1..S10 / P1..P7 algorithm; cutoff is a template constant.
// Based on supplied reference: https://www.scribd.com/document/813051577/Strassens-Algorithm-Pseudocode
// Thread syntax / next power of two based on AI debugging.
template<int Cutoff>
inline Matrix& STRASSEN_PADDED(const Matrix& A,const Matrix& B,Matrix& C,int n,bool parallel=false) {
    int h=n/2;
    // Intentionally retain the supplied pre-base-case quadrant allocations.
    Matrix A11=zeros(h,h), A12=zeros(h,h), A21=zeros(h,h), A22=zeros(h,h);
    Matrix B11=zeros(h,h), B12=zeros(h,h), B21=zeros(h,h), B22=zeros(h,h);
    if(n<=Cutoff) {
        for(int i=0;i<n;++i)
            for(int k=0;k<n;++k)
                for(int j=0;j<n;++j)
                    C[i][j]+=A[i][k]*B[k][j];
        return C;
    }
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        A11[i][j]=A[i][j]; B11[i][j]=B[i][j];
    }
    for(int i=0;i<h;++i) for(int j=h;j<n;++j) {
        A12[i][j-h]=A[i][j]; B12[i][j-h]=B[i][j];
    }
    for(int i=h;i<n;++i) for(int j=0;j<h;++j) {
        A21[i-h][j]=A[i][j]; B21[i-h][j]=B[i][j];
    }
    for(int i=h;i<n;++i) for(int j=h;j<n;++j) {
        A22[i-h][j-h]=A[i][j]; B22[i-h][j-h]=B[i][j];
    }
    Matrix S1=zeros(h,h),S2=zeros(h,h),S3=zeros(h,h),S4=zeros(h,h),S5=zeros(h,h),
           S6=zeros(h,h),S7=zeros(h,h),S8=zeros(h,h),S9=zeros(h,h),S10=zeros(h,h);
    Matrix P1=zeros(h,h),P2=zeros(h,h),P3=zeros(h,h),P4=zeros(h,h),
           P5=zeros(h,h),P6=zeros(h,h),P7=zeros(h,h);
    for(int i=0;i<int(A.size())/2;++i) for(int j=0;j<int(A.size())/2;++j) {
        S1[i][j]=B12[i][j]-B22[i][j];
        S2[i][j]=A11[i][j]+A12[i][j];
        S3[i][j]=A21[i][j]+A22[i][j];
        S4[i][j]=B21[i][j]-B11[i][j];
        S5[i][j]=A11[i][j]+A22[i][j];
        S6[i][j]=B11[i][j]+B22[i][j];
        S7[i][j]=A12[i][j]-A22[i][j];
        S8[i][j]=B21[i][j]+B22[i][j];
        S9[i][j]=A11[i][j]-A21[i][j];
        S10[i][j]=B11[i][j]+B12[i][j];
    }
    if(parallel && n>=256) {
        runThreads({
            [&]{ STRASSEN_PADDED<Cutoff>(A11,S1,P1,h); },
            [&]{ STRASSEN_PADDED<Cutoff>(S2,B22,P2,h); },
            [&]{ STRASSEN_PADDED<Cutoff>(S3,B11,P3,h); },
            [&]{ STRASSEN_PADDED<Cutoff>(A22,S4,P4,h); },
            [&]{ STRASSEN_PADDED<Cutoff>(S5,S6,P5,h); },
            [&]{ STRASSEN_PADDED<Cutoff>(S7,S8,P6,h); },
            [&]{ STRASSEN_PADDED<Cutoff>(S9,S10,P7,h); }
        });
    } else {
        STRASSEN_PADDED<Cutoff>(A11,S1,P1,h);
        STRASSEN_PADDED<Cutoff>(S2,B22,P2,h);
        STRASSEN_PADDED<Cutoff>(S3,B11,P3,h);
        STRASSEN_PADDED<Cutoff>(A22,S4,P4,h);
        STRASSEN_PADDED<Cutoff>(S5,S6,P5,h);
        STRASSEN_PADDED<Cutoff>(S7,S8,P6,h);
        STRASSEN_PADDED<Cutoff>(S9,S10,P7,h);
    }
    for(int i=0;i<h;++i) for(int j=0;j<h;++j)
        C[i][j]+=P5[i][j]+P4[i][j]-P2[i][j]+P6[i][j];
    for(int i=0;i<h;++i) for(int j=h;j<n;++j)
        C[i][j]+=P1[i][j-h]+P2[i][j-h];
    for(int i=h;i<n;++i) for(int j=0;j<h;++j)
        C[i][j]+=P3[i-h][j]+P4[i-h][j];
    for(int i=h;i<n;++i) for(int j=h;j<n;++j)
        C[i][j]+=P5[i-h][j-h]+P1[i-h][j-h]-P3[i-h][j-h]-P7[i-h][j-h];
    return C;
}
}
