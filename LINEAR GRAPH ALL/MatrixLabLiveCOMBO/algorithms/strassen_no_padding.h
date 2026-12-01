#pragma once
#include "common.h"
namespace ml {
// 6. Strassen Cutoff Sequential Not Threaded -- AI-created demonstration code.
// 7. Strassen Cutoff Threaded Sequential Original -- AI-created demonstration code.
// Same no-padding core; parallel=false for #6, true at the root for #7.
inline void STRASSEN_NO_PADDING(const Matrix& A,const Matrix& B,Matrix& C,int n,bool parallel=false) {
    if(n<=256) {
        for(int i=0;i<n;++i)
            for(int k=0;k<n;++k)
                for(int j=0;j<n;++j)
                    C[i][j]+=A[i][k]*B[k][j];
        return;
    }
    if(n%2!=0) {
        int q=n-1;
        STRASSEN_NO_PADDING(A,B,C,q,parallel);
        // Omitted shared dimension, final column, final row.
        for(int i=0;i<q;++i) for(int j=0;j<q;++j) C[i][j]+=A[i][q]*B[q][j];
        for(int i=0;i<q;++i) for(int k=0;k<n;++k) C[i][q]+=A[i][k]*B[k][q];
        for(int j=0;j<n;++j) for(int k=0;k<n;++k) C[q][j]+=A[q][k]*B[k][j];
        return;
    }
    int h=n/2;
    Matrix A11=zeros(h,h),A12=zeros(h,h),A21=zeros(h,h),A22=zeros(h,h);
    Matrix B11=zeros(h,h),B12=zeros(h,h),B21=zeros(h,h),B22=zeros(h,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        A11[i][j]=A[i][j]; A12[i][j]=A[i][j+h];
        A21[i][j]=A[i+h][j]; A22[i][j]=A[i+h][j+h];
        B11[i][j]=B[i][j]; B12[i][j]=B[i][j+h];
        B21[i][j]=B[i+h][j]; B22[i][j]=B[i+h][j+h];
    }
    Matrix S1=zeros(h,h),S2=zeros(h,h),S3=zeros(h,h),S4=zeros(h,h),S5=zeros(h,h),
           S6=zeros(h,h),S7=zeros(h,h),S8=zeros(h,h),S9=zeros(h,h),S10=zeros(h,h);
    Matrix P1=zeros(h,h),P2=zeros(h,h),P3=zeros(h,h),P4=zeros(h,h),
           P5=zeros(h,h),P6=zeros(h,h),P7=zeros(h,h);
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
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
            [&]{STRASSEN_NO_PADDING(A11,S1,P1,h);},
            [&]{STRASSEN_NO_PADDING(S2,B22,P2,h);},
            [&]{STRASSEN_NO_PADDING(S3,B11,P3,h);},
            [&]{STRASSEN_NO_PADDING(A22,S4,P4,h);},
            [&]{STRASSEN_NO_PADDING(S5,S6,P5,h);},
            [&]{STRASSEN_NO_PADDING(S7,S8,P6,h);},
            [&]{STRASSEN_NO_PADDING(S9,S10,P7,h);}
        });
    } else {
        STRASSEN_NO_PADDING(A11,S1,P1,h);
        STRASSEN_NO_PADDING(S2,B22,P2,h);
        STRASSEN_NO_PADDING(S3,B11,P3,h);
        STRASSEN_NO_PADDING(A22,S4,P4,h);
        STRASSEN_NO_PADDING(S5,S6,P5,h);
        STRASSEN_NO_PADDING(S7,S8,P6,h);
        STRASSEN_NO_PADDING(S9,S10,P7,h);
    }
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
        C[i][j]+=P5[i][j]+P4[i][j]-P2[i][j]+P6[i][j];
        C[i][j+h]+=P1[i][j]+P2[i][j];
        C[i+h][j]+=P3[i][j]+P4[i][j];
        C[i+h][j+h]+=P5[i][j]+P1[i][j]-P3[i][j]-P7[i][j];
    }
}
inline Matrix MULTIPLY_NO_PADDING(const Matrix& A,const Matrix& B,bool parallel=false) {
    if(A.empty()||B.empty()||A[0].empty()||B[0].empty()||A[0].size()!=B.size())
        throw std::invalid_argument("Incompatible or empty matrices");
    int m=int(A.size()),p=int(B.size()),n=int(B[0].size());
    int q=std::min({m,p,n});
    Matrix C=zeros(m,n);
    STRASSEN_NO_PADDING(A,B,C,q,parallel);
    // Remaining shared dimension.
    for(int i=0;i<m;++i) for(int k=q;k<p;++k) for(int j=0;j<n;++j)
        C[i][j]+=A[i][k]*B[k][j];
    // Remaining rows.
    for(int i=q;i<m;++i) for(int k=0;k<q;++k) for(int j=0;j<n;++j)
        C[i][j]+=A[i][k]*B[k][j];
    // Remaining columns.
    for(int i=0;i<q;++i) for(int k=0;k<q;++k) for(int j=q;j<n;++j)
        C[i][j]+=A[i][k]*B[k][j];
    return C;
}
}
