#pragma once
#include "common.h"
namespace ml {
// 4. Naive Recursive MPN Threaded ORIGINAL
// Thread syntax and rectangular splitting based on AI debugging.
inline Matrix& SQUAREMATRIXMULTIPLYRECURSIVE(
    const Matrix& A,int rowA,int colA,
    const Matrix& B,int rowB,int colB,
    Matrix& C,int rowC,int colC,int m,int p,int n,bool parallel=false) {
    if(m==0||p==0||n==0) return C;
    if(m==1&&p==1&&n==1) {
        C[rowC][colC]+=A[rowA][colA]*B[rowB][colB];
        return C;
    }
    int m1=m/2, m2=m-m1;
    int p1=p/2, p2=p-p1;
    int n1=n/2, n2=n-n1;
    if(parallel) {
        // Four disjoint output quadrants, two contributions per quadrant.
        runThreads({
            [&]{
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB,C,rowC,colC,m1,p1,n1,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB,C,rowC,colC,m1,p2,n1,false);
            },[&]{
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB+n1,C,rowC,colC+n1,m1,p1,n2,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB+n1,C,rowC,colC+n1,m1,p2,n2,false);
            },[&]{
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB,C,rowC+m1,colC,m2,p1,n1,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB,C,rowC+m1,colC,m2,p2,n1,false);
            },[&]{
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB+n1,C,rowC+m1,colC+n1,m2,p1,n2,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB+n1,C,rowC+m1,colC+n1,m2,p2,n2,false);
            }
        });
    } else {
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB,C,rowC,colC,m1,p1,n1);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB,C,rowC,colC,m1,p2,n1);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB+n1,C,rowC,colC+n1,m1,p1,n2);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB+n1,C,rowC,colC+n1,m1,p2,n2);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB,C,rowC+m1,colC,m2,p1,n1);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB,C,rowC+m1,colC,m2,p2,n1);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB+n1,C,rowC+m1,colC+n1,m2,p1,n2);
        SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB+n1,C,rowC+m1,colC+n1,m2,p2,n2);
    }
    return C;
}
}
