#pragma once
// MatrixLab: the seven CPU algorithms supplied for the updated benchmark.
// GUI worker handles matrix generation and timing, so there is no standalone main().

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace matrixlab {
using Matrix = std::vector<std::vector<int>>;

inline void validate(const Matrix& A, const Matrix& B) {
    if (A.empty() || B.empty() || A[0].empty() || B[0].empty() ||
        A[0].size() != B.size())
        throw std::invalid_argument("Empty or incompatible matrices");
    const std::size_t p=A[0].size(), n=B[0].size();
    for (const auto& row:A) if(row.size()!=p) throw std::invalid_argument("A is jagged");
    for (const auto& row:B) if(row.size()!=n) throw std::invalid_argument("B is jagged");
}

// BEGIN CPU ALGORITHM 1 - BRUTE FORCE ORIGINAL
inline Matrix bruteForceOriginal(const Matrix& A, const Matrix& B) {
    const int m=static_cast<int>(A.size());
    const int p=static_cast<int>(B.size());
    const int n=static_cast<int>(B[0].size());
    Matrix C(m,std::vector<int>(n,0));
    for(int i=0;i<m;++i)
        for(int j=0;j<n;++j) {
            C[i][j]=0;
            for(int k=0;k<p;++k)
                C[i][j]+=A[i][k]*B[k][j];
        }
    return C;
}
// END CPU ALGORITHM 1

// BEGIN CPU ALGORITHM 2 - BRUTE FORCE THREADED
inline Matrix bruteForceThreaded(const Matrix& A, const Matrix& B) {
    const int m=static_cast<int>(A.size());
    const int p=static_cast<int>(B.size());
    const int n=static_cast<int>(B[0].size());
    Matrix C(m,std::vector<int>(n,0));
    unsigned int threadCount=std::thread::hardware_concurrency();
    if(threadCount==0) threadCount=4;
    threadCount=std::min(threadCount,static_cast<unsigned int>(m));
    const int rowsPerThread=(m+static_cast<int>(threadCount)-1)/static_cast<int>(threadCount);
    std::vector<std::thread> threads;
    auto multiplyRows=[&](int start,int end) {
        for(int i=start;i<end;++i)
            for(int j=0;j<n;++j) {
                C[i][j]=0;
                for(int k=0;k<p;++k)
                    C[i][j]+=A[i][k]*B[k][j];
            }
    };
    for(unsigned int t=0;t<threadCount;++t) {
        int start=static_cast<int>(t)*rowsPerThread;
        int end=std::min(m,start+rowsPerThread);
        if(start>=end) break;
        threads.emplace_back(multiplyRows,start,end);
    }
    for(auto& thread:threads) thread.join();
    return C;
}
// END CPU ALGORITHM 2

// BEGIN CPU ALGORITHM 3 - RECURSIVE MxPxN THREADED
// Each output quadrant has its own thread; the two products contributing
// to that quadrant run sequentially, so there are no races on C.
inline void recursiveMPN(const Matrix& A,int ar,int ac,
                         const Matrix& B,int br,int bc,
                         Matrix& C,int cr,int cc,
                         int m,int p,int n,bool parallel=false) {
    if(m==0||p==0||n==0) return;
    if(m==1&&p==1&&n==1) {
        C[cr][cc]+=A[ar][ac]*B[br][bc];
        return;
    }
    const int m1=m/2,m2=m-m1;
    const int p1=p/2,p2=p-p1;
    const int n1=n/2,n2=n-n1;
    auto c11=[&]() {
        recursiveMPN(A,ar,ac,B,br,bc,C,cr,cc,m1,p1,n1);
        recursiveMPN(A,ar,ac+p1,B,br+p1,bc,C,cr,cc,m1,p2,n1);
    };
    auto c12=[&]() {
        recursiveMPN(A,ar,ac,B,br,bc+n1,C,cr,cc+n1,m1,p1,n2);
        recursiveMPN(A,ar,ac+p1,B,br+p1,bc+n1,C,cr,cc+n1,m1,p2,n2);
    };
    auto c21=[&]() {
        recursiveMPN(A,ar+m1,ac,B,br,bc,C,cr+m1,cc,m2,p1,n1);
        recursiveMPN(A,ar+m1,ac+p1,B,br+p1,bc,C,cr+m1,cc,m2,p2,n1);
    };
    auto c22=[&]() {
        recursiveMPN(A,ar+m1,ac,B,br,bc+n1,C,cr+m1,cc+n1,m2,p1,n2);
        recursiveMPN(A,ar+m1,ac+p1,B,br+p1,bc+n1,C,cr+m1,cc+n1,m2,p2,n2);
    };
    if(parallel && m>1 && n>1) {
        std::thread t1(c11),t2(c12),t3(c21),t4(c22);
        t1.join(); t2.join(); t3.join(); t4.join();
    } else { c11(); c12(); c21(); c22(); }
}
inline Matrix multiplyRecursiveMPNThreaded(const Matrix& A,const Matrix& B) {
    const int m=static_cast<int>(A.size());
    const int p=static_cast<int>(B.size());
    const int n=static_cast<int>(B[0].size());
    Matrix C(m,std::vector<int>(n,0));
    recursiveMPN(A,0,0,B,0,0,C,0,0,m,p,n,true);
    return C;
}
// END CPU ALGORITHM 3

inline int nextPowerOfTwo(int x) {
    if(x<=0) throw std::invalid_argument("Invalid matrix dimension");
    int power=1;
    while(power<x) {
        if(power>std::numeric_limits<int>::max()/2)
            throw std::length_error("Padding size overflow");
        power*=2;
    }
    return power;
}

// Original Strassen's seven products, using the S1...S10 definitions
// from the supplied implementations. The recursion itself stays sequential
// inside the seven independent threads spawned at the top level.
inline void strassenPaddedCore(const Matrix& A,const Matrix& B,Matrix& C,
                               int n,int cutoff,bool parallel) {
    if(n<=cutoff) {
        for(int i=0;i<n;++i)
            for(int k=0;k<n;++k)
                for(int j=0;j<n;++j)
                    C[i][j]+=A[i][k]*B[k][j];
        return;
    }
    const int h=n/2;
    Matrix A11(h,std::vector<int>(h)),A12=A11,A21=A11,A22=A11;
    Matrix B11=A11,B12=A11,B21=A11,B22=A11;
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
            A11[i][j]=A[i][j];       A12[i][j]=A[i][j+h];
            A21[i][j]=A[i+h][j];     A22[i][j]=A[i+h][j+h];
            B11[i][j]=B[i][j];       B12[i][j]=B[i][j+h];
            B21[i][j]=B[i+h][j];     B22[i][j]=B[i+h][j+h];
        }
    Matrix S1(h,std::vector<int>(h)),S2=S1,S3=S1,S4=S1,S5=S1;
    Matrix S6=S1,S7=S1,S8=S1,S9=S1,S10=S1;
    Matrix P1=S1,P2=S1,P3=S1,P4=S1,P5=S1,P6=S1,P7=S1;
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
    auto p1=[&]{strassenPaddedCore(A11,S1,P1,h,cutoff,false);};
    auto p2=[&]{strassenPaddedCore(S2,B22,P2,h,cutoff,false);};
    auto p3=[&]{strassenPaddedCore(S3,B11,P3,h,cutoff,false);};
    auto p4=[&]{strassenPaddedCore(A22,S4,P4,h,cutoff,false);};
    auto p5=[&]{strassenPaddedCore(S5,S6,P5,h,cutoff,false);};
    auto p6=[&]{strassenPaddedCore(S7,S8,P6,h,cutoff,false);};
    auto p7=[&]{strassenPaddedCore(S9,S10,P7,h,cutoff,false);};
    if(parallel && n>=256) {
        std::thread t1(p1),t2(p2),t3(p3),t4(p4),t5(p5),t6(p6),t7(p7);
        t1.join();t2.join();t3.join();t4.join();t5.join();t6.join();t7.join();
    } else {p1();p2();p3();p4();p5();p6();p7();}
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
            C[i][j]+=P5[i][j]+P4[i][j]-P2[i][j]+P6[i][j];
            C[i][j+h]+=P1[i][j]+P2[i][j];
            C[i+h][j]+=P3[i][j]+P4[i][j];
            C[i+h][j+h]+=P5[i][j]+P1[i][j]-P3[i][j]-P7[i][j];
        }
}
inline Matrix multiplyPaddedStrassen(const Matrix& A,const Matrix& B,
                                     int cutoff) {
    const int m=static_cast<int>(A.size()),p=static_cast<int>(B.size());
    const int n=static_cast<int>(B[0].size());
    const int size=nextPowerOfTwo(std::max({m,p,n}));
    // Allow 5000x5001x5002 -> 8192, reject 16384+ pathological padding.
    if(size>8192) throw std::length_error("Padded Strassen requires >8192 square; memory limit");
    Matrix PA(size,std::vector<int>(size,0));
    Matrix PB(size,std::vector<int>(size,0));
    Matrix PC(size,std::vector<int>(size,0));
    for(int i=0;i<m;++i) std::copy(A[i].begin(),A[i].end(),PA[i].begin());
    for(int i=0;i<p;++i) std::copy(B[i].begin(),B[i].end(),PB[i].begin());
    strassenPaddedCore(PA,PB,PC,size,cutoff,true);
    Matrix C(m,std::vector<int>(n));
    for(int i=0;i<m;++i) std::copy_n(PC[i].begin(),n,C[i].begin());
    return C;
}

// BEGIN CPU ALGORITHM 4 - STRASSEN PADDED THREADED, CUTOFF 64
inline Matrix strassenPaddedCutoff64(const Matrix& A,const Matrix& B) {
    return multiplyPaddedStrassen(A,B,64);
}
// END CPU ALGORITHM 4

// BEGIN CPU ALGORITHM 5 - STRASSEN PADDED THREADED, CUTOFF 128
inline Matrix strassenPaddedCutoff128(const Matrix& A,const Matrix& B) {
    return multiplyPaddedStrassen(A,B,128);
}
// END CPU ALGORITHM 5

// Supports odd square sizes by peeling the last row/column, as provided.
inline void strassenNoPaddingCore(const Matrix& A,const Matrix& B,Matrix& C,
                                  int n,bool parallel) {
    if(n<=256) {
        for(int i=0;i<n;++i)
            for(int k=0;k<n;++k)
                for(int j=0;j<n;++j)
                    C[i][j]+=A[i][k]*B[k][j];
        return;
    }
    if(n%2!=0) {
        const int q=n-1;
        strassenNoPaddingCore(A,B,C,q,parallel);
        for(int i=0;i<q;++i) for(int j=0;j<q;++j)
                C[i][j]+=A[i][q]*B[q][j];
        for(int i=0;i<q;++i) for(int k=0;k<n;++k)
                C[i][q]+=A[i][k]*B[k][q];
        for(int j=0;j<n;++j) for(int k=0;k<n;++k)
                C[q][j]+=A[q][k]*B[k][j];
        return;
    }
    const int h=n/2;
    Matrix A11(h,std::vector<int>(h)),A12=A11,A21=A11,A22=A11;
    Matrix B11=A11,B12=A11,B21=A11,B22=A11;
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
            A11[i][j]=A[i][j];       A12[i][j]=A[i][j+h];
            A21[i][j]=A[i+h][j];     A22[i][j]=A[i+h][j+h];
            B11[i][j]=B[i][j];       B12[i][j]=B[i][j+h];
            B21[i][j]=B[i+h][j];     B22[i][j]=B[i+h][j+h];
        }
    Matrix S1(h,std::vector<int>(h)),S2=S1,S3=S1,S4=S1,S5=S1;
    Matrix S6=S1,S7=S1,S8=S1,S9=S1,S10=S1;
    Matrix P1=S1,P2=S1,P3=S1,P4=S1,P5=S1,P6=S1,P7=S1;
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
    auto p1=[&]{strassenNoPaddingCore(A11,S1,P1,h,false);};
    auto p2=[&]{strassenNoPaddingCore(S2,B22,P2,h,false);};
    auto p3=[&]{strassenNoPaddingCore(S3,B11,P3,h,false);};
    auto p4=[&]{strassenNoPaddingCore(A22,S4,P4,h,false);};
    auto p5=[&]{strassenNoPaddingCore(S5,S6,P5,h,false);};
    auto p6=[&]{strassenNoPaddingCore(S7,S8,P6,h,false);};
    auto p7=[&]{strassenNoPaddingCore(S9,S10,P7,h,false);};
    if(parallel && n>=256) {
        std::thread t1(p1),t2(p2),t3(p3),t4(p4),t5(p5),t6(p6),t7(p7);
        t1.join();t2.join();t3.join();t4.join();t5.join();t6.join();t7.join();
    } else {p1();p2();p3();p4();p5();p6();p7();}
    for(int i=0;i<h;++i) for(int j=0;j<h;++j) {
            C[i][j]+=P5[i][j]+P4[i][j]-P2[i][j]+P6[i][j];
            C[i][j+h]+=P1[i][j]+P2[i][j];
            C[i+h][j]+=P3[i][j]+P4[i][j];
            C[i+h][j+h]+=P5[i][j]+P1[i][j]-P3[i][j]-P7[i][j];
        }
}

inline Matrix multiplyStrassenNoPadding(const Matrix& A,const Matrix& B,
                                        bool parallel) {
    const int m=static_cast<int>(A.size());
    const int p=static_cast<int>(B.size());
    const int n=static_cast<int>(B[0].size());
    const int q=std::min({m,p,n});
    Matrix C(m,std::vector<int>(n,0));
    // Top-left q x q square, without extending A or B.
    strassenNoPaddingCore(A,B,C,q,parallel);
    // Shared-dimension remainder (all output rows and columns).
    for(int i=0;i<m;++i) for(int k=q;k<p;++k)
            for(int j=0;j<n;++j) C[i][j]+=A[i][k]*B[k][j];
    // Remaining output rows, for shared k in [0, q).
    for(int i=q;i<m;++i) for(int k=0;k<q;++k)
            for(int j=0;j<n;++j) C[i][j]+=A[i][k]*B[k][j];
    // Remaining output columns for first q rows, shared k in [0,q).
    for(int i=0;i<q;++i) for(int k=0;k<q;++k)
            for(int j=q;j<n;++j) C[i][j]+=A[i][k]*B[k][j];
    return C;
}

// BEGIN CPU ALGORITHM 6 - STRASSEN NO PADDING SEQUENTIAL, CUTOFF 256
inline Matrix strassenNoPaddingSequential(const Matrix& A,const Matrix& B) {
    return multiplyStrassenNoPadding(A,B,false);
}
// END CPU ALGORITHM 6

// BEGIN CPU ALGORITHM 7 - STRASSEN NO PADDING THREADED, CUTOFF 256
inline Matrix strassenNoPaddingThreaded(const Matrix& A,const Matrix& B) {
    return multiplyStrassenNoPadding(A,B,true);
}
// END CPU ALGORITHM 7

inline Matrix runCpuAlgorithm(int index,const Matrix& A,const Matrix& B) {
    validate(A,B);
    switch(index) {
    case 0: return bruteForceOriginal(A,B);
    case 1: return bruteForceThreaded(A,B);
    case 2: return multiplyRecursiveMPNThreaded(A,B);
    case 3: return strassenPaddedCutoff64(A,B);
    case 4: return strassenPaddedCutoff128(A,B);
    case 5: return strassenNoPaddingSequential(A,B);
    case 6: return strassenNoPaddingThreaded(A,B);
    default: throw std::invalid_argument("Invalid CPU algorithm ID");
    }
}
} // namespace matrixlab
