#pragma once
#include "algorithms/brute_force.h"
#include "algorithms/naive_recursive.h"
#include "algorithms/strassen_padded.h"
#include "algorithms/strassen_no_padding.h"
#include <chrono>
#include <string>
namespace ml {
inline const std::array<const char*,8> names = {
    "1. Brute Force Original", "2. Brute Force Original Switched",
    "3. Brute Force Threaded (AI CODE)", "4. Naive Recursive MPN Threaded ORIGINAL",
    "5. Strassen Cutoff Padded Threaded Original (128)",
    "6. Strassen Cutoff Sequential Not Threaded (No Padding, 256)",
    "7. Strassen Cutoff Threaded Sequential Original (No Padding, 256)",
    "8. Strassen Padded Threaded with Cutoff Original (64)"};
inline const std::array<const char*,8> shortNames = {
    "#1 Brute Force Original", "#2 Brute Force Switched", "#3 Brute Force Threaded",
    "#4 Naive Recursive MPN Threaded", "#5 Strassen Padded • 128", "#6 Strassen Sequential • 256",
    "#7 Strassen Threaded • 256", "#8 Strassen Padded • 64"};
inline bool padded(int id) { return id==5||id==8; }
inline bool strassen(int id) { return id>=5; }
// Guard against signed 32-bit overflow and excessive temporary storage.
inline void validate(int id,int m,int p,int n,int maxValue) {
    if(id<1||id>8||std::min({m,p,n})<1||std::max({m,p,n})>5000||maxValue<1||maxValue>100)
        throw std::invalid_argument("Use algorithm 1..8, dimensions 1..5000, values 1..100.");
    long double bound=static_cast<long double>(p)*maxValue*maxValue;
    long double memory=4.L*(1.L*m*p+1.L*p*n+1.L*m*n);
    if(strassen(id)) {
        int q=padded(id)?nextPowerOfTwo(std::max({m,p,n})):std::min({m,p,n});
        int cutoff=id==5?128:id==8?64:256;
        int d=0, x=q;
        while(x>cutoff) { if(x%2) --x; else {x/=2; ++d;} }
        long double factor=1;
        for(int i=0;i<d;++i) factor*=2;
        if(d) bound=std::max(bound,4.L*q*maxValue*maxValue*factor);
        long double z=1.L*q*q;
        if(padded(id)) memory+=12*z;
        if(d) {
            // 25 half-size temporaries per internal node; up to seven concurrent child stacks.
            memory+=25*z;
            if(id!=6) memory+=7.L*25*z/12;
            else memory+=25*z/3;
        }
        if(padded(id)) memory+=8*z; // conservative allowance for base-case quadrant arrays
    }
    if(bound>std::numeric_limits<int>::max())
        throw std::invalid_argument("Conservative 32-bit Strassen overflow guard: lower the maximum input value or dimension.");
    if(memory>2.L*1024*1024*1024)
        throw std::invalid_argument("Estimated temporary memory exceeds the 2 GiB safety limit. Reduce input size.");
}
struct Measurement { Matrix C; double milliseconds=0; };
inline Measurement measure(int id,const Matrix& A,const Matrix& B,bool originalTiming=false) {
    using Clock=std::chrono::steady_clock;
    int m=int(A.size()),p=int(B.size()),n=int(B[0].size());
    auto start=Clock::now(),finish=start;
    Matrix C;
    if(id==1) C=bruteOriginal(A,B);
    else if(id==2) C=bruteSwitched(A,B);
    else if(id==3) C=bruteThreaded(A,B);
    else if(id==4) {
        C=zeros(m,n);
        if(originalTiming) start=Clock::now();
        SQUAREMATRIXMULTIPLYRECURSIVE(A,0,0,B,0,0,C,0,0,m,p,n,true);
    } else if(padded(id)) {
        int s=nextPowerOfTwo(std::max({m,p,n}));
        Matrix pA=zeros(s,s),pB=zeros(s,s),pC=zeros(s,s);
        for(int i=0;i<m;++i) for(int j=0;j<p;++j) pA[i][j]=A[i][j];
        for(int i=0;i<p;++i) for(int j=0;j<n;++j) pB[i][j]=B[i][j];
        if(originalTiming) start=Clock::now();
        if(id==5) STRASSEN_PADDED<128>(pA,pB,pC,s,true);
        else STRASSEN_PADDED<64>(pA,pB,pC,s,true);
        if(originalTiming) finish=Clock::now();
        C=zeros(m,n);
        for(int i=0;i<m;++i) for(int j=0;j<n;++j) C[i][j]=pC[i][j];
    } else if(id==6||id==7) C=MULTIPLY_NO_PADDING(A,B,id==7);
    else throw std::invalid_argument("Unknown algorithm");
    if(!(originalTiming&&padded(id))) finish=Clock::now();
    return {std::move(C),std::chrono::duration<double,std::milli>(finish-start).count()};
}
inline std::uint64_t checksum(const Matrix& C) {
    std::uint64_t h=14695981039346656037ull;
    for(const auto& row:C) for(int v:row) { h^=std::uint32_t(v); h*=1099511628211ull; }
    return h;
}
}
