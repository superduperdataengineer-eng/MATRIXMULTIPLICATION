#include "matrix_algorithms.h"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
using namespace ml;
static int selfTest() {
    const std::vector<std::array<int,3>> cases={{1,1,1},{1,5,3},{5,1,4},{3,4,1},{7,5,9},{8,11,6},
        {63,64,65},{64,65,66},{127,128,129},{128,129,130},{192,193,194},
        {254,255,256},{255,256,257},{256,257,258},{257,258,259},{259,260,261},{320,321,322},{19,300,22},{301,23,17}};
    int tests=0;
    for(auto dims:cases) {
        int m=dims[0],p=dims[1],n=dims[2];
        auto A=randomMatrix(m,p,seedA(42),100),B=randomMatrix(p,n,seedB(42),100);
        // Independent wide-integer reference, not a hash-only check.
        Matrix expected=zeros(m,n);
        for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
            long long s=0; for(int k=0;k<p;++k) s+=1LL*A[i][k]*B[k][j];
            expected[i][j]=int(s);
        }
        for(int id=1;id<=8;++id) {
            validate(id,m,p,n,100);
            auto result=measure(id,A,B);
            if(result.C!=expected) {std::cerr<<"FAIL algorithm "<<id<<" dimensions "<<m<<","<<p<<","<<n<<"\n"; return 2;}
            ++tests;
        }
        std::cout<<"PASS "<<m<<" x "<<p<<" x "<<n<<" (all 8 algorithms)\n";
    }
    std::cout<<tests<<" exact matrix comparisons passed.\n";
    return 0;
}
int main(int argc,char** argv) {
    try {
        if(argc==2&&std::string(argv[1])=="--self-test") return selfTest();
        if(argc!=8) {std::cerr<<"Usage: MatrixLabWorker id m p n seed maxValue originalTiming(0/1)\n";return 1;}
        int id=std::stoi(argv[1]),m=std::stoi(argv[2]),p=std::stoi(argv[3]),n=std::stoi(argv[4]);
        auto seed=std::uint32_t(std::stoul(argv[5])); int maxValue=std::stoi(argv[6]); bool original=std::stoi(argv[7])!=0;
        validate(id,m,p,n,maxValue);
        auto A=randomMatrix(m,p,seedA(seed),maxValue),B=randomMatrix(p,n,seedB(seed),maxValue);
        auto result=measure(id,A,B,original);
        std::ostringstream hash; hash<<std::hex<<checksum(result.C);
        std::cout<<std::setprecision(15)<<"{\"ms\":"<<result.milliseconds<<",\"hash\":\""<<hash.str()<<"\",\"preview\":[";
        for(int i=0;i<std::min(m,8);++i) {
            if(i) std::cout<<','; std::cout<<'[';
            for(int j=0;j<std::min(n,8);++j) {if(j) std::cout<<','; std::cout<<result.C[i][j];}
            std::cout<<']';
        }
        std::cout<<"]}\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 3;}
}
