#pragma once
#include "common.h"
namespace ml {
// 1. Brute Force Original -- original i-j-k ordering.
inline Matrix bruteOriginal(const Matrix& A, const Matrix& B) {
    Matrix C = zeros(int(A.size()), int(B[0].size()));
    for (int i=0; i<int(A.size()); ++i)
        for (int j=0; j<int(B[0].size()); ++j)
            for (int k=0; k<int(A[i].size()); ++k)
                C[i][j] += A[i][k]*B[k][j];
    return C;
}
// 2. Brute Force Original Switched -- only the j and k loops are exchanged.
inline Matrix bruteSwitched(const Matrix& A, const Matrix& B) {
    Matrix C = zeros(int(A.size()), int(B[0].size()));
    for (int i=0; i<int(A.size()); ++i)
        for (int k=0; k<int(A[i].size()); ++k)
            for (int j=0; j<int(B[0].size()); ++j)
                C[i][j] += A[i][k]*B[k][j];
    return C;
}
// 3. Brute Force Threaded -- AI CODE; original i-j-k, row chunks.
inline Matrix bruteThreaded(const Matrix& A, const Matrix& B) {
    Matrix C = zeros(int(A.size()), int(B[0].size()));
    unsigned numThreads = std::thread::hardware_concurrency();
    if (numThreads==0) numThreads=4;
    if (numThreads>A.size()) numThreads=unsigned(A.size());
    int rowsPerThread = (int(A.size())+int(numThreads)-1)/int(numThreads);
    auto multiplyRows = [&](int startRow, int endRow) {
        for(int i=startRow; i<endRow; ++i)
            for(int j=0; j<int(B[0].size()); ++j) {
                C[i][j]=0;
                for(int k=0; k<int(A[i].size()); ++k)
                    C[i][j] += A[i][k]*B[k][j];
            }
    };
    std::vector<std::function<void()>> jobs;
    for(unsigned t=0;t<numThreads;++t) {
        int startRow=int(t)*rowsPerThread;
        int endRow=std::min(startRow+rowsPerThread,int(A.size()));
        if(startRow>=endRow) break;
        jobs.emplace_back([&,startRow,endRow]{ multiplyRows(startRow,endRow); });
    }
    runThreads(jobs);
    return C;
}
}
