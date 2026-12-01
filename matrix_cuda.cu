// MatrixLab CUDA algorithms, modes 0..6 map exactly to CPU IDs 0..6.
// Corrected indexes: A is m x p, B is p x n, C is m x n;
// row-major A[i*p+k], B[k*n+j], C[i*n+j].
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <thread>
#include <vector>

#ifndef MATRIXLAB_EXPORT
#  ifdef _WIN32
#    define MATRIXLAB_EXPORT extern "C" __declspec(dllexport)
#  else
#    define MATRIXLAB_EXPORT extern "C"
#  endif
#endif

static void checked(cudaError_t err) {
    if (err!=cudaSuccess) throw static_cast<int>(err);
}

struct DeviceBuffer {
    int* ptr=nullptr;
    explicit DeviceBuffer(std::size_t count) {
        if(count==0 || count>SIZE_MAX/sizeof(int)) throw -4;
        checked(cudaMalloc(reinterpret_cast<void**>(&ptr),count*sizeof(int)));
    }
    ~DeviceBuffer() { if(ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    int* get() const { return ptr; }
};

static dim3 gridFor(int rows,int cols) {
    return dim3((cols+15)/16,(rows+15)/16);
}

// BEGIN CUDA ALGORITHMS 1 AND 2 - BRUTE FORCE GPU / GPU PARALLEL ROWS
// Each CUDA thread calculates one output entry, iterating over shared k.
__global__ void multiplyRectAssign(const int* A,const int* B,int* C,
                                   int m,int p,int n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=m||j>=n) return;
    int sum=0;
    for(int k=0;k<p;++k)
        sum+=A[static_cast<std::size_t>(i)*p+k]*B[static_cast<std::size_t>(k)*n+j];
    C[static_cast<std::size_t>(i)*n+j]=sum;
}
// END CUDA ALGORITHMS 1 AND 2

// BEGIN CUDA ALGORITHM 3 - RECURSIVE RECTANGULAR MxPxN, FOUR CUDA STREAMS
// Offset kernel. Critical: A, B, C have *different leading dimensions*.
// A's stride is p, B's and C's stride is n.
__global__ void multiplySubAdd(const int* A,const int* B,int* C,
                               int lda,int ldb,int ldc,
                               int ar,int ac,int br,int bc,int cr,int cc,
                               int m,int p,int n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=m||j>=n) return;
    int sum=0;
    for(int k=0;k<p;++k)
        sum+=A[static_cast<std::size_t>(ar+i)*lda+ac+k]*
               B[static_cast<std::size_t>(br+k)*ldb+bc+j];
    C[static_cast<std::size_t>(cr+i)*ldc+cc+j]+=sum;
}

static void recursiveRectGPU(const int* A,const int* B,int* C,
                             int lda,int ldb,int ldc,
                             int ar,int ac,int br,int bc,int cr,int cc,
                             int m,int p,int n,cudaStream_t stream) {
    if(m<=0||p<=0||n<=0) return;
    // GPU cutoff avoids millions of one-element kernel launches.
    // It does not change the mathematical recursive partitioning.
    if(static_cast<long long>(m)*p*n<=128LL*128*128) {
        multiplySubAdd<<<gridFor(m,n),dim3(16,16),0,stream>>>(
            A,B,C,lda,ldb,ldc,ar,ac,br,bc,cr,cc,m,p,n);
        checked(cudaGetLastError());
        return;
    }
    const int m1=m/2,m2=m-m1;
    const int p1=p/2,p2=p-p1;
    const int n1=n/2,n2=n-n1;
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar,ac,br,bc,cr,cc,m1,p1,n1,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar,ac+p1,br+p1,bc,cr,cc,m1,p2,n1,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar,ac,br,bc+n1,cr,cc+n1,m1,p1,n2,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar,ac+p1,br+p1,bc+n1,cr,cc+n1,m1,p2,n2,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar+m1,ac,br,bc,cr+m1,cc,m2,p1,n1,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar+m1,ac+p1,br+p1,bc,cr+m1,cc,m2,p2,n1,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar+m1,ac,br,bc+n1,cr+m1,cc+n1,m2,p1,n2,stream);
    recursiveRectGPU(A,B,C,lda,ldb,ldc,ar+m1,ac+p1,br+p1,bc+n1,cr+m1,cc+n1,m2,p2,n2,stream);
}

static void launchRecursive4(const int* A,const int* B,int* C,
                             int m,int p,int n) {
    checked(cudaMemset(C,0,static_cast<std::size_t>(m)*n*sizeof(int)));
    const int m1=m/2,m2=m-m1,p1=p/2,p2=p-p1,n1=n/2,n2=n-n1;
    std::array<cudaStream_t,4> streams{};
    for(auto& s:streams) checked(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    try {
        // Each stream handles a distinct C output quadrant; only its own
        // stream issues the two sums targeting that quadrant (no data race).
        recursiveRectGPU(A,B,C,p,n,n,0,0,0,0,0,0,m1,p1,n1,streams[0]);
        recursiveRectGPU(A,B,C,p,n,n,0,p1,p1,0,0,0,m1,p2,n1,streams[0]);
        recursiveRectGPU(A,B,C,p,n,n,0,0,0,n1,0,n1,m1,p1,n2,streams[1]);
        recursiveRectGPU(A,B,C,p,n,n,0,p1,p1,n1,0,n1,m1,p2,n2,streams[1]);
        recursiveRectGPU(A,B,C,p,n,n,m1,0,0,0,m1,0,m2,p1,n1,streams[2]);
        recursiveRectGPU(A,B,C,p,n,n,m1,p1,p1,0,m1,0,m2,p2,n1,streams[2]);
        recursiveRectGPU(A,B,C,p,n,n,m1,0,0,n1,m1,n1,m2,p1,n2,streams[3]);
        recursiveRectGPU(A,B,C,p,n,n,m1,p1,p1,n1,m1,n1,m2,p2,n2,streams[3]);
        for(auto s:streams) checked(cudaStreamSynchronize(s));
    } catch(...) {
        for(auto s:streams) if(s) cudaStreamSynchronize(s);
        for(auto s:streams) if(s) cudaStreamDestroy(s);
        throw;
    }
    for(auto s:streams) if(s) cudaStreamDestroy(s);
}
// END CUDA ALGORITHM 3

// Shared CUDA Strassen primitives.
__global__ void matrixAdd(const int* A,const int* B,int* C,
                          std::size_t elements,int sign) {
    const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<elements) C[i]=A[i]+sign*B[i];
}
__global__ void strassenCombine(const int* P1,const int* P2,const int* P3,
                                const int* P4,const int* P5,const int* P6,
                                const int* P7,int* C,int n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=blockIdx.y*blockDim.y+threadIdx.y;
    const int h=n/2;
    if(i>=h||j>=h) return;
    const std::size_t t=static_cast<std::size_t>(i)*h+j;
    C[static_cast<std::size_t>(i)*n+j]=P5[t]+P4[t]-P2[t]+P6[t];
    C[static_cast<std::size_t>(i)*n+j+h]=P1[t]+P2[t];
    C[static_cast<std::size_t>(i+h)*n+j]=P3[t]+P4[t];
    C[static_cast<std::size_t>(i+h)*n+j+h]=P5[t]+P1[t]-P3[t]-P7[t];
}

// Odd square: the upper-left (n-1)^2 product plus omitted shared k,
// and the complete final row and column. All indices use n, not q, for A/B/C.
__global__ void finishOddSquare(const int* A,const int* B,const int* core,
                                int* C,int n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=n||j>=n) return;
    const int q=n-1;
    int value=0;
    if(i<q&&j<q) {
        value=core[static_cast<std::size_t>(i)*q+j]+A[static_cast<std::size_t>(i)*n+q]*B[static_cast<std::size_t>(q)*n+j];
    } else {
        for(int k=0;k<n;++k)
            value+=A[static_cast<std::size_t>(i)*n+k]*B[static_cast<std::size_t>(k)*n+j];
    }
    C[static_cast<std::size_t>(i)*n+j]=value;
}

static void copyQuadrant(const int* src,int* dest,int n,int r,int c,
                         cudaStream_t stream) {
    const int h=n/2;
    // Fixed row, column offsets AND pitch, all expressed in bytes correctly.
    checked(cudaMemcpy2DAsync(dest,static_cast<std::size_t>(h)*sizeof(int),
                              src+static_cast<std::size_t>(r)*n+c,
                              static_cast<std::size_t>(n)*sizeof(int),
                              static_cast<std::size_t>(h)*sizeof(int),h,
                              cudaMemcpyDeviceToDevice,stream));
}
static void addGPU(const int* A,const int* B,int* C,int n,int sign,
                   cudaStream_t stream) {
    const std::size_t count=static_cast<std::size_t>(n)*n;
    matrixAdd<<<static_cast<unsigned int>((count+255)/256),256,0,stream>>>(A,B,C,count,sign);
    checked(cudaGetLastError());
}

static void strassenSquareGPU(const int* A,const int* B,int* C,
                              int n,int cutoff,bool parallel,cudaStream_t stream) {
    if(n<=cutoff) {
        multiplyRectAssign<<<gridFor(n,n),dim3(16,16),0,stream>>>(A,B,C,n,n,n);
        checked(cudaGetLastError());
        return;
    }
    if(n%2) {
        const int q=n-1;
        const std::size_t count=static_cast<std::size_t>(q)*q;
        DeviceBuffer a(count),b(count),c(count);
        checked(cudaMemcpy2DAsync(a.get(),static_cast<std::size_t>(q)*sizeof(int),
                                  A,static_cast<std::size_t>(n)*sizeof(int),
                                  static_cast<std::size_t>(q)*sizeof(int),q,
                                  cudaMemcpyDeviceToDevice,stream));
        checked(cudaMemcpy2DAsync(b.get(),static_cast<std::size_t>(q)*sizeof(int),
                                  B,static_cast<std::size_t>(n)*sizeof(int),
                                  static_cast<std::size_t>(q)*sizeof(int),q,
                                  cudaMemcpyDeviceToDevice,stream));
        strassenSquareGPU(a.get(),b.get(),c.get(),q,cutoff,parallel,stream);
        finishOddSquare<<<gridFor(n,n),dim3(16,16),0,stream>>>(A,B,c.get(),C,n);
        checked(cudaGetLastError());
        checked(cudaStreamSynchronize(stream));
        return;
    }
    const int h=n/2;
    const std::size_t count=static_cast<std::size_t>(h)*h;
    DeviceBuffer A11(count),A12(count),A21(count),A22(count);
    DeviceBuffer B11(count),B12(count),B21(count),B22(count);
    copyQuadrant(A,A11.get(),n,0,0,stream); copyQuadrant(A,A12.get(),n,0,h,stream);
    copyQuadrant(A,A21.get(),n,h,0,stream); copyQuadrant(A,A22.get(),n,h,h,stream);
    copyQuadrant(B,B11.get(),n,0,0,stream); copyQuadrant(B,B12.get(),n,0,h,stream);
    copyQuadrant(B,B21.get(),n,h,0,stream); copyQuadrant(B,B22.get(),n,h,h,stream);
    DeviceBuffer S1(count),S2(count),S3(count),S4(count),S5(count);
    DeviceBuffer S6(count),S7(count),S8(count),S9(count),S10(count);
    addGPU(B12.get(),B22.get(),S1.get(),h,-1,stream);
    addGPU(A11.get(),A12.get(),S2.get(),h,+1,stream);
    addGPU(A21.get(),A22.get(),S3.get(),h,+1,stream);
    addGPU(B21.get(),B11.get(),S4.get(),h,-1,stream);
    addGPU(A11.get(),A22.get(),S5.get(),h,+1,stream);
    addGPU(B11.get(),B22.get(),S6.get(),h,+1,stream);
    addGPU(A12.get(),A22.get(),S7.get(),h,-1,stream);
    addGPU(B21.get(),B22.get(),S8.get(),h,+1,stream);
    addGPU(A11.get(),A21.get(),S9.get(),h,-1,stream);
    addGPU(B11.get(),B12.get(),S10.get(),h,+1,stream);
    DeviceBuffer P1(count),P2(count),P3(count),P4(count),P5(count),P6(count),P7(count);
    const int* inputA[7]={A11.get(),S2.get(),S3.get(),A22.get(),S5.get(),S7.get(),S9.get()};
    const int* inputB[7]={S1.get(),B22.get(),B11.get(),S4.get(),S6.get(),S8.get(),S10.get()};
    int* products[7]={P1.get(),P2.get(),P3.get(),P4.get(),P5.get(),P6.get(),P7.get()};

    if(parallel && n>=256) {
        // Seven independent products, equivalent to the seven CPU threads.
        // Parent's S matrices must finish before nonblocking child streams start.
        checked(cudaStreamSynchronize(stream));
        std::array<cudaStream_t,7> children{};
        for(auto& child:children) checked(cudaStreamCreateWithFlags(&child,cudaStreamNonBlocking));
        std::array<std::exception_ptr,7> errors{};
        std::vector<std::thread> workers;
        workers.reserve(7);
        for(int i=0;i<7;++i) workers.emplace_back([&,i]() {
                try { strassenSquareGPU(inputA[i],inputB[i],products[i],h,cutoff,false,children[i]);
                    checked(cudaStreamSynchronize(children[i])); }
                catch(...) { errors[i]=std::current_exception(); }
            });
        for(auto& worker:workers) worker.join();
        for(auto s:children) if(s) cudaStreamSynchronize(s);
        for(auto s:children) if(s) cudaStreamDestroy(s);
        for(const auto& e:errors) if(e) std::rethrow_exception(e);
    } else {
        for(int i=0;i<7;++i)
            strassenSquareGPU(inputA[i],inputB[i],products[i],h,cutoff,false,stream);
    }
    strassenCombine<<<gridFor(h,h),dim3(16,16),0,stream>>>(
        P1.get(),P2.get(),P3.get(),P4.get(),P5.get(),P6.get(),P7.get(),C,n);
    checked(cudaGetLastError());
    // Ensure temporary P/S/quadrant buffers stay alive until combination finishes.
    checked(cudaStreamSynchronize(stream));
}
// BEGIN CUDA ALGORITHMS 4/5 - PADDED STRASSEN CUTOFF 64/128
// strassenSquareGPU above uses exactly seven products and cutoff passed per mode.
// END CUDA ALGORITHMS 4/5

// BEGIN CUDA ALGORITHMS 6/7 - RECTANGULAR STRASSEN WITHOUT PADDING
// C_ij=StrassenSquare_ij + k>=q tail for i,j<q; all other cells use
// all k in [0,p). This is precisely the CPU remainder logic without padding.
__global__ void composeNoPadding(const int* A,const int* B,const int* square,
                                 int* C,int m,int p,int n,int q) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=m||j>=n) return;
    int value=(i<q&&j<q)?square[static_cast<std::size_t>(i)*q+j]:0;
    const int firstK=(i<q&&j<q)?q:0;
    for(int k=firstK;k<p;++k)
        value+=A[static_cast<std::size_t>(i)*p+k]*B[static_cast<std::size_t>(k)*n+j];
    C[static_cast<std::size_t>(i)*n+j]=value;
}
// END CUDA ALGORITHMS 6/7

static void runBrute(const int* A,const int* B,int* C,int m,int p,int n,int mode) {
    DeviceBuffer a(static_cast<std::size_t>(m)*p),b(static_cast<std::size_t>(p)*n);
    DeviceBuffer c(static_cast<std::size_t>(m)*n);
    checked(cudaMemcpy(a.get(),A,static_cast<std::size_t>(m)*p*sizeof(int),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(b.get(),B,static_cast<std::size_t>(p)*n*sizeof(int),cudaMemcpyHostToDevice));
    // Original and CPU-threaded variants are both CUDA-parallel output kernels.
    const dim3 block=(mode==0)?dim3(8,8):dim3(16,16);
    const dim3 grid((n+block.x-1)/block.x,(m+block.y-1)/block.y);
    multiplyRectAssign<<<grid,block>>>(a.get(),b.get(),c.get(),m,p,n);
    checked(cudaGetLastError()); checked(cudaDeviceSynchronize());
    checked(cudaMemcpy(C,c.get(),static_cast<std::size_t>(m)*n*sizeof(int),cudaMemcpyDeviceToHost));
}

static void runRecursive(const int* A,const int* B,int* C,int m,int p,int n) {
    DeviceBuffer a(static_cast<std::size_t>(m)*p),b(static_cast<std::size_t>(p)*n);
    DeviceBuffer c(static_cast<std::size_t>(m)*n);
    checked(cudaMemcpy(a.get(),A,static_cast<std::size_t>(m)*p*sizeof(int),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(b.get(),B,static_cast<std::size_t>(p)*n*sizeof(int),cudaMemcpyHostToDevice));
    launchRecursive4(a.get(),b.get(),c.get(),m,p,n);
    checked(cudaMemcpy(C,c.get(),static_cast<std::size_t>(m)*n*sizeof(int),cudaMemcpyDeviceToHost));
}

static void runPaddedStrassen(const int* A,const int* B,int* C,
                              int m,int p,int n,int cutoff) {
    int size=1;
    while(size<std::max({m,p,n})) {
        if(size>=8192) throw -4;
        size*=2;
    }
    if(size>8192) throw -4;
    const std::size_t elems=static_cast<std::size_t>(size)*size;
    std::vector<int> pa(elems,0),pb(elems,0),pc(elems);
    for(int i=0;i<m;++i)
        std::copy_n(A+static_cast<std::size_t>(i)*p,p,pa.data()+static_cast<std::size_t>(i)*size);
    for(int i=0;i<p;++i)
        std::copy_n(B+static_cast<std::size_t>(i)*n,n,pb.data()+static_cast<std::size_t>(i)*size);
    DeviceBuffer a(elems),b(elems),c(elems);
    const std::size_t bytes=elems*sizeof(int);
    checked(cudaMemcpy(a.get(),pa.data(),bytes,cudaMemcpyHostToDevice));
    checked(cudaMemcpy(b.get(),pb.data(),bytes,cudaMemcpyHostToDevice));
    strassenSquareGPU(a.get(),b.get(),c.get(),size,cutoff,true,0);
    checked(cudaDeviceSynchronize());
    checked(cudaMemcpy(pc.data(),c.get(),bytes,cudaMemcpyDeviceToHost));
    for(int i=0;i<m;++i)
        std::copy_n(pc.data()+static_cast<std::size_t>(i)*size,n,C+static_cast<std::size_t>(i)*n);
}

static void runNoPaddingStrassen(const int* A,const int* B,int* C,
                                 int m,int p,int n,bool threaded) {
    const int q=std::min({m,p,n});
    const std::size_t count=static_cast<std::size_t>(q)*q;
    // Extract only the real common q x q block: no power-of-two padding.
    std::vector<int> qa(count),qb(count);
    for(int i=0;i<q;++i) {
        std::copy_n(A+static_cast<std::size_t>(i)*p,q,qa.data()+static_cast<std::size_t>(i)*q);
        std::copy_n(B+static_cast<std::size_t>(i)*n,q,qb.data()+static_cast<std::size_t>(i)*q);
    }
    DeviceBuffer a(static_cast<std::size_t>(m)*p),b(static_cast<std::size_t>(p)*n);
    DeviceBuffer c(static_cast<std::size_t>(m)*n);
    DeviceBuffer sa(count),sb(count),sc(count);
    checked(cudaMemcpy(a.get(),A,static_cast<std::size_t>(m)*p*sizeof(int),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(b.get(),B,static_cast<std::size_t>(p)*n*sizeof(int),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(sa.get(),qa.data(),count*sizeof(int),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(sb.get(),qb.data(),count*sizeof(int),cudaMemcpyHostToDevice));
    strassenSquareGPU(sa.get(),sb.get(),sc.get(),q,256,threaded,0);
    composeNoPadding<<<gridFor(m,n),dim3(16,16)>>>(a.get(),b.get(),sc.get(),c.get(),m,p,n,q);
    checked(cudaGetLastError()); checked(cudaDeviceSynchronize());
    checked(cudaMemcpy(C,c.get(),static_cast<std::size_t>(m)*n*sizeof(int),cudaMemcpyDeviceToHost));
}

// CUDA mode is 0..6. No subtracting legacy offsets or reinterpreting index.
MATRIXLAB_EXPORT int __cdecl multiplyCUDAAlgorithm(const int* A,const int* B,
                                                   int* C,int m,int p,int n,int mode) {
    if(!A||!B||!C||m<1||p<1||n<1||mode<0||mode>6) return -1;
    if(m>10000||p>10000||n>10000) return -4;
    if(static_cast<long long>(m)*p+static_cast<long long>(p)*n+
            static_cast<long long>(m)*n>250000000LL) return -4;
    try {
        if(mode<=1) runBrute(A,B,C,m,p,n,mode);
        else if(mode==2) runRecursive(A,B,C,m,p,n);
        else if(mode==3) runPaddedStrassen(A,B,C,m,p,n,64);
        else if(mode==4) runPaddedStrassen(A,B,C,m,p,n,128);
        else runNoPaddingStrassen(A,B,C,m,p,n,mode==6);
        return 0;
    } catch(int error) {
        return error==0?-2:error;
    } catch(const std::bad_alloc&) {
        return -4;
    } catch(...) {
        return -3;
    }
}
