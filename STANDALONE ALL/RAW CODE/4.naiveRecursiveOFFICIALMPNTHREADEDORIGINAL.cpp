//4.Naive Recursive MPN Threaded ORIGINAL
//THREAD SYNTAX BASED ON AI DEBUG
//MPN DEBUG ON AI
//Naive Recursive MPN THREADED ORIGINAL
#include <iostream>
#include <vector>
#include <climits>
#include <cstdlib>
#include <ctime>
#include <thread>
#include <chrono>

using namespace std;

vector<vector<int>>& SQUAREMATRIXMULTIPLYRECURSIVE(
    vector<vector<int>>&A,int rowA, int colA,
    vector<vector<int>>&B,int rowB,int colB,
    vector<vector<int>>&C, int rowC, int colC,
    int m, int p, int n, bool parallel=false){

        //AI Debug for a mxp times pxn = mxn matrix
        //----------------------------------------------------
        if(m==0||p==0||n==0){//AI DEBUG
            return C;
        }
        if(m==1&&p==1&&n==1){
            C[rowC][colC]+=A[rowA][colA]*B[rowB][colB];
            return C;
        }

        //m values-AI DEBUG
        int m1 = m/2;
        int m2 = m-m1;

        //p values
        int p1 = p/2;
        int p2 = p-p1;

        //n values
        int n1 = n/2;
        int n2 = n-n1;
        //----------------------------------------------------
        if(parallel){//THREAD SYNTAX-AI DEBUG

            thread t1([&](){
                //C11
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB,C,rowC,colC,m1,p1,n1,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB,C,rowC,colC,m1,p2,n1,false);
            });
            thread t2([&](){
                //C12
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB+n1,C,rowC,colC+n1,m1,p1,n2,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB+n1,C,rowC,colC+n1,m1,p2,n2,false);
            });

            thread t3([&](){
                //C21
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB,C,rowC+m1,colC,m2,p1,n1,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB,C,rowC+m1,colC,m2,p2,n1,false);
            });

            thread t4([&](){
                //C22
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB+n1,C,rowC+m1,colC+n1,m2,p1,n2,false);
                SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB+n1,C,rowC+m1,colC+n1,m2,p2,n2,false);
            });

            t1.join();
            t2.join();
            t3.join();
            t4.join();
        }
        else{//parallel defaults to false here, so it's not included.
            //C11
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB,C,rowC,colC,m1,p1,n1);
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB,C,rowC,colC,m1,p2,n1);

            //C12
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA,B,rowB,colB+n1,C,rowC,colC+n1,m1,p1,n2);
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA,colA+p1,B,rowB+p1,colB+n1,C,rowC,colC+n1,m1,p2,n2);

            //C21
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB,C,rowC+m1,colC,m2,p1,n1);
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB,C,rowC+m1,colC,m2,p2,n1);

            //C22
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA,B,rowB,colB+n1,C,rowC+m1,colC+n1,m2,p1,n2);
            SQUAREMATRIXMULTIPLYRECURSIVE(A,rowA+m1,colA+p1,B,rowB+p1,colB+n1,C,rowC+m1,colC+n1,m2,p2,n2);
        }
        return C;
    }

int main(){

    srand(time(0));

    // int numX = rand()%5000+1;//Number of rows of A
    // int numY = rand()%2000+1;//Number of rows of B and Columns of A
    // int numZ = rand()%3000+1;//number of columns of B

    int numX = 5000;
    int numY = 5001;
    int numZ = 5002;
    cout<<"NumX "<<numX<<" NumY "<<numY<<" NumZ "<<numZ<<"\n";

    //Original Matrices
    vector<vector<int>>A(numX, vector<int>(numY));
    vector<vector<int>>B(numY, vector<int>(numZ));

    //Assignment of original matrices with random numbers
    for(int i=0;i<numX;i++){
        for(int j=0;j<numY;j++){
            A[i][j]=rand()%100+1;
        }
    }

    //Assignment of original matrices with random numbers
    for(int i=0;i<numY;i++){
        for(int j=0;j<numZ;j++){
            B[i][j]=rand()%100+1;
        }
    }

    vector<vector<int>>C(numX,(vector<int>(numZ)));

    auto start=chrono::steady_clock::now();
    C=SQUAREMATRIXMULTIPLYRECURSIVE(A,0,0,B,0,0,C,0,0,numX,numY,numZ,true);
    auto finish=chrono::steady_clock::now();
    chrono::duration<double,std::milli> runtime = finish-start;

    // for(int i=0;i<numX;i++){
    //     for(int j=0;j<numZ;j++){
    //         cout<<C[i][j]<<endl;
    //     }
    // }
    for(int i=0;i<5 && i<numX;i++){
        for(int j=0;j<5 && j<numZ;j++){
            cout<<C[i][j]<<" ";
        }
        cout<<endl;
    }
    cout<<"Runtime: "<<runtime.count()<<" milliseconds"<<endl;

    return 0;
}