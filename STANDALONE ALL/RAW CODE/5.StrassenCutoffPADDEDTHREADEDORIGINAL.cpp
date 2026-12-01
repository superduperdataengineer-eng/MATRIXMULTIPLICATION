//5.Strassen Cutoff Padded Threaded Original
//based on pseudoCode from:
//https://www.scribd.com/document/813051577/Strassens-Algorithm-Pseudocode
//(from a textbook not found as of yet).
//Also on Coin collection Algorithm from class.
//THREAD SYNTAX BASED ON AI DEBUGGING
#include <iostream>
#include <vector>
#include <climits>
#include <cstdlib>
#include <ctime>
#include <thread>
#include <chrono>

using namespace std;

vector<vector<int>>& STRASSEN(vector<vector<int>>&A,vector<vector<int>>&B,vector<vector<int>>&C,int n, bool parallel=false){

    //ASSIGNMENT OF A11..A22 && B11..B22, INITIALIZATION TO ZERO.
    vector<vector<int>>A11(n/2,vector<int>(n/2)),A12(n/2,vector<int>(n/2)),A21(n/2,vector<int>(n/2)),
    A22(n/2,vector<int>(n/2)),B11(n/2,vector<int>(n/2)),B12(n/2,vector<int>(n/2)),
    B21(n/2,vector<int>(n/2)),B22(n/2,vector<int>(n/2));

    //BASE CASE WHEN YOU MULTIPLY THE ONE VALUE LEFT IN THE VECTOR TYPE VARIABLE.
    // if(n==1){
    //     C[0][0]+=A[0][0]*B[0][0];
    // }
    if (n <= 128) {
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < n; j++) {
                    C[i][j] += A[i][k] * B[k][j];
                }
            }
        }
        return C;
    }
    else{
        //Partition A,B,and C as in equations(4.2) from Cormen Textbook page 76 equation 4.9
        //for the 4 for loops in quadrants A11,A12,A21,A22,B11,B12,B21,B22.

        //QUADRANT A11,B11
        for(int i=0;i<n/2;i++){
            for(int j=0;j<n/2;j++){
                A11[i][j] = A[i][j];
                B11[i][j] = B[i][j];
            }
        }
        //QUADRANT A12,B12
        for(int i=0;i<n/2;i++){
            for(int j=n/2;j<n;j++){
                A12[i][j-n/2] = A[i][j];
                B12[i][j-n/2] = B[i][j];
            }
        }
        //QUADRANT A21,B21
        for(int i=n/2;i<n;i++){
            for(int j=0;j<n/2;j++){
                A21[i-n/2][j] = A[i][j];
                B21[i-n/2][j] = B[i][j];
            }
        }
        //QUADRANT A22,B22
        for(int i=n/2;i<n;i++){
            for(int j=n/2;j<n;j++){
                A22[i-n/2][j-n/2] = A[i][j];
                B22[i-n/2][j-n/2] = B[i][j];
            }
        }

        //Create n/2xn/2 matrices S1..S10 from pseudocode in Scribd
        vector<vector<int>>S1(n/2,vector<int>(n/2)),S2(n/2,vector<int>(n/2)),
        S3(n/2,vector<int>(n/2)),S4(n/2,vector<int>(n/2)),
        S5(n/2,vector<int>(n/2)),S6(n/2,vector<int>(n/2)),
        S7(n/2,vector<int>(n/2)),S8(n/2,vector<int>(n/2)),
        S9(n/2,vector<int>(n/2)),S10(n/2,vector<int>(n/2));

        //Create n/2xn/2 matrices P1..P7 from pseudocode in Scribd
        vector<vector<int>>P1(n/2,vector<int>(n/2)),P2(n/2,vector<int>(n/2)),
        P3(n/2,vector<int>(n/2)),P4(n/2,vector<int>(n/2)),
        P5(n/2,vector<int>(n/2)),P6(n/2,vector<int>(n/2)),
        P7(n/2,vector<int>(n/2));

        //Assignment of values for S on A11..A22 && B11..B22
        for(int i=0;i<A.size()/2;i++){
            for(int j=0;j<A.size()/2;j++){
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
        }
        //Below parallel is defaulted to false so threads don't recurse along with it, causing unnecessary threads that may overload the system
        //AI Debug recommend threshold of n>=256 for threads so it doesn't run too many threads
        if(parallel&&n>=256){
            thread t1([&](){
                STRASSEN(A11,S1,P1,n/2);
            });
            thread t2([&](){
                STRASSEN(S2,B22,P2,n/2);
            });
            thread t3([&](){
                STRASSEN(S3,B11,P3,n/2);
            });
            thread t4([&](){
                STRASSEN(A22,S4,P4,n/2);
            });
            thread t5([&](){
                STRASSEN(S5,S6,P5,n/2);
            });
            thread t6([&](){
                STRASSEN(S7,S8,P6,n/2);
            });
            thread t7([&](){
                STRASSEN(S9,S10,P7,n/2);
            });

            t1.join();
            t2.join();
            t3.join();
            t4.join();
            t5.join();
            t6.join();
            t7.join();
        }


        //Recursion for Strassen method, inserting each value 
        //as full matrix for next iteration for further recursion
        //until getting to base case.
        else{
            STRASSEN(A11, S1, P1, n/2);
            STRASSEN(S2, B22, P2, n/2);
            STRASSEN(S3, B11, P3, n/2);
            STRASSEN(A22, S4, P4, n/2);
            STRASSEN(S5, S6, P5, n/2);
            STRASSEN(S7, S8, P6, n/2);
            STRASSEN(S9, S10, P7, n/2);
        }

        //ASSIGNING VALUES FOR EACH QUADRANT ON THE C MATRIX 
        //PLUS COMBINING THEM INTO THE ORIGINAL C MATRIX.
        //NOTICE BELOW THAT SINCE THE SIZE OF THE C MATRIX
        //IS LARGER THAN THE SIZE OF THE P MATRICES,
        //I SUBTRACT n/2 FOR THE PORTIONS IN C THAT SURPASSES 
        //THE n/2 MARK SO AS TO NOT GET AN OUT OF BOUNDS ERROR
        //WHERE (n>P.size()),ALL THE WHILE ASSIGNING THE 
        //QUADRANTS IN C ITS RESPECTIVE VALUES BASED ON THE
        //VALUES OF P. 

        //C11
        for(int i=0;i<n/2;i++){
            for(int j=0;j<n/2;j++){
                C[i][j] += P5[i][j] + P4[i][j] - P2[i][j] + P6[i][j];
            }
        }
        //C12
        for(int i=0;i<n/2;i++){
            for(int j=n/2;j<n;j++){
                C[i][j] += P1[i][j-n/2] + P2[i][j-n/2];
            }
        }
        //C21
        for(int i=n/2;i<n;i++){
            for(int j=0;j<n/2;j++){
                C[i][j] += P3[i-n/2][j] + P4[i-n/2][j];
            }
        }
        //C22    
        for(int i=n/2;i<n;i++){
            for(int j=n/2;j<n;j++){
                C[i][j] += P5[i-n/2][j-n/2] + P1[i-n/2][j-n/2] - P3[i-n/2][j-n/2] - P7[i-n/2][j-n/2];
            }
        }
    }
    return C;
}

int maximus(int x, int y, int z){

    int maxNumbo = INT_MIN;

    if(x>maxNumbo){
        maxNumbo = x;
    }
    if(y>maxNumbo){
        maxNumbo = y;
    }
    if(z>maxNumbo){
        maxNumbo = z;
    }
    return maxNumbo;
}

//Next power of two - AI Debug
int countNoTwo(int number) {
    int power = 1;

    while (power < number) {
        power *= 2;
    }

    return power;
}

int main(){

    srand(time(0));

    // int numX = rand()%3000+1;//Number of rows of A
    // int numY = rand()%2000+1;//Number of rows of B and Columns of A
    // int numZ = rand()%5000+1;//number of columns of B

    int numX = 5000;
    int numY = 5001;
    int numZ = 5002;
    
    cout<<"NumX "<<numX<<" NumY "<<numY<<" NumZ "<<numZ<<"\n";

    //
    int maxNumberOfThree = maximus(numX, numY, numZ);//AI Debug
    int countNoOfTwo = countNoTwo(maxNumberOfThree);//AI Debug
 
    //Original Matrices
    vector<vector<int>>A(numX, vector<int>(numY));
    vector<vector<int>>B(numY, vector<int>(numZ));

    //Padded Matrices --AI Debug
    vector<vector<int>>pA(countNoOfTwo, vector<int>(countNoOfTwo));
    vector<vector<int>>pB(countNoOfTwo, vector<int>(countNoOfTwo));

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

    //Assignment of original Matrix into padded one(A) - AI Debug
    for(int i = 0; i < numX; i++){
        for(int j = 0; j < numY; j++){
            pA[i][j] = A[i][j];
        }
    }

    //Assignment of original Matrix into padded one(B) - AI Debug
    for(int i = 0; i < numY; i++){
        for(int j = 0; j < numZ; j++){
            pB[i][j] = B[i][j];
        }
    }

    vector<vector<int>>C(countNoOfTwo,(vector<int>(countNoOfTwo)));

    auto start = chrono::steady_clock::now();
    C=STRASSEN(pA,pB,C,countNoOfTwo, true);
    auto finish = chrono::steady_clock::now();
    chrono::duration<double, milli> runtime = finish - start;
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
    cout << "Runtime: " << runtime.count() << " milliseconds" << endl;

    return 0;
}