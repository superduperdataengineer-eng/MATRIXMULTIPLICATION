//3. Brute Force Threaded AI CODE
#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <ctime>

using namespace std;

vector<vector<int>> C;

void MATRIXMULTIPLY(vector<vector<int>>& A, vector<vector<int>>& B) {

    if (A[0].size() != B.size()) {
        cout << "Error: incompatible dimensions" << endl;
    }
    else
    {
        C = vector<vector<int>>(A.size(), vector<int>(B[0].size()));

        // THREADING
        unsigned int numThreads = thread::hardware_concurrency();
        if (numThreads == 0) numThreads = 4;
        if (numThreads > A.size()) numThreads = A.size();

        vector<thread> threads;

        int rowsPerThread = (A.size() + numThreads - 1) / numThreads;

        auto multiplyRows = [&](int startRow, int endRow) {

            for (int i = startRow; i < endRow; i++) {
                for (int j = 0; j < B[0].size(); j++) {
                    C[i][j] = 0;
                    for (int k = 0; k < A[i].size(); k++) {
                        C[i][j] += A[i][k] * B[k][j];
                    }
                }
            }
        };

        for (unsigned int t = 0; t < numThreads; t++) {
            int startRow = t * rowsPerThread;
            int endRow = startRow + rowsPerThread;

            if (endRow > A.size()) endRow = A.size();
            if (startRow >= endRow) break;

            threads.emplace_back(multiplyRows, startRow, endRow);
        }

        for (auto& t : threads) {
            t.join();
        }
    }
}

int main() {

    srand(time(0));

    // int numX = rand()%15002+1;//Number of rows of A
    // int numY = rand()%15001+1;//Number of rows of B and Columns of A
    // int numZ = rand()%15000+1;//number of columns of B

    int numX = 5000;
    int numY = 5001;
    int numZ = 5002;

    cout << "NumX " << numX << " NumY " << numY
         << " NumZ " << numZ << "\n";

    //Original Matrices
    vector<vector<int>> A(numX, vector<int>(numY));
    vector<vector<int>> B(numY, vector<int>(numZ));

    //Assignment of original matrices with random numbers
    for (int i = 0; i < numX; i++) {
        for (int j = 0; j < numY; j++) {
            A[i][j] = rand()%100+1;
        }
    }

    //Assignment of original matrices with random numbers
    for (int i = 0; i < numY; i++) {
        for (int j = 0; j < numZ; j++) {
            B[i][j] = rand()%100+1;
        }
    }

    //AI Debug
    auto start = chrono::steady_clock::now();
    MATRIXMULTIPLY(A, B);
    auto finish = chrono::steady_clock::now();

    chrono::duration<double, milli> runtime = finish - start;

    cout << "Runtime: " << runtime.count()
         << " milliseconds" << endl;

    for (int i = 0; i < C.size(); i++) {
        for (int j = 0; j < C[0].size(); j++) {
            cout << C[i][j] << endl;
        }
    }

    cout << "Runtime: " << runtime.count()
         << " milliseconds" << endl;

    return 0;
}
