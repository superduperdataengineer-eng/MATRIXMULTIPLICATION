//AI CREATED CODE BASED ON CODE 4 FOR DEMO PURPOSES
//7.Strassen Cutoff Threaded Sequential Original
#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <stdexcept>

using namespace std;

// STRASSEN MATRIX MULTIPLICATION WITHOUT PADDING
void STRASSEN(
    const vector<vector<int>>& A,
    const vector<vector<int>>& B,
    vector<vector<int>>& C,
    int n,
    bool parallel = false
) {

    // BASE CASE: CONVENTIONAL MULTIPLICATION
    if (n <= 256) {
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < n; j++) {
                    C[i][j] += A[i][k] * B[k][j];
                }
            }
        }
        return; //Although negligible since return is by reference, to optimize I made Strassen a void type
    }

    // ODD DIMENSIONS WITHOUT PADDING-DEBUG SESSION
    if (n % 2 != 0) {

        int q = n - 1;

        // Multiply the upper-left square
        STRASSEN(A, B, C, q, parallel);

        // Add the contribution of the omitted
        // row/column to the upper-left square
        for (int i = 0; i < q; i++) {
            for (int j = 0; j < q; j++) {
                C[i][j] += A[i][q] * B[q][j];
            }
        }

        // Calculate the last column
        for (int i = 0; i < q; i++) {
            for (int k = 0; k < n; k++) {
                C[i][q] += A[i][k] * B[k][q];
            }
        }

        // Calculate the last row
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                C[q][j] += A[q][k] * B[k][j];
            }
        }

        return;
    }

    int h = n / 2;

    // INITIALIZE QUADRANTS
    vector<vector<int>> A11(h, vector<int>(h));
    vector<vector<int>> A12(h, vector<int>(h));
    vector<vector<int>> A21(h, vector<int>(h));
    vector<vector<int>> A22(h, vector<int>(h));

    vector<vector<int>> B11(h, vector<int>(h));
    vector<vector<int>> B12(h, vector<int>(h));
    vector<vector<int>> B21(h, vector<int>(h));
    vector<vector<int>> B22(h, vector<int>(h));

    // PARTITION MATRICES
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {

            A11[i][j] = A[i][j];
            A12[i][j] = A[i][j + h];
            A21[i][j] = A[i + h][j];
            A22[i][j] = A[i + h][j + h];

            B11[i][j] = B[i][j];
            B12[i][j] = B[i][j + h];
            B21[i][j] = B[i + h][j];
            B22[i][j] = B[i + h][j + h];
        }
    }

    // INITIALIZE S1 THROUGH S10
    vector<vector<int>> S1(h, vector<int>(h));
    vector<vector<int>> S2(h, vector<int>(h));
    vector<vector<int>> S3(h, vector<int>(h));
    vector<vector<int>> S4(h, vector<int>(h));
    vector<vector<int>> S5(h, vector<int>(h));
    vector<vector<int>> S6(h, vector<int>(h));
    vector<vector<int>> S7(h, vector<int>(h));
    vector<vector<int>> S8(h, vector<int>(h));
    vector<vector<int>> S9(h, vector<int>(h));
    vector<vector<int>> S10(h, vector<int>(h));

    // INITIALIZE P1 THROUGH P7
    vector<vector<int>> P1(h, vector<int>(h));
    vector<vector<int>> P2(h, vector<int>(h));
    vector<vector<int>> P3(h, vector<int>(h));
    vector<vector<int>> P4(h, vector<int>(h));
    vector<vector<int>> P5(h, vector<int>(h));
    vector<vector<int>> P6(h, vector<int>(h));
    vector<vector<int>> P7(h, vector<int>(h));

    // CALCULATE S1 THROUGH S10
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {

            S1[i][j] = B12[i][j] - B22[i][j];
            S2[i][j] = A11[i][j] + A12[i][j];
            S3[i][j] = A21[i][j] + A22[i][j];
            S4[i][j] = B21[i][j] - B11[i][j];
            S5[i][j] = A11[i][j] + A22[i][j];
            S6[i][j] = B11[i][j] + B22[i][j];
            S7[i][j] = A12[i][j] - A22[i][j];
            S8[i][j] = B21[i][j] + B22[i][j];
            S9[i][j] = A11[i][j] - A21[i][j];
            S10[i][j] = B11[i][j] + B12[i][j];
        }
    }

    // PARALLEL STRASSEN
    if (parallel && n >= 256) {

        thread t1([&]() {
            STRASSEN(A11, S1, P1, h);
        });

        thread t2([&]() {
            STRASSEN(S2, B22, P2, h);
        });

        thread t3([&]() {
            STRASSEN(S3, B11, P3, h);
        });

        thread t4([&]() {
            STRASSEN(A22, S4, P4, h);
        });

        thread t5([&]() {
            STRASSEN(S5, S6, P5, h);
        });

        thread t6([&]() {
            STRASSEN(S7, S8, P6, h);
        });

        thread t7([&]() {
            STRASSEN(S9, S10, P7, h);
        });

        t1.join();
        t2.join();
        t3.join();
        t4.join();
        t5.join();
        t6.join();
        t7.join();
    }

    // SEQUENTIAL STRASSEN
    else {

        STRASSEN(A11, S1, P1, h);
        STRASSEN(S2, B22, P2, h);
        STRASSEN(S3, B11, P3, h);
        STRASSEN(A22, S4, P4, h);
        STRASSEN(S5, S6, P5, h);
        STRASSEN(S7, S8, P6, h);
        STRASSEN(S9, S10, P7, h);
    }

    // COMBINE P MATRICES INTO C
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {

            // C11
            C[i][j] += P5[i][j] + P4[i][j]
                     - P2[i][j] + P6[i][j];

            // C12
            C[i][j + h] += P1[i][j] + P2[i][j];

            // C21
            C[i + h][j] += P3[i][j] + P4[i][j];

            // C22
            C[i + h][j + h] += P5[i][j] + P1[i][j]
                             - P3[i][j] - P7[i][j];
        }
    }
}

//RECTANGULAR MATRIX MULTIPLICATION WITHOUT PADDING
vector<vector<int>> MULTIPLY_NO_PADDING(
    const vector<vector<int>>& A,
    const vector<vector<int>>& B,
    bool parallel = false
) {

    if (A.empty() || B.empty() ||
        A[0].empty() || B[0].empty() ||
        A[0].size() != B.size()) {

        throw invalid_argument(
            "Incompatible or empty matrices"
        );
    }

    int m = A.size();
    int p = B.size();
    int n = B[0].size();

    // LARGEST COMMON SQUARE
    int q = min({m, p, n});

    // RESULT MATRIX
    vector<vector<int>> C(m, vector<int>(n, 0));

    // STRASSEN FOR THE COMMON SQUARE
    STRASSEN(A, B, C, q, parallel);

    // REMAINING SHARED DIMENSION
    // Adds contributions where k >= q
    for (int i = 0; i < m; i++) {
        for (int k = q; k < p; k++) {
            for (int j = 0; j < n; j++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    // REMAINING ROWS
    for (int i = q; i < m; i++) {
        for (int k = 0; k < q; k++) {
            for (int j = 0; j < n; j++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    // REMAINING COLUMNS
    for (int i = 0; i < q; i++) {
        for (int k = 0; k < q; k++) {
            for (int j = q; j < n; j++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    return C;
}


int main() {

    srand(time(0));

    // MATRIX DIMENSIONS
    int numX = 5000;
    int numY = 5001;
    int numZ = 5002;

    cout << "NumX " << numX
         << " NumY " << numY
         << " NumZ " << numZ << "\n";

    // ORIGINAL MATRICES - NO PADDING
    vector<vector<int>> A(
        numX, vector<int>(numY)
    );

    vector<vector<int>> B(
        numY, vector<int>(numZ)
    );

    // RANDOM VALUES FOR A
    for (int i = 0; i < numX; i++) {
        for (int j = 0; j < numY; j++) {

            A[i][j] = rand() % 100 + 1;
        }
    }

    // RANDOM VALUES FOR B
    for (int i = 0; i < numY; i++) {
        for (int j = 0; j < numZ; j++) {

            B[i][j] = rand() % 100 + 1;
        }
    }

    // START TIMER
    auto start = chrono::steady_clock::now();

    // MULTIPLY WITHOUT PADDING
    vector<vector<int>> C =
        MULTIPLY_NO_PADDING(A, B, true);

    // STOP TIMER
    auto finish = chrono::steady_clock::now();

    chrono::duration<double, milli> runtime =
        finish - start;

    // PRINT FIRST 5X5 ELEMENTS
    for (int i = 0; i < 5 && i < numX; i++) {
        for (int j = 0; j < 5 && j < numZ; j++) {

            cout << C[i][j] << " ";
        }
        cout << endl;
    }

    cout << "Runtime: "
         << runtime.count()
         << " milliseconds" << endl;

    return 0;
}