#pragma once

#include "MatrixOperations.h"
#include <vector>

using namespace std;

// ================================================================
// =================== FULL ACCURACY Recursive Magnus =============
// ================================================================
CMatrix magnus_expansion_from_samples(
    const vector<CMatrix>& A_samples,
    double t0, double t1,
    int N, int max_n = 10);

CMatrix magnus_expansion(double t0, double t1, double integration_dt, int N,
    const CMatrix& H0, const CMatrix& H_mod,
    double eps0, double W, int max_n = 10);
