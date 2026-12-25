#if 0

#include <iomanip>
#include <chrono>
#include <iostream>
#include <vector>
#include <string>
#include <mkl.h>
#include <omp.h>
#include "AllComputationalMethods.h"
#include "RungeKutt.h"

using namespace std;
using namespace utils;
using namespace matrix_ops;
using namespace runge_kutta_simple;

using complexd = complex<double>;
using CMatrix = vector<complexd>;

const double PI = 3.14159265358979323846;

// Вводим константы для экспериментов
const int N = 128;              // Размерность системы
const int NUM_ITERS = 4;        // Количество итераций для усреднения времени (warm-up + bench)

int main() {
    mkl_set_dynamic(0);
    omp_set_dynamic(0);

    mkl_set_num_threads(6);
    omp_set_num_threads(6);

    const double dt = 1e-5;
    const double T = 1.0;
    const double diag_min = 10.0;

    // Вводим параметры динамического H(t)
    const double W = 2.0 * PI; // 1 Hz
    const double eps0 = 1.0;

    std::cout << "Generating test matrices N=" << N << "...\n";

    // H(t) = H0_test + Hmod_test * cos(W*t)
    CMatrix H0_test = utils::generate_hermitian_matrix(N, diag_min);
    CMatrix Hmod_test = utils::generate_hermitian_matrix(N, diag_min / 2.0);

    std::vector<double> condition_numbers = { 10.0, 100.0, 1000.0, 10000.0 };
    std::vector<CMatrix> spectral_matrices;
    std::vector<CMatrix> spectral_V_matrices;
    std::vector<CMatrix> spectral_D_matrices;

    // Второе слагаемое для спектральных тестов (чтобы H(t) зависело от времени)
    CMatrix Hmod_spectral = utils::generate_hermitian_matrix(N, 1.0);

    for (size_t i = 0; i < condition_numbers.size(); ++i) {
        double kappa = condition_numbers[i];
        auto [H, V, D] = utils::generate_spectral_matrix(N, kappa, 3.0);
        spectral_matrices.push_back(H);
        spectral_V_matrices.push_back(V);
        spectral_D_matrices.push_back(D);
    }

    std::ofstream results_txt(utils::results_path("magnus_experiment_results.txt"));
    results_txt << std::scientific << std::setprecision(12);
    std::cout << std::scientific << std::setprecision(12);

    // =====================================================================
    // EXPERIMENT 1: Omega Accuracy Comparison (H(t) dependent)
    // =====================================================================
    const double T_int = dt;
    const double integration_dt = dt * 0.01; // НА 4 ПОРЯДКА МЕНЬШЕ

    // ТАК КАК НЕТ АНАЛИТИЧЕСКОГО РЕШЕНИЯ ДЛЯ [A,B]!=0, используем сверхточный Магнус 10 порядка как Эталон
    std::cout << "Computing Fine-Grid Reference Omega for Exp 1...\n";
    CMatrix Omega_ref_dt = magnus_expansion(0.0, T_int, integration_dt * 0.1, N, H0_test, Hmod_test, eps0, W, 10);

    vector<CMatrix> A_samples = generate_samples(0.0, T_int, integration_dt, N, H0_test, Hmod_test, eps0, W);
    CMatrix H0_anti_herm = matrix_ops::mat_scale(H0_test, complexd(0.0, -1.0));
    CMatrix Hmod_anti_herm = matrix_ops::mat_scale(Hmod_test, complexd(0.0, -1.0));

    results_txt << "=================================================================\n";
    results_txt << "EXPERIMENT 1: Comparison of Omega Matrix Calculation Accuracy (H(t) = A + B cos(Wt))\n";
    results_txt << "Reference: Recursive Magnus 10th order on fine grid\n";
    results_txt << "-----------------------------------------------------------------\n";
    results_txt << "Method | K | Max Element Diff | Max Eig Diff | Time (ms)\n";
    results_txt << "-----------------------------------------------------------------\n";

    // 1. Classic Magnus Expansion
    for (int k = 1; k <= 2; ++k) {
        CMatrix Omega_calc(N * N);
        auto start = chrono::high_resolution_clock::now();
        for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
            Omega_calc = magnus_classic(0.0, T_int, integration_dt, N, H0_test, Hmod_test, eps0, W, k);
        }
        auto end = chrono::high_resolution_clock::now();
        double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

        CMatrix diff(N * N, complexd(0.0, 0.0));
        matrix_ops::mat_sub(Omega_calc, Omega_ref_dt, diff, N);
        results_txt << "Classic | " << k << " | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref_dt, N)
            << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
    }

    // 2. ACC Expansion
    for (int k = 1; k <= 5; ++k) {
        CMatrix Omega_calc(N * N);
        auto start = chrono::high_resolution_clock::now();
        for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
            Omega_calc = magnus_ACC(A_samples, integration_dt, N, k);
        }
        auto end = chrono::high_resolution_clock::now();
        double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

        CMatrix diff(N * N, complexd(0.0, 0.0));
        matrix_ops::mat_sub(Omega_calc, Omega_ref_dt, diff, N);
        results_txt << "ACC | " << k << " | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref_dt, N)
            << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
    }

    // 3. Recursive Expansion
    for (int k = 1; k <= 8; ++k) {
        CMatrix Omega_calc(N * N);
        auto start = chrono::high_resolution_clock::now();
        for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
            Omega_calc = magnus_expansion(0.0, T_int, integration_dt, N, H0_test, Hmod_test, eps0, W, k);
        }
        auto end = chrono::high_resolution_clock::now();
        double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

        CMatrix diff(N * N, complexd(0.0, 0.0));
        matrix_ops::mat_sub(Omega_calc, Omega_ref_dt, diff, N);
        results_txt << "Recursive | " << k << " | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref_dt, N)
            << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
    }

    // 4. Formula 3.14
    {
        CMatrix Omega_314(N * N);
        auto start = chrono::high_resolution_clock::now();
        for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
            Omega_314 = magnus_3_14(0.0, T_int, integration_dt, N, H0_anti_herm, Hmod_anti_herm, eps0, W);
        }
        auto end = chrono::high_resolution_clock::now();
        double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

        CMatrix diff(N * N, complexd(0.0, 0.0));
        matrix_ops::mat_sub(Omega_314, Omega_ref_dt, diff, N);
        results_txt << "Formula 3.14 | 4 | " << matrix_ops::max_element_diff(Omega_314, Omega_ref_dt, N)
            << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
    }

    // =====================================================================
    // EXPERIMENT 2: Matrix Exponentiation Methods for Dynamic Omega
    // =====================================================================
    {
        std::ofstream exp2_results(utils::results_path("experiment2_results.txt"));
        exp2_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 2: Matrix Exponentiation Comparison...\n";

        exp2_results << "=================================================================\n";
        exp2_results << "EXPERIMENT 2: Comparison of exp(Omega) calculation accuracy\n";
        exp2_results << "Omega is taken from Fine-Grid Magnus (Exp 1)\n";
        exp2_results << "Reference: Eigen-based Pade approximation (expm_pade_eigen)\n";
        exp2_results << "-----------------------------------------------------------------\n";
        exp2_results << "Method | Parameters | Max Element Diff | Max Eig Diff | Time (ms)\n";
        exp2_results << "-----------------------------------------------------------------\n";

        CMatrix U_ref = matrix_ops::expm_pade_eigen(Omega_ref_dt, N);

        // 1. Taylor Expansion
        std::vector<int> taylor_terms = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30 };
        for (int terms : taylor_terms) {
            CMatrix U_calc(N * N);
            auto start = chrono::high_resolution_clock::now();
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                U_calc = matrix_ops::expm_taylor(Omega_ref_dt, N, terms);
            }
            auto end = chrono::high_resolution_clock::now();
            double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

            CMatrix diff(N * N, complexd(0.0, 0.0));
            matrix_ops::mat_sub(U_calc, U_ref, diff, N);
            exp2_results << "Taylor | terms=" << terms << " | " << matrix_ops::max_element_diff(U_calc, U_ref, N)
                << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
        }

        // 2. Chebyshev Expansion
        std::vector<int> cheb_terms = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 25 };
        for (int M : cheb_terms) {
            CMatrix U_calc(N * N);
            auto start = chrono::high_resolution_clock::now();
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                U_calc = matrix_ops::expm_cheb(Omega_ref_dt, N, M);
            }
            auto end = chrono::high_resolution_clock::now();
            double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

            CMatrix diff(N * N, complexd(0.0, 0.0));
            matrix_ops::mat_sub(U_calc, U_ref, diff, N);
            exp2_results << "Chebyshev | M=" << M << " | " << matrix_ops::max_element_diff(U_calc, U_ref, N)
                << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
        }

        // 3. Стандартный Pade
        {
            CMatrix U_calc(N * N);
            auto start = chrono::high_resolution_clock::now();
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                U_calc = matrix_ops::expm_pade_eigen(Omega_ref_dt, N);
            }
            auto end = chrono::high_resolution_clock::now();
            double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;
            exp2_results << "Eigen-Pade | -- | 0.000000e+00 | 0.000000e+00 | " << time_ms << "\n";
        }

        exp2_results.close();
        std::cout << "Experiment 2 results written to experiment2_results.txt\n";
    }

    // Эталонная матрица для Экспериментов 3, 3b и 7
    CMatrix U_exact = utils::eye(N);

    // =====================================================================
    // EXPERIMENT 3: ODE Solving U'(t) = -iH(t)*U(t)
    // =====================================================================
    {
        std::ofstream exp3_results(utils::results_path("experiment3_results.txt"));
        exp3_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 3: ODE Solving Comparison (H(t) dependent)...\n";

        // ГЕНЕРИРУЕМ ЭТАЛОН: Сверхточный РК4 (шаг 1e-6)
        double fine_rk_dt = 1e-6;
        int exact_steps = (int)std::round(T / fine_rk_dt);

        std::cout << "Computing Exact U(T) via fine RK4 (dt=1e-6)...\n";
        auto start_exact = chrono::high_resolution_clock::now();
        // RK4 не усредняем в цикле
        for (int step = 0; step < exact_steps; ++step) {
            U_exact = runge_kutta_simple::runge_kutta_step(step * fine_rk_dt, H0_test, Hmod_test, W, U_exact, fine_rk_dt, N);
        }
        auto end_exact = chrono::high_resolution_clock::now();
        std::cout << "Done in " << chrono::duration_cast<chrono::microseconds>(end_exact - start_exact).count() / 1000.0 << " ms\n";

        // Method 1: Standard Runge-Kutta
        {
            double rk_dt = 1e-4; // Обычный шаг
            int num_steps = (int)std::round(T / rk_dt);

            CMatrix U_rk = utils::eye(N);
            auto start_rk = chrono::high_resolution_clock::now();
            for (int step = 0; step < num_steps; ++step) {
                U_rk = runge_kutta_simple::runge_kutta_step(step * rk_dt, H0_test, Hmod_test, W, U_rk, rk_dt, N);
            }
            auto end_rk = chrono::high_resolution_clock::now();
            double time_rk_ms = chrono::duration_cast<chrono::microseconds>(end_rk - start_rk).count() / 1000.0; // RK не усредняем

            CMatrix diff_rk(N * N, complexd(0.0, 0.0));
            matrix_ops::mat_sub(U_rk, U_exact, diff_rk, N);
            exp3_results << "Runge-Kutta dt=1e-4 | " << matrix_ops::max_element_diff(U_rk, U_exact, N) << " | " << time_rk_ms << "\n";
        }

        // Method 2: Piecewise Magnus ACC + Chebyshev
        {
            double macro_dt = 0.01;
            CMatrix U_magnus(N * N);
            auto start_magnus = chrono::high_resolution_clock::now();
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                U_magnus = piecewise_magnus_solver(0.0, T, macro_dt, N, H0_test, Hmod_test, eps0, W, 4);
            }
            auto end_magnus = chrono::high_resolution_clock::now();
            double time_magnus_ms = chrono::duration_cast<chrono::microseconds>(end_magnus - start_magnus).count() / 1000.0 / NUM_ITERS;

            CMatrix diff_magnus(N * N, complexd(0.0, 0.0));
            matrix_ops::mat_sub(U_magnus, U_exact, diff_magnus, N);

            exp3_results << "Piecewise Magnus ACC | " << matrix_ops::max_element_diff(U_magnus, U_exact, N) << " | " << time_magnus_ms << "\n";
        }
        exp3_results.close();
    }

    // =====================================================================
    // EXPERIMENT 3b: Work-Precision Diagram
    // =====================================================================
    {
        std::ofstream exp3b_results(utils::results_path("experiment3b_work_precision.txt"));
        exp3b_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 3b: Work-Precision Diagram (RK4 vs Magnus)...\n";
        exp3b_results << "Method | Step | Error | Time(ms)\n";
        exp3b_results << "------------------------------------------------\n";

        // Прогоняем RK4 с разными шагами
        std::vector<double> rk_steps = { 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5 };
        for (double s_dt : rk_steps) {
            int num_steps = (int)std::round(T / s_dt);
            CMatrix U_rk = utils::eye(N);
            
            auto start = chrono::high_resolution_clock::now();
            for (int step = 0; step < num_steps; ++step) {
                U_rk = runge_kutta_simple::runge_kutta_step(step * s_dt, H0_test, Hmod_test, W, U_rk, s_dt, N);
            }
            auto end = chrono::high_resolution_clock::now();
            double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0;

            double err = matrix_ops::max_element_diff(U_rk, U_exact, N);
            exp3b_results << "RK4 | " << s_dt << " | " << err << " | " << time_ms << "\n";
        }

        // Прогоняем Magnus с разными макро-шагами
        std::vector<double> mag_steps = { 2e-1, 1e-1, 5e-2, 1e-2, 5e-3, 1e-3 };
        for (double m_dt : mag_steps) {
            CMatrix U_magnus(N * N);
            
            auto start = chrono::high_resolution_clock::now();
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                U_magnus = piecewise_magnus_solver(0.0, T, m_dt, N, H0_test, Hmod_test, eps0, W, 4);
            }
            auto end = chrono::high_resolution_clock::now();
            double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

            double err = matrix_ops::max_element_diff(U_magnus, U_exact, N);
            exp3b_results << "Magnus | " << m_dt << " | " << err << " | " << time_ms << "\n";
        }
        
        exp3b_results.close();
        std::cout << "Experiment 3b results written to experiment3b_work_precision.txt\n";
    }

    // =====================================================================
    // ============= EXPERIMENT 4: Omega Stability Analysis ===============
    // =====================================================================
    {
        std::ofstream exp4_results(utils::results_path("experiment4_results.txt"));
        if (!exp4_results.is_open()) {
            std::cerr << "Error opening experiment4_results.txt" << std::endl;
            return 1;
        }
        exp4_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 4: Omega Stability Analysis (H(t) dependent)...\n";

        exp4_results << "=================================================================\n";
        exp4_results << "EXPERIMENT 4: Omega Stability Analysis for Spectral Matrices (H(t) = A + B cos(Wt))\n";
        exp4_results << "N=" << N << ", dt=" << dt << "\n";
        exp4_results << "Reference: Recursive Magnus 10th order on fine grid\n";
        exp4_results << "-----------------------------------------------------------------\n";
        exp4_results << "Kappa | Method | Max Element Diff | Max Eig Diff | Time (ms)\n";
        exp4_results << "-----------------------------------------------------------------\n";

        for (size_t mat_idx = 0; mat_idx < spectral_matrices.size(); ++mat_idx) {
            double kappa = condition_numbers[mat_idx];
            const CMatrix& H_A = spectral_matrices[mat_idx];
            const CMatrix& H_B = Hmod_spectral;

            std::cout << "Computing Fine-Grid Reference Omega for kappa " << kappa << "...\n";

            CMatrix Omega_ref;
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                Omega_ref = magnus_expansion(0.0, T_int, integration_dt * 0.1, N, H_A, H_B, eps0, W, 10);
            }

            vector<CMatrix> A_samples_k = generate_samples(0.0, T_int, integration_dt, N, H_A, H_B, eps0, W);
            CMatrix H_A_anti = matrix_ops::mat_scale(H_A, complexd(0.0, -1.0));
            CMatrix H_B_anti = matrix_ops::mat_scale(H_B, complexd(0.0, -1.0));

            // Classic Magnus (k=2)
            {
                CMatrix Omega_calc(N * N);
                auto start = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    Omega_calc = magnus_classic(0.0, T_int, integration_dt, N, H_A, H_B, eps0, W, 2);
                }
                auto end = chrono::high_resolution_clock::now();
                double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

                CMatrix diff(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(Omega_calc, Omega_ref, diff, N);
                exp4_results << kappa << " | Classic | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
            }

            // ACC Magnus (k=5)
            {
                CMatrix Omega_calc(N * N);
                auto start = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    Omega_calc = magnus_ACC(A_samples_k, integration_dt, N, 5);
                }
                auto end = chrono::high_resolution_clock::now();
                double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

                CMatrix diff(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(Omega_calc, Omega_ref, diff, N);
                exp4_results << kappa << " | ACC | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
            }

            // Recursive Magnus (k=8)
            {
                CMatrix Omega_calc(N * N);
                auto start = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    Omega_calc = magnus_expansion(0.0, T_int, integration_dt, N, H_A, H_B, eps0, W, 8);
                }
                auto end = chrono::high_resolution_clock::now();
                double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

                CMatrix diff(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(Omega_calc, Omega_ref, diff, N);
                exp4_results << kappa << " | Recursive | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
            }

            // Formula 3.14
            {
                CMatrix Omega_calc(N * N);
                auto start = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    Omega_calc = magnus_3_14(0.0, T_int, integration_dt, N, H_A_anti, H_B_anti, eps0, W);
                }
                auto end = chrono::high_resolution_clock::now();
                double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

                CMatrix diff(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(Omega_calc, Omega_ref, diff, N);
                exp4_results << kappa << " | Formula 3.14 | " << matrix_ops::max_element_diff(Omega_calc, Omega_ref, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
            }
        }
        exp4_results.close();
        std::cout << "Experiment 4 results written to experiment4_results.txt\n";
    }

    // =====================================================================
    // ============= EXPERIMENT 5: Matrix Exponent Stability ==============
    // =====================================================================
    {
        std::ofstream exp5_results(utils::results_path("experiment5_results.txt"));
        if (!exp5_results.is_open()) {
            std::cerr << "Error opening experiment5_results.txt" << std::endl;
            return 1;
        }
        exp5_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 5: Matrix Exponent Stability Analysis...\n";

        exp5_results << "=================================================================\n";
        exp5_results << "EXPERIMENT 5: Exponentiation Stability for Dynamic Omega\n";
        exp5_results << "N=" << N << "\n";
        exp5_results << "Reference: Eigen Pade applied to Magnus-generated Omega\n";
        exp5_results << "-----------------------------------------------------------------\n";
        exp5_results << "Kappa | Method | Max Element Diff | Max Eig Diff | Time (ms)\n";
        exp5_results << "-----------------------------------------------------------------\n";

        for (size_t mat_idx = 0; mat_idx < spectral_matrices.size(); ++mat_idx) {
            double kappa = condition_numbers[mat_idx];
            const CMatrix& H_A = spectral_matrices[mat_idx];
            const CMatrix& H_B = Hmod_spectral;

            std::cout << "Testing matrix exponent stability for kappa " << kappa << "\n";

            vector<CMatrix> A_samp = generate_samples(0.0, T_int, integration_dt, N, H_A, H_B, eps0, W);
            CMatrix Omega_test = magnus_ACC(A_samp, integration_dt, N, 4);
            CMatrix U_ref = matrix_ops::expm_pade_eigen(Omega_test, N);

            // Taylor method (terms = 30)
            {
                CMatrix U_calc(N * N);
                auto start = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    U_calc = matrix_ops::expm_taylor(Omega_test, N, 30);
                }
                auto end = chrono::high_resolution_clock::now();
                double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

                CMatrix diff(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(U_calc, U_ref, diff, N);
                exp5_results << kappa << " | Taylor | " << matrix_ops::max_element_diff(U_calc, U_ref, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
            }

            // Chebyshev method (M = 25)
            {
                CMatrix U_calc(N * N);
                auto start = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    U_calc = matrix_ops::expm_cheb(Omega_test, N, 25);
                }
                auto end = chrono::high_resolution_clock::now();
                double time_ms = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

                CMatrix diff(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(U_calc, U_ref, diff, N);
                exp5_results << kappa << " | Chebyshev | " << matrix_ops::max_element_diff(U_calc, U_ref, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff, N) << " | " << time_ms << "\n";
            }
        }
        exp5_results.close();
        std::cout << "Experiment 5 results written to experiment5_results.txt\n";
    }

    // =====================================================================
    // ============= EXPERIMENT 6: ODE Stability Analysis ================
    // =====================================================================
    {
        std::ofstream exp6_results(utils::results_path("experiment6_results.txt"));
        if (!exp6_results.is_open()) {
            std::cerr << "Error opening experiment6_results.txt" << std::endl;
            return 1;
        }
        exp6_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 6: ODE Stability Analysis (H(t) dependent)...\n";

        exp6_results << "=================================================================\n";
        exp6_results << "EXPERIMENT 6: ODE Solution Stability Analysis for Spectral Matrices (H(t) = A + B cos(Wt))\n";
        exp6_results << "N=" << N << ", T=" << T << "\n";
        exp6_results << "Reference: Fine-grid RK4 (dt=1e-6)\n";
        exp6_results << "-----------------------------------------------------------------\n";
        exp6_results << "Kappa | Method | Max Element Diff | Max Eig Diff | Time (ms)\n";
        exp6_results << "-----------------------------------------------------------------\n";

        double fine_rk_dt = 1e-6;
        int exact_steps = (int)std::round(T / fine_rk_dt);

        for (size_t mat_idx = 0; mat_idx < spectral_matrices.size(); ++mat_idx) {
            double kappa = condition_numbers[mat_idx];
            const CMatrix& H_A = spectral_matrices[mat_idx];
            const CMatrix& H_B = Hmod_spectral;

            std::cout << "Computing Fine-Grid Reference U(T) for kappa " << kappa << "...\n";

            auto start_exact = chrono::high_resolution_clock::now();
            CMatrix U_exact_local = utils::eye(N);
            for (int step = 0; step < exact_steps; ++step) {
                U_exact_local = runge_kutta_simple::runge_kutta_step(step * fine_rk_dt, H_A, H_B, W, U_exact_local, fine_rk_dt, N);
            }
            auto end_exact = chrono::high_resolution_clock::now();
            std::cout << "Done in " << chrono::duration_cast<chrono::microseconds>(end_exact - start_exact).count() / 1000.0 << " ms\n";

            // Method 1: Runge-Kutta with normal dt = 1e-4
            {
                double rk_dt = 1e-4;
                int num_steps = (int)std::round(T / rk_dt);

                CMatrix U_rk = utils::eye(N);
                auto start_rk = chrono::high_resolution_clock::now();
                for (int step = 0; step < num_steps; ++step) {
                    U_rk = runge_kutta_simple::runge_kutta_step(step * rk_dt, H_A, H_B, W, U_rk, rk_dt, N);
                }
                auto end_rk = chrono::high_resolution_clock::now();
                double time_rk_ms = chrono::duration_cast<chrono::microseconds>(end_rk - start_rk).count() / 1000.0; // RK не усредняем

                CMatrix diff_rk(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(U_rk, U_exact_local, diff_rk, N);
                exp6_results << kappa << " | Runge-Kutta dt=1e-4 | " << matrix_ops::max_element_diff(U_rk, U_exact_local, N)
                    << " | " << matrix_ops::max_eigenvalue_modulus_hermitian(diff_rk, N) << " | " << time_rk_ms << "\n";
            }

            // Method 2: Piecewise Magnus ACC + Chebyshev
            {
                double macro_dt = 0.01;
                CMatrix U_magnus(N * N);
                auto start_magnus = chrono::high_resolution_clock::now();
                for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                    U_magnus = piecewise_magnus_solver(0.0, T, macro_dt, N, H_A, H_B, eps0, W, 4);
                }
                auto end_magnus = chrono::high_resolution_clock::now();
                double time_magnus_ms = chrono::duration_cast<chrono::microseconds>(end_magnus - start_magnus).count() / 1000.0 / NUM_ITERS;

                CMatrix diff_magnus(N * N, complexd(0.0, 0.0));
                matrix_ops::mat_sub(U_magnus, U_exact_local, diff_magnus, N);

                exp6_results << kappa << " | Piecewise Magnus ACC | "
                    << matrix_ops::max_element_diff(U_magnus, U_exact_local, N) << " | "
                    << matrix_ops::max_eigenvalue_modulus_hermitian(diff_magnus, N) << " | "
                    << time_magnus_ms << "\n";
            }
        }
        exp6_results.close();
        std::cout << "Experiment 6 results written to experiment6_results.txt\n";
    }

    // =====================================================================
    // ============= EXPERIMENT 7: RK4 Accuracy vs dt ======================
    // =====================================================================
    {
        std::ofstream exp7_results(utils::results_path("experiment7_rk4_convergence.txt"));
        if (!exp7_results.is_open()) {
            std::cerr << "Error opening experiment7_rk4_convergence.txt" << std::endl;
            return 1;
        }
        exp7_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 7: RK4 Accuracy vs dt...\n";

        exp7_results << "=================================================================\n";
        exp7_results << "EXPERIMENT 7: RK4 Accuracy vs Integration Step (dt)\n";
        exp7_results << "H(t) = H0 + Hmod * cos(W*t), N=" << N << ", T=" << T << "\n";
        exp7_results << "Reference: Piecewise Magnus Solver (macro_dt=1e-3, order=4)\n";
        exp7_results << "-----------------------------------------------------------------\n";
        exp7_results << "dt | Max Element Diff | Steps | Time (ms)\n";
        exp7_results << "-----------------------------------------------------------------\n";

        double macro_dt = 1e-3;
        std::cout << "Computing reference U(T) using piecewise_magnus_solver (Fast)...\n";
        CMatrix U_exact_magnus(N * N);
        
        auto start_exact = std::chrono::high_resolution_clock::now();
        for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
            U_exact_magnus = piecewise_magnus_solver(0.0, T, macro_dt, N, H0_test, Hmod_test, eps0, W, 4);
        }
        auto end_exact = std::chrono::high_resolution_clock::now();
        std::cout << "Done in " << std::chrono::duration_cast<std::chrono::microseconds>(end_exact - start_exact).count() / 1000.0 / NUM_ITERS << " ms (Avg)\n\n";

        double current_dt = 1e-3;
        double prev_error = 1e300; 

        while (current_dt >= 1e-8) {
            int steps = (int)std::round(T / current_dt);
            CMatrix U_rk = utils::eye(N);
            
            auto start = std::chrono::high_resolution_clock::now();
            for (int step = 0; step < steps; ++step) {
                U_rk = runge_kutta_simple::runge_kutta_step(step * current_dt, H0_test, Hmod_test, W, U_rk, current_dt, N);
            }
            auto end = std::chrono::high_resolution_clock::now();
            double time_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

            // Сравниваем результат РК4 с эталоном Магнуса
            double current_error = matrix_ops::max_element_diff(U_rk, U_exact_magnus, N);

            exp7_results << current_dt << " | " << current_error << " | " << steps << " | " << time_ms << "\n";
            std::cout << "dt: " << std::setw(12) << current_dt << " | Error: " << current_error << "\n";

            if (current_error > prev_error && current_error < 1.0) {
                std::cout << "-> Stopping: Accuracy plateau or degradation reached due to floating-point round-off limits.\n";
                break;
            }

            prev_error = current_error;
            current_dt /= 2.0;
        }
        exp7_results.close();
        std::cout << "Experiment 7 results written to experiment7_rk4_convergence.txt\n";
    }

    // =====================================================================
    // ============= EXPERIMENT 8: Magnus macro_dt Self-Convergence ========
    // =====================================================================
    {
        std::ofstream exp8_results(utils::results_path("experiment8_macro_dt_self_conv.txt"));
        if (!exp8_results.is_open()) {
            std::cerr << "Error opening experiment8_macro_dt_self_conv.txt" << std::endl;
            return 1;
        }
        exp8_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 8: Piecewise Magnus Self-Convergence vs macro_dt...\n";

        double inner_dt = 1e-6;          
        double current_macro_dt = 1e-1;  
        double tolerance = 1e-9;         

        CMatrix U_prev = utils::eye(N);  
        bool is_first_iteration = true;
        double prev_error = 1e300;

        exp8_results << "=================================================================\n";
        exp8_results << "EXPERIMENT 8: Piecewise Magnus Self-Convergence vs macro_dt\n";
        exp8_results << "Fixed inner integration step: " << inner_dt << "\n";
        exp8_results << "Convergence tolerance: " << tolerance << "\n";
        exp8_results << "-----------------------------------------------------------------\n";
        exp8_results << "macro_dt | Diff with prev step | Steps | Time (ms)\n";
        exp8_results << "-----------------------------------------------------------------\n";

        while (current_macro_dt >= inner_dt) {
            int steps = (int)std::round(T / current_macro_dt);
            CMatrix U_curr(N * N);

            auto start = std::chrono::high_resolution_clock::now();
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                U_curr = utils::eye(N);
                for (int step = 0; step < steps; ++step) {
                    double t_curr = step * current_macro_dt;
                    double t_next = t_curr + current_macro_dt;
                    vector<CMatrix> step_samples = generate_samples(t_curr, t_next, inner_dt, N, H0_test, Hmod_test, eps0, W);
                    CMatrix Omega_local = magnus_ACC(step_samples, inner_dt, N, 4);
                    CMatrix U_local = matrix_ops::expm_cheb(Omega_local, N, 15);

                    CMatrix temp((size_t)N * N, complexd(0.0, 0.0));
                    matrix_ops::matmul(U_local, U_curr, temp, N);
                    U_curr = temp;
                }
            }
            auto end = std::chrono::high_resolution_clock::now();
            double time_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0 / NUM_ITERS;

            if (!is_first_iteration) {
                double diff = matrix_ops::max_element_diff(U_curr, U_prev, N);

                exp8_results << current_macro_dt << " | " << diff << " | " << steps << " | " << time_ms << "\n";
                std::cout << "macro_dt: " << std::setw(12) << current_macro_dt << " | Diff: " << diff << "\n";

                if (diff < tolerance) {
                    std::cout << "-> Converged! Accuracy tolerance reached.\n";
                    break;
                }
                if (diff > prev_error && diff < 1.0) {
                    std::cout << "-> Stopping: Accuracy plateau reached.\n";
                    break;
                }
                prev_error = diff;
            }
            else {
                exp8_results << current_macro_dt << " | N/A | " << steps << " | " << time_ms << "\n";
                std::cout << "macro_dt: " << std::setw(12) << current_macro_dt << " | Diff: N/A\n";
                is_first_iteration = false;
            }

            U_prev = U_curr;
            current_macro_dt /= 2.0; 
        }
        exp8_results.close();
        std::cout << "Experiment 8 results written to experiment8_macro_dt_self_conv.txt\n";
    }

    // =====================================================================
    // ============= EXPERIMENT 9: Adaptive Inner Integration ==============
    // =====================================================================
    {
        const string exp9_results_path = utils::results_path("experiment9_adaptive_inner.txt");
        std::ofstream exp9_results(exp9_results_path);
        if (!exp9_results.is_open()) {
            std::cerr << "Error opening " << exp9_results_path << "\n";
            return 1;
        }
        exp9_results << std::scientific << std::setprecision(12);
        std::cout << "\nRunning Experiment 9: Adaptive Inner Integration (Segment Refinement)...\n";

        double tolerance = 1e-12;
        int num_segments = 20;   
        double macro_dt = T / num_segments;
        CMatrix U_total = utils::eye(N);

        exp9_results << "=================================================================\n";
        exp9_results << "EXPERIMENT 9: Adaptive Inner Integration\n";
        exp9_results << "Total time T = " << T << ", Segments = " << num_segments << ", macro_dt = " << macro_dt << "\n";
        exp9_results << "Convergence tolerance = " << tolerance << "\n";
        exp9_results << "-----------------------------------------------------------------\n";
        exp9_results << "Segment | t_start | t_end | Converged inner_dt | Halvings | Time (ms)\n";
        exp9_results << "-----------------------------------------------------------------\n";

        auto start_total = std::chrono::high_resolution_clock::now();

        for (int i = 0; i < num_segments; ++i) {
            double t_start = i * macro_dt;
            double t_end = t_start + macro_dt;

            double time_ms_seg = 0.0;
            int final_halving_count = 0;
            double final_inner_dt = 0.0;
            CMatrix final_U_local(N * N);

            std::cout << "Segment " << i + 1 << "/" << num_segments << " [" << t_start << ", " << t_end << "]:\n";

            // Усредняем работу алгоритма спуска по дереву адаптации для точности замеров
            for (int _iter = 0; _iter < NUM_ITERS; ++_iter) {
                double current_inner_dt = macro_dt;
                CMatrix U_local_old = utils::eye(N);
                CMatrix U_local_new = utils::eye(N);

                bool converged = false;
                int halving_count = 0;

                auto start_seg = std::chrono::high_resolution_clock::now();

                while (!converged && halving_count < 25) { 
                    vector<CMatrix> samples = generate_samples(t_start, t_end, current_inner_dt, N, H0_test, Hmod_test, eps0, W);
                    CMatrix Omega = magnus_ACC(samples, current_inner_dt, N, 4);
                    U_local_new = matrix_ops::expm_cheb(Omega, N, 15);

                    if (halving_count > 0) {
                        double diff = matrix_ops::max_element_diff(U_local_new, U_local_old, N);
                        if (diff < tolerance) {
                            converged = true;
                            if (_iter == 0) std::cout << "  -> Converged at inner_dt: " << std::setw(12) << current_inner_dt << " (diff: " << diff << ")\n";
                        }
                    }

                    U_local_old = U_local_new;
                    if (!converged) {
                        current_inner_dt /= 2.0; 
                        halving_count++;
                    }
                }

                auto end_seg = std::chrono::high_resolution_clock::now();
                time_ms_seg += std::chrono::duration_cast<std::chrono::microseconds>(end_seg - start_seg).count() / 1000.0;

                if (_iter == NUM_ITERS - 1) {
                    final_halving_count = halving_count;
                    final_inner_dt = current_inner_dt;
                    final_U_local = U_local_new;
                }
            }
            time_ms_seg /= NUM_ITERS;

            exp9_results << i + 1 << " | " << t_start << " | " << t_end << " | "
                << final_inner_dt << " | " << final_halving_count << " | " << time_ms_seg << "\n";

            CMatrix temp((size_t)N * N, complexd(0.0, 0.0));
            matrix_ops::matmul(final_U_local, U_total, temp, N);
            U_total = temp;
        }

        auto end_total = std::chrono::high_resolution_clock::now();
        double time_ms_total = std::chrono::duration_cast<std::chrono::microseconds>(end_total - start_total).count() / 1000.0;

        exp9_results << "-----------------------------------------------------------------\n";
        exp9_results << "Total time for adaptive Magnus: " << time_ms_total << " ms\n";
        exp9_results.close();

        std::cout << "Experiment 9 finished. Total time: " << time_ms_total << " ms\n";
        std::cout << "Results written to " << exp9_results_path << "\n";
    }

}

#endif

#if 0

#include "AllComputationalMethods.h"
#include "Utils.h"
#include <iostream>
#include <vector>
#include <chrono>

using namespace std;
using namespace matrix_ops;

int main() {
    cout << "=== Starting HPC Roofline Benchmark ===" << endl;

    // Параметры системы
    int N = 2048; // Достаточно большой N, чтобы загрузить кэш и ядра
    double t0 = 0.0;
    double t1 = 0.1;      // Отрезок интегрирования
    double dt = 0.01;    // Шаг (10 сэмплов для ACC/Recursive)
    double eps0 = 0.5;
    double W = 2.0;
    int num_runs = 3;    // Количество прогонов каждого метода

    cout << "Matrix size: " << N << "x" << N << endl;
    cout << "Number of runs per method: " << num_runs << endl;

    // 1. Инициализация (используем функции из Utils)
    CMatrix H0 = utils::generate_hermitian_matrix(N, 1.0);
    CMatrix H_mod = utils::generate_hermitian_matrix(N, 1.0);

    // Подготовка сэмплов для ACC и Recursive
    vector<CMatrix> samples = generate_samples(t0, t1, dt, N, H0, H_mod, eps0, W);

    // =======================================================
    // Тест 1: ACC Magnus (до 6 порядка)
    // =======================================================
    cout << "\nRunning ACC Magnus (Order 6)..." << endl;
    CMatrix Omega_ACC(N * N);
    for (int i = 0; i < num_runs; ++i) {
        Omega_ACC = magnus_ACC(samples, dt, N, 6);
    }

    // =======================================================
    // Тест 2: Formula 3.14 (4 порядок)
    // =======================================================
    cout << "Running Formula 3.14..." << endl;
    CMatrix Omega_314(N * N);
    for (int i = 0; i < num_runs * 10; ++i) { // Крутим больше раз, т.к. она очень быстрая
        Omega_314 = magnus_3_14(t0, t1, t1 - t0, N, H0, H_mod, eps0, W);
    }

    // =======================================================
    // Тест 3: Recursive Magnus (например, 4 порядка)
    // =======================================================
    cout << "Running Recursive Magnus (Order 4)..." << endl;
    CMatrix Omega_Rec(N * N);
    for (int i = 0; i < num_runs; ++i) {
        Omega_Rec = magnus_expansion(t0, t1, dt, N, H0, H_mod, eps0, W, 4);
    }

    // =======================================================
    // Тест 4: Chebyshev Matrix Exponentiation
    // =======================================================
    cout << "Running Chebyshev Expm..." << endl;
    CMatrix U_Cheb(N * N);
    for (int i = 0; i < num_runs * 5; ++i) {
        // Считаем экспоненту от Omega_ACC (M=15 членов ряда)
        U_Cheb = expm_cheb(Omega_ACC, N, 15); 
    }

    cout << "\n=== Benchmark Finished Successfully ===" << endl;
    return 0;
}

#endif

#if 1

#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <string>
#include <functional>
#include <random>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mkl.h>
#include <omp.h>
#include <clocale>

#include "AllComputationalMethods.h"
#include "FlopCounter.h"

using namespace std;
using namespace utils;
using namespace matrix_ops;

namespace {

    // -------------------------------------------------------------------------
    // Глобальные параметры эксперимента (аналитическая модель Раби)
    // H(t) = H0 + cos(W * t) * Hx + sin(W * t) * Hy
    // -------------------------------------------------------------------------
    constexpr int N = 256;             // Четная размерность (128 блоков 2x2)
    constexpr int WARMUP_ITERS = 1;    // Прогревочные прогоны без замеров
    constexpr int NUM_ITERS = 4;       // Замеряемые итерации (берется минимум по времени)
    constexpr double T_MAX = 0.1;      // Отрезок [0, T_MAX] для Части 2 и макс. шаг Части 1
    constexpr double W = 2.0;          // Угловая частота модуляции (W * T_MAX = 0.2 рад)

    // Внутреннее разбиение одного шага [t0, t1] для Classic / Recursive
    // 12 подынтервалов Симпсона 1/3 -> квадратурная ошибка (~2.6e-10 при dt=0.1)
    // гарантированно ниже ошибки ряда Магнуса даже на 6-м порядке
    constexpr int INNER_SUB_DEFAULT = 12;

    // Часть 1: 10 шагов с размахом 32x (dt от 0.1 до 0.003125)
    const vector<int> STEP_COUNTS = { 1, 2, 3, 4, 5, 8, 10, 16, 20, 32 };

    // Часть 2 (Вариант А): степени двойки для устранения пилы scaling-and-squaring
    // и плотная сетка порядков Чебышева в реальной рабочей зоне (alpha <= 1.0)
    const vector<int> STEP_COUNTS_PART2 = { 1, 2, 4, 8, 16, 32 };
    const vector<int> CHEB_ORDERS_PART2 = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14 };

    // -------------------------------------------------------------------------
    // Описание 2x2 блока вращающейся модели Раби и плотной задачи
    // -------------------------------------------------------------------------
    struct RabiBlock {
        double E = 0.0;      // Средний сдвиг энергии блока
        double omega0 = 0.0; // Расщепление уровней (H0_k = E*I + 0.5*omega0*sigma_z)
        double g = 0.0;      // Амплитуда связи (Hx_k = g*sigma_x, Hy_k = g*sigma_y)
    };

    struct Block2x2 {
        complexd a00, a01, a10, a11;
    };

    struct BenchmarkProblem {
        string name;
        vector<RabiBlock> blocks;
        CMatrix Q;                  // Унитарная матрица базиса (Q^* Q = I)
        CMatrix Qh;                 // Q^*
        CMatrix H0;
        CMatrix Hx;
        CMatrix Hy;
        vector<CMatrix> Omega_refs; // Точные аналитические Omega_exact(0, dt) для Части 1
        CMatrix U_exact_max;        // Точный аналитический пропагатор U_exact(T_MAX) для [SANITY CHECK] и Части 2
    };

    double max_element_abs(const CMatrix& mat) {
        double max_val = 0.0;
        for (const auto& v : mat) {
            const double a = std::abs(v);
            if (a > max_val) max_val = a;
        }
        return max_val;
    }

    // Точные целочисленные границы шага s in [0, num_steps - 1] на [0, T_MAX]
    inline void step_bounds(int step_idx, int num_steps, double& t0, double& t1) {
        t0 = (step_idx == 0)
           ? 0.0
           : T_MAX * (static_cast<double>(step_idx) / static_cast<double>(num_steps));
        t1 = (step_idx + 1 == num_steps)
           ? T_MAX
           : T_MAX * (static_cast<double>(step_idx + 1) / static_cast<double>(num_steps));
    }

    // Вычисляет параметры scaling-and-squaring (s, alpha) точно так же, как ChebyshevExpm.cpp
    void inspect_cheb_scaling(const CMatrix& Omega, int dim, int& out_s, double& out_alpha) {
        const double norm = matrix_ops::mat_one_norm(Omega, dim);
        if (norm < 1e-14) {
            out_s = 0;
            out_alpha = 0.0;
            return;
        }
        int s = 0;
        double scaled = norm;
        while (scaled > 1.0) {
            scaled *= 0.5;
            ++s;
        }
        out_s = s;
        out_alpha = scaled;
    }

    // Случайная унитарная матрица Q (двухпроходный модифицированный Грама-Шмидт -> ||Q^*Q - I|| ~ 1e-15)
    CMatrix generate_unitary_mgs2(int dim, uint32_t seed) {
        mt19937 gen(seed);
        uniform_real_distribution<double> dist(-1.0, 1.0);

        CMatrix Q(static_cast<size_t>(dim) * dim, complexd(0.0, 0.0));
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                Q[idx(i, j, dim)] = complexd(dist(gen), dist(gen));
            }
        }

        for (int j = 0; j < dim; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < j; ++i) {
                    complexd dot(0.0, 0.0);
                    for (int r = 0; r < dim; ++r) {
                        dot += std::conj(Q[idx(r, i, dim)]) * Q[idx(r, j, dim)];
                    }
                    for (int r = 0; r < dim; ++r) {
                        Q[idx(r, j, dim)] -= dot * Q[idx(r, i, dim)];
                    }
                }
            }
            double norm2 = 0.0;
            for (int r = 0; r < dim; ++r) {
                norm2 += std::norm(Q[idx(r, j, dim)]);
            }
            const double inv_norm = 1.0 / std::sqrt(norm2);
            for (int r = 0; r < dim; ++r) {
                Q[idx(r, j, dim)] *= inv_norm;
            }
        }
        return Q;
    }

    // Быстрое вычисление Q * (direct_sum of 2x2 blocks) * Q^* за O(N^2) + 1 zgemm
    CMatrix lift_blocks_to_dense(const CMatrix& Q, const CMatrix& Qh, const vector<Block2x2>& blocks, int dim) {
        const size_t elems = static_cast<size_t>(dim) * dim;
        CMatrix QB(elems, complexd(0.0, 0.0));
        const int num_blocks = dim / 2;

        for (int r = 0; r < dim; ++r) {
            for (int b = 0; b < num_blocks; ++b) {
                const int c0 = 2 * b;
                const int c1 = c0 + 1;
                const complexd q0 = Q[idx(r, c0, dim)];
                const complexd q1 = Q[idx(r, c1, dim)];
                const auto& blk = blocks[b];
                QB[idx(r, c0, dim)] = q0 * blk.a00 + q1 * blk.a10;
                QB[idx(r, c1, dim)] = q0 * blk.a01 + q1 * blk.a11;
            }
        }

        CMatrix out(elems, complexd(0.0, 0.0));
        matrix_ops::matmul(QB, Qh, out, dim);
        return out;
    }

    // Точный аналитический блок U_k(t) и главный матричный логарифм Omega_k(0, t)
    void eval_rabi_block_exact(const RabiBlock& blk, double t, Block2x2& out_U, Block2x2& out_Omega) {
        const double delta = blk.omega0 - W;
        const double omega_R = std::hypot(delta, 2.0 * blk.g);

        const double alpha = 0.5 * W * t;
        const double beta = 0.5 * omega_R * t;
        const double cos_b = std::cos(beta);
        const double sin_b = std::sin(beta);

        const complexd e_minus_ia(std::cos(alpha), -std::sin(alpha));
        const complexd e_plus_ia(std::cos(alpha), std::sin(alpha));

        const double dz = (omega_R > 0.0) ? (delta / omega_R) : 0.0;
        const double dx = (omega_R > 0.0) ? (2.0 * blk.g / omega_R) : 0.0;

        // Унитарная бесследовая часть V_k(t) in SU(2)
        const complexd v00 = e_minus_ia * complexd(cos_b, -dz * sin_b);
        const complexd v01 = e_minus_ia * complexd(0.0, -dx * sin_b);
        const complexd v10 = e_plus_ia  * complexd(0.0, -dx * sin_b);
        const complexd v11 = e_plus_ia  * complexd(cos_b, +dz * sin_b);

        // Полный пропагатор U_k(t) = exp(-i * E * t) * V_k(t)
        const complexd scalar_phase(std::cos(blk.E * t), -std::sin(blk.E * t));
        out_U.a00 = scalar_phase * v00;
        out_U.a01 = scalar_phase * v01;
        out_U.a10 = scalar_phase * v10;
        out_U.a11 = scalar_phase * v11;

        // Точный логарифм Omega_k(0, t) = -i*E*t*I + (theta / sin(theta)) * (V_k - cos(theta)*I)
        const double cos_theta = v00.real();
        const double sin_theta = std::hypot(v00.imag(), std::abs(v01));
        const double theta = std::atan2(sin_theta, cos_theta);

        double factor = 1.0;
        if (theta < 1e-7) {
            const double t2 = theta * theta;
            factor = 1.0 + t2 / 6.0 + (7.0 / 360.0) * t2 * t2;
        } else {
            factor = theta / sin_theta;
        }

        out_Omega.a00 = complexd(0.0, -blk.E * t + factor * v00.imag());
        out_Omega.a01 = factor * v01;
        out_Omega.a10 = factor * v10;
        out_Omega.a11 = complexd(0.0, -blk.E * t + factor * v11.imag());
    }

    BenchmarkProblem build_rabi_problem(const string& name, const vector<RabiBlock>& blocks, uint32_t seed) {
        BenchmarkProblem prob;
        prob.name = name;
        prob.blocks = blocks;
        prob.Q = generate_unitary_mgs2(N, seed);
        prob.Qh = matrix_ops::dagger(prob.Q, N);

        const int num_blocks = N / 2;
        vector<Block2x2> bH0(num_blocks), bHx(num_blocks), bHy(num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            const auto& r = blocks[b];
            bH0[b] = { complexd(r.E + 0.5 * r.omega0, 0.0), complexd(0.0, 0.0),
                       complexd(0.0, 0.0), complexd(r.E - 0.5 * r.omega0, 0.0) };
            bHx[b] = { complexd(0.0, 0.0), complexd(r.g, 0.0),
                       complexd(r.g, 0.0), complexd(0.0, 0.0) };
            bHy[b] = { complexd(0.0, 0.0), complexd(0.0, -r.g),
                       complexd(0.0, +r.g), complexd(0.0, 0.0) };
        }

        prob.H0 = lift_blocks_to_dense(prob.Q, prob.Qh, bH0, N);
        prob.Hx = lift_blocks_to_dense(prob.Q, prob.Qh, bHx, N);
        prob.Hy = lift_blocks_to_dense(prob.Q, prob.Qh, bHy, N);

        prob.Omega_refs.resize(STEP_COUNTS.size());
        vector<Block2x2> bU(num_blocks), bOm(num_blocks);

        for (size_t d = 0; d < STEP_COUNTS.size(); ++d) {
            const double dt = T_MAX / static_cast<double>(STEP_COUNTS[d]);
            for (int b = 0; b < num_blocks; ++b) {
                eval_rabi_block_exact(blocks[b], dt, bU[b], bOm[b]);
            }
            prob.Omega_refs[d] = lift_blocks_to_dense(prob.Q, prob.Qh, bOm, N);
            if (d == 0) {
                prob.U_exact_max = lift_blocks_to_dense(prob.Q, prob.Qh, bU, N);
            }
        }

        return prob;
    }

    vector<BenchmarkProblem> build_all_problems() {
        const int num_blocks = N / 2;
        vector<BenchmarkProblem> problems;
        problems.reserve(3);

        // Задача 1: Хорошо обусловленная система (kappa(H0) = 13)
        {
            vector<RabiBlock> blocks(num_blocks);
            for (int b = 0; b < num_blocks; ++b) {
                const double frac = static_cast<double>(b) / static_cast<double>(num_blocks - 1);
                blocks[b].E = 2.0 + 6.0 * frac;       // [2.0, 8.0]
                blocks[b].omega0 = 2.0 + 8.0 * frac;  // [2.0, 10.0] -> E +/- w0/2 in [1.0, 13.0]
                blocks[b].g = 1.5 + 3.0 * frac;       // [1.5, 4.5]
            }
            problems.push_back(build_rabi_problem("1_Rabi_WellCond", blocks, 101));
        }

        // Задача 2: Сильная некоммутативность (максимальные [H0, Hx], [H0, Hy], [Hx, Hy])
        {
            vector<RabiBlock> blocks(num_blocks);
            for (int b = 0; b < num_blocks; ++b) {
                const double frac = static_cast<double>(b) / static_cast<double>(num_blocks - 1);
                blocks[b].E = -2.0 + 4.0 * frac;      // [-2.0, 2.0]
                blocks[b].omega0 = 12.0 + 8.0 * frac; // [12.0, 20.0]
                blocks[b].g = 5.0 + 3.0 * frac;       // [5.0, 8.0] -> max theta(0.1) ~ 1.28 < pi
            }
            problems.push_back(build_rabi_problem("2_Rabi_StrongNonComm", blocks, 202));
        }

        // Задача 3: Жесткая система (разброс собственных значений H0 на 4 порядка, kappa ~ 14300)
        {
            vector<RabiBlock> blocks(num_blocks);
            const double s_min = 2.3e-3;
            const double s_max = 10.0;
            for (int b = 0; b < num_blocks; ++b) {
                const double frac = static_cast<double>(b) / static_cast<double>(num_blocks - 1);
                const double s = s_min * std::pow(s_max / s_min, frac);
                blocks[b].E = 1.5 * s;                // E +/- w0/2 = 0.7*s .. 2.3*s
                blocks[b].omega0 = 1.6 * s;           // макс w0 = 16.0
                blocks[b].g = 0.75 * s;               // макс g = 7.5 -> max theta(0.1) ~ 1.10 < pi
            }
            problems.push_back(build_rabi_problem("3_Rabi_Stiff_Kappa10k", blocks, 303));
        }

        return problems;
    }

    // -------------------------------------------------------------------------
    // Часть 1: Прямое сравнение Omega_calc(0, dt) с аналитическим Omega_exact(0, dt)
    // -------------------------------------------------------------------------
    using StepOmegaFn = function<CMatrix(const BenchmarkProblem&, double t0, double t1)>;

    struct Part1Record {
        string method;
        int order = 0;
        int num_steps = 1;
        double dt = 0.0;
        string problem;
        double local_error = 0.0;     // max |Omega_calc(0, dt) - Omega_exact(0, dt)|
        double error_per_time = 0.0;  // local_error / dt (глобальный порядок p)
        double scaled_error_T = 0.0;  // local_error * K
        double rel_error = 0.0;       // local_error / max |Omega_exact(0, dt)|
        uint64_t step_flops = 0;
        uint64_t est_total_flops = 0;
        double step_time_ms = 0.0;    // Минимальное время по NUM_ITERS прогонам
        bool is_worst = false;

        double gflops_per_sec() const {
            return (step_time_ms > 0.0) ? (static_cast<double>(step_flops) * 1e-6 / step_time_ms) : 0.0;
        }
    };

    void run_part1_config(
        const string& method_name,
        int order,
        size_t dt_idx,
        const vector<BenchmarkProblem>& problems,
        ofstream& csv,
        const StepOmegaFn& omega_step_fn)
    {
        vector<Part1Record> runs;
        runs.reserve(problems.size());

        const int K = STEP_COUNTS[dt_idx];
        const double dt = T_MAX / static_cast<double>(K);
        size_t worst_idx = 0;
        double max_err = -1.0;

        for (size_t i = 0; i < problems.size(); ++i) {
            const auto& prob = problems[i];
            const CMatrix& omega_ref = prob.Omega_refs[dt_idx];

            CMatrix om_calc;
            volatile double sink_real = 0.0;

            // 1. Прогревочный запуск без замеров (прогрев кэшей и буферов MKL + расчет om_calc)
            for (int w = 0; w < WARMUP_ITERS; ++w) {
                om_calc = omega_step_fn(prob, 0.0, dt);
                sink_real += om_calc[0].real();
            }

            // 2. NUM_ITERS замеряемых итераций -> берем минимальный по времени прогон
            double min_time_ms = std::numeric_limits<double>::max();
            uint64_t best_flops = 0;

            for (int iter = 0; iter < NUM_ITERS; ++iter) {
                profiling::FlopScope scope;
                CMatrix om_iter = omega_step_fn(prob, 0.0, dt);
                const double iter_time_ms = scope.elapsed_ms();
                const uint64_t iter_flops = scope.flops();
                sink_real += om_iter[0].real();

                if (iter_time_ms < min_time_ms) {
                    min_time_ms = iter_time_ms;
                    best_flops = iter_flops;
                }
            }
            (void)sink_real;

            const double local_err = matrix_ops::max_element_diff(om_calc, omega_ref, N);
            const double ref_max = max_element_abs(omega_ref);

            Part1Record rec;
            rec.method = method_name;
            rec.order = order;
            rec.num_steps = K;
            rec.dt = dt;
            rec.problem = prob.name;
            rec.local_error = local_err;
            rec.error_per_time = local_err / dt;
            rec.scaled_error_T = local_err * static_cast<double>(K);
            rec.rel_error = (ref_max > 0.0) ? (local_err / ref_max) : 0.0;
            rec.step_flops = best_flops;
            rec.est_total_flops = best_flops * static_cast<uint64_t>(K);
            rec.step_time_ms = min_time_ms;

            if (local_err > max_err) {
                max_err = local_err;
                worst_idx = i;
            }
            runs.push_back(std::move(rec));
        }

        runs[worst_idx].is_worst = true;

        for (const auto& rec : runs) {
            csv << rec.method << ","
                << rec.order << ","
                << rec.num_steps << ","
                << scientific << setprecision(6) << rec.dt << ","
                << rec.problem << ","
                << scientific << setprecision(16) << rec.local_error << ","
                << scientific << setprecision(16) << rec.error_per_time << ","
                << scientific << setprecision(16) << rec.scaled_error_T << ","
                << scientific << setprecision(16) << rec.rel_error << ","
                << rec.step_flops << ","
                << rec.est_total_flops << ","
                << fixed << setprecision(6) << rec.step_time_ms << ","
                << fixed << setprecision(3) << rec.gflops_per_sec() << ","
                << (rec.is_worst ? 1 : 0) << "\n";
        }
        csv.flush();

        const auto& w = runs[worst_idx];
        cout << left << setw(12) << w.method
             << setw(5) << w.order
             << setw(6) << w.num_steps
             << scientific << setprecision(3) << setw(12) << w.dt
             << scientific << setprecision(12) << setw(21) << w.local_error
             << scientific << setprecision(4) << setw(14) << w.rel_error
             << defaultfloat << setw(14) << w.step_flops
             << fixed << setprecision(3) << setw(11) << w.step_time_ms
             << fixed << setprecision(2) << setw(8) << w.gflops_per_sec()
             << w.problem << "\n";
    }

    // -------------------------------------------------------------------------
    // Часть 2 (Вариант А): 2D-сетка (K in 2^p, M) на [0, T_MAX] с раздельным
    // замером Magnus (переиспользование Omegas[0..K-1] по всем M) и Chebyshev+Prop
    // -------------------------------------------------------------------------
    struct Part2Record {
        string method;
        int magnus_order = 0;
        int num_steps = 1;
        double dt = 0.0;
        int cheb_order = 0;
        string problem;
        double global_error = 0.0;      // max |U_final(T_MAX) - U_exact(T_MAX)|
        double unitarity_defect = 0.0;  // max |U_final^* U_final - I|
        int cheb_s = 0;                 // Максимальное число squaring (s) по шагам
        double cheb_alpha = 0.0;        // Средний масштабированный радиус alpha по шагам
        uint64_t omega_flops = 0;       // FLOPs на K шагов Магнуса
        uint64_t cheb_prop_flops = 0;   // FLOPs на K экспонент Чебышева + (K-1) matmul
        uint64_t total_flops = 0;       // omega_flops + cheb_prop_flops
        double omega_time_ms = 0.0;     // Мин. время K шагов Магнуса
        double cheb_prop_time_ms = 0.0; // Мин. время K экспонент Чебышева + (K-1) matmul
        double total_time_ms = 0.0;     // omega_time_ms + cheb_prop_time_ms
        bool is_worst = false;

        double total_gflops_per_sec() const {
            return (total_time_ms > 0.0) ? (static_cast<double>(total_flops) * 1e-6 / total_time_ms) : 0.0;
        }
    };

    CMatrix propagate_from_omegas(const vector<CMatrix>& omegas, int dim, int cheb_order) {
        const int num_steps = static_cast<int>(omegas.size());
        CMatrix U_curr;
        CMatrix U_next;
        if (num_steps > 1) {
            U_next.resize(static_cast<size_t>(dim) * dim, complexd(0.0, 0.0));
        }

        for (int s = 0; s < num_steps; ++s) {
            CMatrix E_s = matrix_ops::expm_cheb(omegas[s], dim, cheb_order);
            if (s == 0) {
                U_curr = std::move(E_s);
            } else {
                // Строго левое умножение: U(t_{s+1}) = exp(Omega_s) * U(t_s)
                matrix_ops::matmul(E_s, U_curr, U_next, dim);
                std::swap(U_curr, U_next);
            }
        }
        return U_curr;
    }

    void run_part2_method_for_K(
        const string& method_name,
        int magnus_order,
        int num_steps,
        const vector<BenchmarkProblem>& problems,
        const CMatrix& eye_N,
        ofstream& csv,
        const StepOmegaFn& omega_step_fn)
    {
        const size_t n_probs = problems.size();
        const double dt = T_MAX / static_cast<double>(num_steps);

        // ---------------------------------------------------------------------
        // Фаза А: один раз для (method, K) строим и замеряем Omegas[0..K-1]
        // ---------------------------------------------------------------------
        vector<vector<CMatrix>> all_omegas(n_probs);
        vector<uint64_t> omega_flops(n_probs, 0);
        vector<double> omega_time_ms(n_probs, 0.0);
        vector<int> cheb_s_max(n_probs, 0);
        vector<double> cheb_alpha_avg(n_probs, 0.0);

        volatile double sink_real = 0.0;

        for (size_t i = 0; i < n_probs; ++i) {
            const auto& prob = problems[i];
            all_omegas[i].resize(static_cast<size_t>(num_steps));

            // 1. Прогрев и сохранение готовых Omegas[0..K-1]
            for (int w = 0; w < WARMUP_ITERS; ++w) {
                for (int s = 0; s < num_steps; ++s) {
                    double t0 = 0.0, t1 = 0.0;
                    step_bounds(s, num_steps, t0, t1);
                    all_omegas[i][s] = omega_step_fn(prob, t0, t1);
                    sink_real += all_omegas[i][s][0].real();
                }
            }

            // Диагностика scaling-and-squaring (вне FlopScope)
            int max_s = 0;
            double sum_alpha = 0.0;
            for (int s = 0; s < num_steps; ++s) {
                int step_s = 0;
                double step_alpha = 0.0;
                inspect_cheb_scaling(all_omegas[i][s], N, step_s, step_alpha);
                if (step_s > max_s) max_s = step_s;
                sum_alpha += step_alpha;
            }
            cheb_s_max[i] = max_s;
            cheb_alpha_avg[i] = sum_alpha / static_cast<double>(num_steps);

            // 2. NUM_ITERS замеров чистой генерации K матриц Omega -> минимум по времени
            double min_om_ms = std::numeric_limits<double>::max();
            uint64_t best_om_flops = 0;

            for (int iter = 0; iter < NUM_ITERS; ++iter) {
                profiling::FlopScope scope;
                for (int s = 0; s < num_steps; ++s) {
                    double t0 = 0.0, t1 = 0.0;
                    step_bounds(s, num_steps, t0, t1);
                    CMatrix om_iter = omega_step_fn(prob, t0, t1);
                    sink_real += om_iter[0].real();
                }
                const double iter_ms = scope.elapsed_ms();
                const uint64_t iter_flops = scope.flops();

                if (iter_ms < min_om_ms) {
                    min_om_ms = iter_ms;
                    best_om_flops = iter_flops;
                }
            }

            omega_time_ms[i] = min_om_ms;
            omega_flops[i] = best_om_flops;
        }

        // ---------------------------------------------------------------------
        // Фаза Б: прогон по всем порядкам Чебышева M с переиспользованием Omegas
        // ---------------------------------------------------------------------
        for (int M : CHEB_ORDERS_PART2) {
            vector<Part2Record> runs;
            runs.reserve(n_probs);

            size_t worst_idx = 0;
            double max_err = -1.0;

            for (size_t i = 0; i < n_probs; ++i) {
                const auto& prob = problems[i];
                const auto& omegas = all_omegas[i];

                // 1. Прогрев и получение U_final для оценки точности/унитарности
                CMatrix U_final;
                for (int w = 0; w < WARMUP_ITERS; ++w) {
                    U_final = propagate_from_omegas(omegas, N, M);
                    sink_real += U_final[0].real();
                }

                // 2. NUM_ITERS замеров (K экспонент Чебышева + K-1 умножений) -> минимум по времени
                double min_cheb_ms = std::numeric_limits<double>::max();
                uint64_t best_cheb_flops = 0;

                for (int iter = 0; iter < NUM_ITERS; ++iter) {
                    profiling::FlopScope scope;
                    CMatrix U_iter = propagate_from_omegas(omegas, N, M);
                    const double iter_ms = scope.elapsed_ms();
                    const uint64_t iter_flops = scope.flops();
                    sink_real += U_iter[0].real();

                    if (iter_ms < min_cheb_ms) {
                        min_cheb_ms = iter_ms;
                        best_cheb_flops = iter_flops;
                    }
                }

                // 3. Глобальная ошибка и дефект унитарности (вне FlopScope)
                const double global_err = matrix_ops::max_element_diff(U_final, prob.U_exact_max, N);
                CMatrix Uh = matrix_ops::dagger(U_final, N);
                CMatrix UhU(static_cast<size_t>(N) * N, complexd(0.0, 0.0));
                matrix_ops::matmul(Uh, U_final, UhU, N);
                const double unit_defect = matrix_ops::max_element_diff(UhU, eye_N, N);

                Part2Record rec;
                rec.method = method_name;
                rec.magnus_order = magnus_order;
                rec.num_steps = num_steps;
                rec.dt = dt;
                rec.cheb_order = M;
                rec.problem = prob.name;
                rec.global_error = global_err;
                rec.unitarity_defect = unit_defect;
                rec.cheb_s = cheb_s_max[i];
                rec.cheb_alpha = cheb_alpha_avg[i];
                rec.omega_flops = omega_flops[i];
                rec.cheb_prop_flops = best_cheb_flops;
                rec.total_flops = omega_flops[i] + best_cheb_flops;
                rec.omega_time_ms = omega_time_ms[i];
                rec.cheb_prop_time_ms = min_cheb_ms;
                rec.total_time_ms = omega_time_ms[i] + min_cheb_ms;

                if (global_err > max_err) {
                    max_err = global_err;
                    worst_idx = i;
                }
                runs.push_back(std::move(rec));
            }

            runs[worst_idx].is_worst = true;

            for (const auto& rec : runs) {
                csv << rec.method << ","
                    << rec.magnus_order << ","
                    << rec.num_steps << ","
                    << scientific << setprecision(6) << rec.dt << ","
                    << rec.cheb_order << ","
                    << rec.problem << ","
                    << scientific << setprecision(16) << rec.global_error << ","
                    << scientific << setprecision(16) << rec.unitarity_defect << ","
                    << rec.cheb_s << ","
                    << fixed << setprecision(6) << rec.cheb_alpha << ","
                    << rec.omega_flops << ","
                    << rec.cheb_prop_flops << ","
                    << rec.total_flops << ","
                    << fixed << setprecision(6) << rec.omega_time_ms << ","
                    << fixed << setprecision(6) << rec.cheb_prop_time_ms << ","
                    << fixed << setprecision(6) << rec.total_time_ms << ","
                    << fixed << setprecision(3) << rec.total_gflops_per_sec() << ","
                    << (rec.is_worst ? 1 : 0) << "\n";
            }
            csv.flush();

            const auto& w = runs[worst_idx];
            cout << left << setw(21) << w.method
                 << setw(5) << w.num_steps
                 << scientific << setprecision(3) << setw(11) << w.dt
                 << setw(4) << w.cheb_order
                 << setw(3) << w.cheb_s
                 << fixed << setprecision(3) << setw(7) << w.cheb_alpha
                 << scientific << setprecision(10) << setw(19) << w.global_error
                 << defaultfloat << setw(15) << w.total_flops
                 << fixed << setprecision(2) << setw(11) << w.total_time_ms
                 << w.problem << "\n";
        }

        (void)sink_real;
    }

} // namespace

int main(int argc, char* argv[]) {
    std::setlocale(LC_ALL, "Russian");

    bool run_part1 = true;
    bool run_part2 = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--part1-only") == 0) {
            run_part1 = true;
            run_part2 = false;
        } else if (std::strcmp(argv[i], "--part2-only") == 0) {
            run_part1 = false;
            run_part2 = true;
        }
    }

    mkl_set_dynamic(0);
    omp_set_dynamic(0);

    cout << "================================================================================================================================\n";
    cout << " EXPERIMENT: Analytic Rabi Model — Part 1 Direct Omega(0, dt) & Part 2 (dt x M) on [0, "
         << fixed << setprecision(3) << T_MAX << "]\n";
    cout << " H(t) = H0 + cos(W*t)*Hx + sin(W*t)*Hy, W = " << fixed << setprecision(2) << W
         << " (N = " << N << ", WARMUP = " << WARMUP_ITERS
         << ", ITERS = " << NUM_ITERS << " [min time])\n";
    cout << "================================================================================================================================\n";

    // 1. Генерация 3 аналитических задач Раби и эталонов Omega_exact(0, dt), U_exact(T_MAX)
    vector<BenchmarkProblem> problems = build_all_problems();

    // Строго 1 поток для честного замера FLOPs в PAPI
    mkl_set_num_threads(1);
    omp_set_num_threads(1);

    auto make_classic_fn = [](int k) -> StepOmegaFn {
        return [k](const BenchmarkProblem& p, double t0, double t1) {
            auto samples = generate_rabi_samples(t0, t1, INNER_SUB_DEFAULT, N, p.H0, p.Hx, p.Hy, W);
            return magnus_classic_from_samples(samples, t0, t1, N, k);
        };
    };

    auto make_acc_fn = [](int k) -> StepOmegaFn {
        return [k](const BenchmarkProblem& p, double t0, double t1) {
            const int sub_intervals = (k >= 6) ? 6 : 2;
            auto samples = generate_rabi_samples(t0, t1, sub_intervals, N, p.H0, p.Hx, p.Hy, W);
            const double actual_sub_dt = (t1 - t0) / static_cast<double>(sub_intervals);
            return magnus_ACC(samples, actual_sub_dt, N, k);
        };
    };

    auto make_recursive_fn = [](int k) -> StepOmegaFn {
        return [k](const BenchmarkProblem& p, double t0, double t1) {
            auto samples = generate_rabi_samples(t0, t1, INNER_SUB_DEFAULT, N, p.H0, p.Hx, p.Hy, W);
            return magnus_expansion_from_samples(samples, t0, t1, N, k);
        };
    };

    // 2. Самопроверка аналитического эталона
    const CMatrix eye_N = utils::eye(N);
    auto acc6_fn = make_acc_fn(6);
    constexpr int CHECK_STEPS = 16;

    cout << "\n[SANITY CHECK] Analytic reference verification at T_MAX = " << fixed << setprecision(3) << T_MAX << ":\n";
    for (const auto& p : problems) {
        CMatrix QhQ(static_cast<size_t>(N) * N, complexd(0.0, 0.0));
        matrix_ops::matmul(p.Qh, p.Q, QhQ, N);
        const double q_err = matrix_ops::max_element_diff(QhQ, eye_N, N);

        CMatrix exp_om = matrix_ops::expm_pade_eigen(p.Omega_refs[0], N);
        const double log_err = matrix_ops::max_element_diff(exp_om, p.U_exact_max, N);

        CMatrix U_num = utils::eye(N);
        CMatrix U_tmp(static_cast<size_t>(N) * N, complexd(0.0, 0.0));
        for (int s = 0; s < CHECK_STEPS; ++s) {
            double t0 = 0.0, t1 = 0.0;
            step_bounds(s, CHECK_STEPS, t0, t1);
            CMatrix Om = acc6_fn(p, t0, t1);
            CMatrix E_s = matrix_ops::expm_cheb(Om, N, 32);
            if (s == 0) {
                U_num = std::move(E_s);
            } else {
                matrix_ops::matmul(E_s, U_num, U_tmp, N);
                std::swap(U_num, U_tmp);
            }
        }
        const double ode_err = matrix_ops::max_element_diff(U_num, p.U_exact_max, N);

        int s0 = 0;
        double a0 = 0.0;
        inspect_cheb_scaling(p.Omega_refs[0], N, s0, a0);

        cout << "  " << left << setw(22) << p.name
             << " |Q*Q-I|=" << scientific << setprecision(2) << setw(9) << q_err
             << " |exp(Om)-U|=" << scientific << setprecision(2) << setw(9) << log_err
             << " |ACC6x16-U|=" << scientific << setprecision(2) << setw(9) << ode_err
             << " Cheb(K=1): s=" << s0 << ", alpha=" << fixed << setprecision(3) << a0 << "\n";
    }

    // -------------------------------------------------------------------------
    // 3. ЧАСТЬ 1: Прогон всех методов Магнуса по сетке dt (один шаг [0, dt])
    // -------------------------------------------------------------------------
    const string part1_csv_path = utils::results_path("experiment_part1_omega_dt_rabi.csv");
    if (run_part1) {
        ofstream part1_csv(part1_csv_path);
        part1_csv << "Method,Order,NumSteps,dt,Problem,LocalError,ErrorPerTime,ScaledErrorT,RelError,"
                  << "SingleStepFLOPs,EstTotalFLOPs,SingleStepTime_ms,GFLOPS_s,Is_Worst\n";

        cout << "\n================================================================================================================================\n";
        cout << " PART 1: Direct Omega(0, dt) Accuracy & Cost vs EXACT Analytic Reference (Console shows WORST-CASE only)\n";
        cout << "================================================================================================================================\n";
        cout << left << setw(12) << "Method"
             << setw(5) << "Ord"
             << setw(6) << "K"
             << setw(12) << "dt"
             << setw(21) << "Worst LocalError"
             << setw(14) << "RelError"
             << setw(14) << "FLOPs(1step)"
             << setw(11) << "MinTime(ms)"
             << setw(8) << "GFLOP/s"
             << "Worst Matrix\n";
        cout << "--------------------------------------------------------------------------------------------------------------------------------\n";

        for (int k : {1, 2, 3}) {
            auto fn = make_classic_fn(k);
            for (size_t d = 0; d < STEP_COUNTS.size(); ++d) {
                run_part1_config("Classic", k, d, problems, part1_csv, fn);
            }
        }

        for (int k : {1, 4, 6}) {
            auto fn = make_acc_fn(k);
            for (size_t d = 0; d < STEP_COUNTS.size(); ++d) {
                run_part1_config("ACC", k, d, problems, part1_csv, fn);
            }
        }

        for (int k : {1, 2, 3, 4, 5, 6}) {
            auto fn = make_recursive_fn(k);
            for (size_t d = 0; d < STEP_COUNTS.size(); ++d) {
                run_part1_config("Recursive", k, d, problems, part1_csv, fn);
            }
        }

        part1_csv.close();
    }

    // -------------------------------------------------------------------------
    // 4. ЧАСТЬ 2 (Вариант А): Полная эволюция [0, T_MAX] по 2D-сетке (K, M)
    // -------------------------------------------------------------------------
    const string part2_csv_path = utils::results_path("experiment_part2_step_dt_cheb_rabi.csv");
    if (run_part2) {
        ofstream part2_csv(part2_csv_path);
        part2_csv << "Method,MagnusOrder,NumSteps,dt,ChebOrder,Problem,"
                  << "GlobalError,UnitarityDefect,ChebS,ChebAlpha,"
                  << "OmegaFLOPs,ChebPropFLOPs,TotalFLOPs,"
                  << "OmegaTime_ms,ChebPropTime_ms,TotalTime_ms,TotalGFLOPS_s,Is_Worst\n";

        cout << "\n================================================================================================================================\n";
        cout << " PART 2 (Variant A): Full Propagation U(T_MAX) vs (dt=T_MAX/2^p, M) — Separate Magnus/Cheb Profiling (WORST-CASE)\n";
        cout << "================================================================================================================================\n";
        cout << left << setw(21) << "Method"
             << setw(5) << "K"
             << setw(11) << "dt"
             << setw(4) << "M"
             << setw(3) << "s"
             << setw(7) << "alpha"
             << setw(19) << "Worst GlobalError"
             << setw(15) << "Total FLOPs"
             << setw(11) << "Time (ms)"
             << "Worst Matrix\n";
        cout << "--------------------------------------------------------------------------------------------------------------------------------\n";

        struct Part2MethodSpec {
            string name;
            int magnus_order;
            StepOmegaFn omega_fn;
        };

        vector<Part2MethodSpec> part2_methods = {
            { "ACC4+Chebyshev",       4, make_acc_fn(4) },
            { "ACC6+Chebyshev",       6, make_acc_fn(6) },
            { "Recursive4+Chebyshev", 4, make_recursive_fn(4) }
        };

        for (const auto& spec : part2_methods) {
            for (int K : STEP_COUNTS_PART2) {
                run_part2_method_for_K(spec.name, spec.magnus_order, K, problems, eye_N, part2_csv, spec.omega_fn);
            }
        }

        part2_csv.close();
    }

    cout << "\n================================================================================================================================\n";
    cout << "DONE. Datasets saved for Excel analysis:\n";
    if (run_part1) cout << "  Part 1: " << part1_csv_path << "\n";
    if (run_part2) cout << "  Part 2: " << part2_csv_path << "\n";
    cout << "================================================================================================================================\n";

    return 0;
}

#endif