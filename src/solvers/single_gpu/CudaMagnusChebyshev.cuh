#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuComplex.h>
#include <device_launch_parameters.h>

#include "MatrixOperations.h"

#define CHECK_CUDA(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA Error: ") + cudaGetErrorString(err_) + \
            " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t status_ = (call); \
    if (status_ != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS Error: code ") + std::to_string(static_cast<int>(status_)) + \
            " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
    } \
} while (0)

using complexd = std::complex<double>;
using CMatrix = std::vector<complexd>;

namespace cuda_optimized {

    inline double bessel_j_host(int k, double x) {
#if defined(_WIN32)
        if (k == 0) return _j0(x);
        if (k == 1) return _j1(x);
        return _jn(k, x);
#else
        if (k == 0) return j0(x);
        if (k == 1) return j1(x);
        return jn(k, x);
#endif
    }

    // === СТРУКТУРЫ ===

    struct StepCoeffs {
        double c_A0, c_A1, c_C1, c_C2, c_C3, c_C4, c_C56, c_C7;
    };

    // Параметры одного блока схемы Патерсона-Стокмейера (передаются по значению без cudaMemcpy)
    struct PolyBlockCoeffs {
        cuDoubleComplex c[7];        // c[0]*I + c[1]*P1 + ... + c[deg]*P_deg
        const cuDoubleComplex* P[7]; // P[1]..P[deg]
        int deg;
    };

    // === CUDA ЯДРА ===

    __global__ void scale_matrix_kernel(
        const cuDoubleComplex* src, cuDoubleComplex* dst, cuDoubleComplex alpha, int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            dst[idx] = cuCmul(src[idx], alpha);
        }
    }

    __global__ void set_identity_kernel(cuDoubleComplex* M, int N) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int size = N * N;
        if (idx < size) {
            int row = idx / N;
            int col = idx % N;
            M[idx] = make_cuDoubleComplex((row == col) ? 1.0 : 0.0, 0.0);
        }
    }

    __global__ void column_abs_sums_kernel(
        const cuDoubleComplex* M, double* col_sums, int N)
    {
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (col < N) {
            double sum = 0.0;
            for (int row = 0; row < N; ++row) {
                sum += cuCabs(M[row * N + col]);
            }
            col_sums[col] = sum;
        }
    }

    // Слитая сборка X = i * scale_factor * Omega для Level 1 (учитывает порядок 2 / 4 / 6)
    __global__ void fused_omega_to_X_kernel(
        const cuDoubleComplex* A0,
        const cuDoubleComplex* A1,
        const cuDoubleComplex* C1,
        const cuDoubleComplex* C2,
        const cuDoubleComplex* C3,
        const cuDoubleComplex* C4,
        const cuDoubleComplex* C56,
        const cuDoubleComplex* C7,
        double c_A0, double c_A1, double c_C1, double c_C2,
        double c_C3, double c_C4, double c_C56, double c_C7,
        double scale_factor,
        int order,
        cuDoubleComplex* X,
        int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= size) return;

        cuDoubleComplex a0 = A0[idx];
        cuDoubleComplex a1 = A1[idx];
        double re = c_A0 * cuCreal(a0) + c_A1 * cuCreal(a1);
        double im = c_A0 * cuCimag(a0) + c_A1 * cuCimag(a1);

        if (order >= 4) {
            cuDoubleComplex c1 = C1[idx];
            re += c_C1 * cuCreal(c1);
            im += c_C1 * cuCimag(c1);
        }
        if (order >= 6) {
            cuDoubleComplex c2 = C2[idx];
            cuDoubleComplex c3 = C3[idx];
            cuDoubleComplex c4 = C4[idx];
            cuDoubleComplex c56 = C56[idx];
            cuDoubleComplex c7 = C7[idx];

            re += c_C2 * cuCreal(c2) + c_C3 * cuCreal(c3)
                + c_C4 * cuCreal(c4) + c_C56 * cuCreal(c56) + c_C7 * cuCreal(c7);
            im += c_C2 * cuCimag(c2) + c_C3 * cuCimag(c3)
                + c_C4 * cuCimag(c4) + c_C56 * cuCimag(c56) + c_C7 * cuCimag(c7);
        }

        // X = i * Omega * scale_factor = (-im + i * re) * scale_factor
        X[idx] = make_cuDoubleComplex(-im * scale_factor, re * scale_factor);
    }

    // Поворот произвольной Omega в X = i * scale_factor * Omega (для Level 0, 2, 3)
    __global__ void omega_to_X_kernel(
        const cuDoubleComplex* Omega,
        double scale_factor,
        cuDoubleComplex* X,
        int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            cuDoubleComplex om = Omega[idx];
            X[idx] = make_cuDoubleComplex(-cuCimag(om) * scale_factor, cuCreal(om) * scale_factor);
        }
    }

    // Вычисление блока Патерсона-Стокмейера:
    // out = (add_base ? add_base : 0) + c[0]*I + sum_{m=1..deg} c[m] * P[m]
    __global__ void poly_block_eval_kernel(
        PolyBlockCoeffs blk,
        const cuDoubleComplex* add_base,
        cuDoubleComplex* out,
        int N)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int size = N * N;
        if (idx >= size) return;

        cuDoubleComplex acc = add_base ? add_base[idx] : make_cuDoubleComplex(0.0, 0.0);
        int row = idx / N;
        int col = idx % N;
        if (row == col) {
            acc = cuCadd(acc, blk.c[0]);
        }
        for (int m = 1; m <= blk.deg; ++m) {
            acc = cuCadd(acc, cuCmul(blk.c[m], blk.P[m][idx]));
        }
        out[idx] = acc;
    }

    __global__ void lincomb2_kernel(
        const cuDoubleComplex* A, double ca,
        const cuDoubleComplex* B, double cb,
        cuDoubleComplex* out, int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            cuDoubleComplex a = A[idx];
            cuDoubleComplex b = B[idx];
            out[idx] = make_cuDoubleComplex(
                ca * cuCreal(a) + cb * cuCreal(b),
                ca * cuCimag(a) + cb * cuCimag(b)
            );
        }
    }

    __global__ void lincomb3_kernel(
        const cuDoubleComplex* A, double ca,
        const cuDoubleComplex* B, double cb,
        const cuDoubleComplex* C, double cc,
        cuDoubleComplex* out, int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            cuDoubleComplex a = A[idx];
            cuDoubleComplex b = B[idx];
            cuDoubleComplex c = C[idx];
            out[idx] = make_cuDoubleComplex(
                ca * cuCreal(a) + cb * cuCreal(b) + cc * cuCreal(c),
                ca * cuCimag(a) + cb * cuCimag(b) + cc * cuCimag(c)
            );
        }
    }

    __global__ void axpy2_inplace_kernel(
        cuDoubleComplex* Y,
        const cuDoubleComplex* A, double ca,
        const cuDoubleComplex* B, double cb,
        int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            cuDoubleComplex y = Y[idx];
            cuDoubleComplex a = A[idx];
            cuDoubleComplex b = B[idx];
            Y[idx] = make_cuDoubleComplex(
                cuCreal(y) + ca * cuCreal(a) + cb * cuCreal(b),
                cuCimag(y) + ca * cuCimag(a) + cb * cuCimag(b)
            );
        }
    }

    // Level 2: сборка моментов alpha1, alpha2, alpha3 напрямую из стопки H_ops (K+1, N, N)
    __global__ void multichannel_gl_alphas_kernel(
        const cuDoubleComplex* d_H_ops,
        int num_channels,
        const double* d_f_step,
        double h,
        double inv_hbar,
        int order,
        cuDoubleComplex* d_alpha1,
        cuDoubleComplex* d_alpha2,
        cuDoubleComplex* d_alpha3,
        int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= size) return;

        const double s15 = 3.87298334620741688518;
        const size_t stride = static_cast<size_t>(size);

        cuDoubleComplex h0 = d_H_ops[idx];
        const double w0 = -h * inv_hbar;
        double a1_re = -w0 * cuCimag(h0);
        double a1_im = w0 * cuCreal(h0);

        if (order == 2) {
            for (int k = 0; k < num_channels; ++k) {
                const double fv2 = d_f_step[3 * k + 1];
                const double w1 = -(h * fv2) * inv_hbar;
                if (w1 == 0.0) continue;
                cuDoubleComplex hk = d_H_ops[static_cast<size_t>(k + 1) * stride + idx];
                a1_re += -w1 * cuCimag(hk);
                a1_im += w1 * cuCreal(hk);
            }
            d_alpha1[idx] = make_cuDoubleComplex(a1_re, a1_im);
            return;
        }

        double a2_re = 0.0, a2_im = 0.0;
        double a3_re = 0.0, a3_im = 0.0;

        for (int k = 0; k < num_channels; ++k) {
            const double fv1 = d_f_step[3 * k + 0];
            const double fv2 = d_f_step[3 * k + 1];
            const double fv3 = d_f_step[3 * k + 2];

            const double w1 = -(h * fv2) * inv_hbar;
            const double w2 = -(s15 * h / 3.0) * (fv3 - fv1) * inv_hbar;
            const double w3 = -(10.0 * h / 3.0) * (fv3 - 2.0 * fv2 + fv1) * inv_hbar;
            if (w1 == 0.0 && w2 == 0.0 && w3 == 0.0) continue;

            cuDoubleComplex hk = d_H_ops[static_cast<size_t>(k + 1) * stride + idx];
            const double re = cuCreal(hk);
            const double im = cuCimag(hk);

            a1_re += -w1 * im;  a1_im += w1 * re;
            a2_re += -w2 * im;  a2_im += w2 * re;
            a3_re += -w3 * im;  a3_im += w3 * re;
        }

        d_alpha1[idx] = make_cuDoubleComplex(a1_re, a1_im);
        d_alpha2[idx] = make_cuDoubleComplex(a2_re, a2_im);
        d_alpha3[idx] = make_cuDoubleComplex(a3_re, a3_im);
    }

    // Level 3: сборка моментов alpha1, alpha2, alpha3 из тройки A1, A2, A3
    __global__ void general_gl_alphas_kernel(
        const cuDoubleComplex* d_A1,
        const cuDoubleComplex* d_A2,
        const cuDoubleComplex* d_A3,
        double h,
        int order,
        cuDoubleComplex* d_alpha1,
        cuDoubleComplex* d_alpha2,
        cuDoubleComplex* d_alpha3,
        int size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= size) return;

        cuDoubleComplex a2_in = d_A2[idx];
        d_alpha1[idx] = make_cuDoubleComplex(h * cuCreal(a2_in), h * cuCimag(a2_in));

        if (order > 2) {
            const double s15 = 3.87298334620741688518;
            const double c2 = s15 * h / 3.0;
            const double c3 = 10.0 * h / 3.0;
            cuDoubleComplex a1_in = d_A1[idx];
            cuDoubleComplex a3_in = d_A3[idx];

            d_alpha2[idx] = make_cuDoubleComplex(
                c2 * (cuCreal(a3_in) - cuCreal(a1_in)),
                c2 * (cuCimag(a3_in) - cuCimag(a1_in))
            );
            d_alpha3[idx] = make_cuDoubleComplex(
                c3 * (cuCreal(a3_in) - 2.0 * cuCreal(a2_in) + cuCreal(a1_in)),
                c3 * (cuCimag(a3_in) - 2.0 * cuCimag(a2_in) + cuCimag(a1_in))
            );
        }
    }

    // === ПОСТОЯННЫЙ ПУЛ БУФЕРОВ VRAM И КОНТЕКСТ cuBLAS ===
    // Исключает повторные cublasCreate / cudaMalloc / cudaFree между вызовами и интервалами tlist.
    class GpuWorkspace {
    public:
        static constexpr int MAX_POWERS = 6;
        std::recursive_mutex mtx;
        cublasHandle_t handle = nullptr;

        int cap_N = 0;
        size_t cap_elems = 0;

        cuDoubleComplex* d_Omega = nullptr;
        cuDoubleComplex* d_Res = nullptr;
        cuDoubleComplex* d_Temp = nullptr;
        cuDoubleComplex* d_U_total = nullptr;
        cuDoubleComplex* d_P[MAX_POWERS + 1] = { nullptr }; // d_P[1] = X, d_P[2..6] = X^2..X^6

        // Генераторы Level 1 (переиспользуются как буферы alpha/C/R в Level 2/3)
        cuDoubleComplex* d_A0 = nullptr;
        cuDoubleComplex* d_A1 = nullptr;
        cuDoubleComplex* d_C1 = nullptr;
        cuDoubleComplex* d_C2 = nullptr;
        cuDoubleComplex* d_C3 = nullptr;
        cuDoubleComplex* d_C4 = nullptr;
        cuDoubleComplex* d_C56 = nullptr;
        cuDoubleComplex* d_C7 = nullptr;

        double* d_col_sums = nullptr;
        std::vector<double> h_sums;

        // Расширяемые буферы под H_ops и f_gl для Level 2
        cuDoubleComplex* d_H_ops = nullptr;
        size_t cap_H_ops_bytes = 0;
        double* d_f_gl = nullptr;
        size_t cap_f_gl_bytes = 0;

        static GpuWorkspace& instance() {
            // Создаём один раз на всё время работы процесса (избегаем проблем выгрузки драйвера CUDA на Windows)
            static GpuWorkspace* ws = new GpuWorkspace();
            return *ws;
        }

        void ensure_handle() {
            if (!handle) {
                CHECK_CUBLAS(cublasCreate(&handle));
            }
        }

        void ensure_matrix_buffers(int N) {
            ensure_handle();
            const size_t elems = static_cast<size_t>(N) * N;
            if (N > cap_N) {
                if (d_col_sums) cudaFree(d_col_sums);
                CHECK_CUDA(cudaMalloc(&d_col_sums, static_cast<size_t>(N) * sizeof(double)));
                h_sums.resize(N);
                cap_N = N;
            }
            if (elems <= cap_elems) return;

            auto realloc_buf = [](cuDoubleComplex*& ptr, size_t b) {
                if (ptr) { cudaFree(ptr); ptr = nullptr; }
                CHECK_CUDA(cudaMalloc(&ptr, b));
                };

            const size_t b = elems * sizeof(cuDoubleComplex);
            realloc_buf(d_Omega, b);
            realloc_buf(d_Res, b);
            realloc_buf(d_Temp, b);
            realloc_buf(d_U_total, b);
            for (int m = 1; m <= MAX_POWERS; ++m) {
                realloc_buf(d_P[m], b);
            }
            realloc_buf(d_A0, b);
            realloc_buf(d_A1, b);
            realloc_buf(d_C1, b);
            realloc_buf(d_C2, b);
            realloc_buf(d_C3, b);
            realloc_buf(d_C4, b);
            realloc_buf(d_C56, b);
            realloc_buf(d_C7, b);

            cap_elems = elems;
        }

        void ensure_multichannel_buffers(size_t h_ops_bytes, size_t f_gl_bytes) {
            if (h_ops_bytes > cap_H_ops_bytes) {
                if (d_H_ops) { cudaFree(d_H_ops); d_H_ops = nullptr; }
                CHECK_CUDA(cudaMalloc(&d_H_ops, h_ops_bytes));
                cap_H_ops_bytes = h_ops_bytes;
            }
            if (f_gl_bytes > cap_f_gl_bytes) {
                if (d_f_gl) { cudaFree(d_f_gl); d_f_gl = nullptr; }
                CHECK_CUDA(cudaMalloc(&d_f_gl, f_gl_bytes));
                cap_f_gl_bytes = f_gl_bytes;
            }
        }
    };

    // === ОБЩИЕ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ НА GPU ===

    inline void gpu_matmul(cublasHandle_t handle, int N,
        const cuDoubleComplex* d_A, const cuDoubleComplex* d_B, cuDoubleComplex* d_C)
    {
        cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
        cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
        CHECK_CUBLAS(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N));
    }

    inline void gpu_commutator(cublasHandle_t handle, int N,
        const cuDoubleComplex* d_A, const cuDoubleComplex* d_B, cuDoubleComplex* d_Out)
    {
        cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
        cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex minus_one = make_cuDoubleComplex(-1.0, 0.0);
        CHECK_CUBLAS(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, d_B, N, d_A, N, &zero, d_Out, N));
        CHECK_CUBLAS(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &minus_one, d_A, N, d_B, N, &one, d_Out, N));
    }

    inline double compute_gpu_one_norm(GpuWorkspace& ws, int N, const cuDoubleComplex* d_M) {
        const int threads = 256;
        const int blocks = (N + threads - 1) / threads;
        column_abs_sums_kernel << <blocks, threads >> > (d_M, ws.d_col_sums, N);
        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaMemcpy(ws.h_sums.data(), ws.d_col_sums, static_cast<size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost));
        return *std::max_element(ws.h_sums.begin(), ws.h_sums.begin() + N);
    }

    // Универсальное вычисление exp(Omega) из уже подготовленного X = i*Omega/(2^s*alpha) в ws.d_P[1]
    // методом Чебышева с ранним выходом по Бесселю и схемой Патерсона-Стокмейера -> результат в ws.d_Res.
    inline void expm_cheb_from_X_ps(GpuWorkspace& ws, int N, double alpha, int s, int cheb_degree) {
        const int size = N * N;
        const int threads = 256;
        const int blocks = (size + threads - 1) / threads;
        const int max_M = std::max(1, cheb_degree);

        // 1. Вычисляем коэффициенты Чебышева и находим эффективную степень M_eff (ранний выход)
        // При 0 < alpha <= 1 функции Бесселя J_k(alpha) строго убывают при k >= 1.
        std::vector<complexd> C(max_M + 1, complexd(0.0, 0.0));
        C[0] = complexd(bessel_j_host(0, alpha), 0.0);

        int M_eff = 0;
        for (int k = 1; k <= max_M; ++k) {
            const double Jk = bessel_j_host(k, alpha);
            if (2.0 * std::abs(Jk) < 1e-17) {
                break;
            }
            const int rem = k & 3;
            complexd i_pow_k;
            if (rem == 0) i_pow_k = complexd(1.0, 0.0);
            else if (rem == 1) i_pow_k = complexd(0.0, -1.0);
            else if (rem == 2) i_pow_k = complexd(-1.0, 0.0);
            else i_pow_k = complexd(0.0, 1.0);

            C[k] = complexd(2.0 * Jk, 0.0) * i_pow_k;
            M_eff = k;
        }

        // 2. Переводим сумму C_k * T_k(x) в алгебраически эквивалентный степенной базис sum a_j * x^j.
        // При alpha <= 1 число обусловленности перевода ~ 1 (потеря точности отсутствует).
        std::vector<double> t_prev(M_eff + 1, 0.0);
        std::vector<double> t_curr(M_eff + 1, 0.0);
        std::vector<double> t_next(M_eff + 1, 0.0);
        std::vector<complexd> a(M_eff + 1, complexd(0.0, 0.0));

        t_prev[0] = 1.0;
        a[0] += C[0];
        if (M_eff >= 1) {
            t_curr[1] = 1.0;
            a[1] += C[1];
        }
        for (int k = 2; k <= M_eff; ++k) {
            std::fill(t_next.begin(), t_next.end(), 0.0);
            for (int j = 1; j <= k; ++j) t_next[j] = 2.0 * t_curr[j - 1];
            for (int j = 0; j <= k - 2; ++j) t_next[j] -= t_prev[j];
            for (int j = 0; j <= k; ++j) {
                if (t_next[j] != 0.0) {
                    a[j] += C[k] * t_next[j];
                }
            }
            t_prev.swap(t_curr);
            t_curr.swap(t_next);
        }

        auto to_cu = [](const complexd& z) -> cuDoubleComplex {
            return make_cuDoubleComplex(z.real(), z.imag());
            };

        // 3. Оценка полинома схемой Патерсона-Стокмейера (3-6 ZGEMM вместо 15)
        if (M_eff <= 1) {
            PolyBlockCoeffs blk{};
            blk.deg = M_eff;
            blk.c[0] = to_cu(a[0]);
            if (M_eff == 1) {
                blk.c[1] = to_cu(a[1]);
                blk.P[1] = ws.d_P[1];
            }
            poly_block_eval_kernel << <blocks, threads >> > (blk, nullptr, ws.d_Res, N);
            CHECK_CUDA(cudaGetLastError());
        }
        else {
            const int max_r = std::min(GpuWorkspace::MAX_POWERS, M_eff);
            int best_r = 2;
            int best_cost = 1000000;
            for (int r = 2; r <= max_r; ++r) {
                const int q_try = (M_eff - 1) / r;
                const int cost = (r - 1) + q_try;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_r = r;
                }
            }

            // Baby steps: P[2..best_r]
            for (int m = 2; m <= best_r; ++m) {
                const int p_left = m / 2;
                const int p_right = m - p_left;
                gpu_matmul(ws.handle, N, ws.d_P[p_left], ws.d_P[p_right], ws.d_P[m]);
            }

            // Старший блок j = q
            const int q = (M_eff - 1) / best_r;
            {
                const int base = q * best_r;
                const int top_deg = M_eff - base;
                PolyBlockCoeffs blk{};
                blk.deg = top_deg;
                blk.c[0] = to_cu(a[base]);
                for (int m = 1; m <= top_deg; ++m) {
                    blk.c[m] = to_cu(a[base + m]);
                    blk.P[m] = ws.d_P[m];
                }
                poly_block_eval_kernel << <blocks, threads >> > (blk, nullptr, ws.d_Res, N);
                CHECK_CUDA(cudaGetLastError());
            }

            // Giant steps (схема Горнера по степеням X^{best_r})
            for (int j = q - 1; j >= 0; --j) {
                gpu_matmul(ws.handle, N, ws.d_P[best_r], ws.d_Res, ws.d_Temp);

                const int base = j * best_r;
                PolyBlockCoeffs blk{};
                blk.deg = best_r - 1;
                blk.c[0] = to_cu(a[base]);
                for (int m = 1; m < best_r; ++m) {
                    blk.c[m] = to_cu(a[base + m]);
                    blk.P[m] = ws.d_P[m];
                }
                poly_block_eval_kernel << <blocks, threads >> > (blk, ws.d_Temp, ws.d_Res, N);
                CHECK_CUDA(cudaGetLastError());
            }
        }

        // 4. Squaring (возведение в квадрат s раз)
        for (int i = 0; i < s; ++i) {
            gpu_matmul(ws.handle, N, ws.d_Res, ws.d_Res, ws.d_Temp);
            std::swap(ws.d_Res, ws.d_Temp);
        }
    }

    // === КЛАСС РЕШАТЕЛЯ ДЛЯ УРОВНЯ 1 (1A / 1B, Формула 3.14 на GPU) ===
    class MagnusChebyshevGPU {
    private:
        GpuWorkspace& ws;
        std::unique_lock<std::recursive_mutex> lock;
        int N = 0;
        int size = 0;
        size_t bytes = 0;
        int max_order = 6;

        double norm_A0 = 0.0, norm_A1 = 0.0;
        double norm_C1 = 0.0, norm_C2 = 0.0, norm_C3 = 0.0;
        double norm_C4 = 0.0, norm_C56 = 0.0, norm_C7 = 0.0;

        void build_generators_on_gpu(double hbar) {
            const int threads = 256;
            const int blocks = (size + threads - 1) / threads;
            cuDoubleComplex gen_factor = make_cuDoubleComplex(0.0, -1.0 / hbar);

            scale_matrix_kernel << <blocks, threads >> > (ws.d_A0, ws.d_A0, gen_factor, size);
            scale_matrix_kernel << <blocks, threads >> > (ws.d_A1, ws.d_A1, gen_factor, size);
            CHECK_CUDA(cudaGetLastError());

            norm_A0 = compute_gpu_one_norm(ws, N, ws.d_A0);
            norm_A1 = compute_gpu_one_norm(ws, N, ws.d_A1);

            if (max_order >= 4) {
                gpu_commutator(ws.handle, N, ws.d_A0, ws.d_A1, ws.d_C1);
                norm_C1 = compute_gpu_one_norm(ws, N, ws.d_C1);
            }

            if (max_order >= 6) {
                gpu_commutator(ws.handle, N, ws.d_A0, ws.d_C1, ws.d_C2);
                gpu_commutator(ws.handle, N, ws.d_A1, ws.d_C1, ws.d_C3);
                gpu_commutator(ws.handle, N, ws.d_A0, ws.d_C2, ws.d_C4);
                // По тождеству Якоби C6 = [A0, C3] == [A1, C2] = C5 => C56 = C5 + C6 = 2 * C5
                gpu_commutator(ws.handle, N, ws.d_A1, ws.d_C2, ws.d_C56);
                scale_matrix_kernel << <blocks, threads >> > (ws.d_C56, ws.d_C56, make_cuDoubleComplex(2.0, 0.0), size);
                CHECK_CUDA(cudaGetLastError());
                gpu_commutator(ws.handle, N, ws.d_A1, ws.d_C3, ws.d_C7);

                norm_C2 = compute_gpu_one_norm(ws, N, ws.d_C2);
                norm_C3 = compute_gpu_one_norm(ws, N, ws.d_C3);
                norm_C4 = compute_gpu_one_norm(ws, N, ws.d_C4);
                norm_C56 = compute_gpu_one_norm(ws, N, ws.d_C56);
                norm_C7 = compute_gpu_one_norm(ws, N, ws.d_C7);
            }
        }

        void run_step(const StepCoeffs& sc, int M, bool& u_initialized) {
            double step_bound = std::abs(sc.c_A0) * norm_A0 + std::abs(sc.c_A1) * norm_A1;
            if (max_order >= 4) {
                step_bound += std::abs(sc.c_C1) * norm_C1;
            }
            if (max_order >= 6) {
                step_bound += std::abs(sc.c_C2) * norm_C2 + std::abs(sc.c_C3) * norm_C3
                    + std::abs(sc.c_C4) * norm_C4 + std::abs(sc.c_C56) * norm_C56
                    + std::abs(sc.c_C7) * norm_C7;
            }

            if (step_bound < 1e-14) {
                return;
            }

            int s = 0;
            double alpha = step_bound;
            while (alpha > 1.0) {
                alpha *= 0.5;
                ++s;
            }
            const double scale_factor = 1.0 / (std::ldexp(1.0, s) * alpha);

            const int threads = 256;
            const int blocks = (size + threads - 1) / threads;

            fused_omega_to_X_kernel << <blocks, threads >> > (
                ws.d_A0, ws.d_A1, ws.d_C1, ws.d_C2, ws.d_C3, ws.d_C4, ws.d_C56, ws.d_C7,
                sc.c_A0, sc.c_A1, sc.c_C1, sc.c_C2, sc.c_C3, sc.c_C4, sc.c_C56, sc.c_C7,
                scale_factor, max_order, ws.d_P[1], size
                );
            CHECK_CUDA(cudaGetLastError());

            expm_cheb_from_X_ps(ws, N, alpha, s, M);

            if (!u_initialized) {
                std::swap(ws.d_U_total, ws.d_Res);
                u_initialized = true;
            }
            else {
                gpu_matmul(ws.handle, N, ws.d_Res, ws.d_U_total, ws.d_Temp);
                std::swap(ws.d_U_total, ws.d_Temp);
            }
        }

        void run_propagation(double t0, double T, double dt, double eps0, double W, int M) {
            const double h = dt;
            const double h2 = h * h;
            const double h3 = h2 * h;
            const double h5 = h3 * h2;
            const int num_steps = static_cast<int>(std::round((T - t0) / dt));

            bool u_initialized = false;
            for (int step = 0; step < num_steps; ++step) {
                const double t = t0 + step * dt;
                const double t_half = t + 0.5 * dt;
                const double t_end = t + dt;

                const double f_t0 = eps0 * std::cos(W * t);
                const double f_half = eps0 * std::cos(W * t_half);
                const double f_t1 = eps0 * std::cos(W * t_end);
                const double fp_half = -eps0 * W * std::sin(W * t_half);
                const double f2_half = -eps0 * W * W * std::cos(W * t_half);

                StepCoeffs sc{};
                sc.c_A0 = h;
                sc.c_A1 = h * (0.1 * f_t0 + 0.8 * f_half + 0.1 * f_t1) + (h3 / 60.0) * f2_half;
                sc.c_C1 = -(h2 / 20.0) * (f_t1 - f_t0) - (h3 / 30.0) * fp_half;
                sc.c_C2 = (h5 / 720.0) * f2_half;
                sc.c_C3 = (h5 / 720.0) * f_half * f2_half - (h5 / 240.0) * (fp_half * fp_half);
                sc.c_C4 = (h5 / 720.0) * fp_half;
                sc.c_C56 = (h5 / 720.0) * f_half * fp_half;
                sc.c_C7 = (h5 / 720.0) * (f_half * f_half) * fp_half;

                run_step(sc, M, u_initialized);
            }

            if (!u_initialized) {
                const int threads = 256;
                const int blocks = (size + threads - 1) / threads;
                set_identity_kernel << <blocks, threads >> > (ws.d_U_total, N);
                CHECK_CUDA(cudaGetLastError());
            }
        }

        void run_propagation_coeffs(const std::vector<StepCoeffs>& steps_coeffs, int M) {
            bool u_initialized = false;
            for (const auto& sc : steps_coeffs) {
                run_step(sc, M, u_initialized);
            }
            if (!u_initialized) {
                const int threads = 256;
                const int blocks = (size + threads - 1) / threads;
                set_identity_kernel << <blocks, threads >> > (ws.d_U_total, N);
                CHECK_CUDA(cudaGetLastError());
            }
        }

    public:
        MagnusChebyshevGPU(int N_, const CMatrix& H0, const CMatrix& Hmod, double hbar = 1.0, int max_order_ = 6)
            : ws(GpuWorkspace::instance()), lock(ws.mtx), N(N_), size(N_* N_),
            bytes(static_cast<size_t>(N_)* N_ * sizeof(cuDoubleComplex)), max_order(max_order_)
        {
            ws.ensure_matrix_buffers(N);
            CHECK_CUDA(cudaMemcpy(ws.d_A0, H0.data(), bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ws.d_A1, Hmod.data(), bytes, cudaMemcpyHostToDevice));
            build_generators_on_gpu(hbar);
        }

        MagnusChebyshevGPU(int N_, const cuDoubleComplex* d_H0_ext, const cuDoubleComplex* d_Hmod_ext,
            double hbar = 1.0, int max_order_ = 6)
            : ws(GpuWorkspace::instance()), lock(ws.mtx), N(N_), size(N_* N_),
            bytes(static_cast<size_t>(N_)* N_ * sizeof(cuDoubleComplex)), max_order(max_order_)
        {
            ws.ensure_matrix_buffers(N);
            CHECK_CUDA(cudaMemcpy(ws.d_A0, d_H0_ext, bytes, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(ws.d_A1, d_Hmod_ext, bytes, cudaMemcpyDeviceToDevice));
            build_generators_on_gpu(hbar);
        }

        void solve_to_device(double t0, double T, double dt, double eps0, double W, int M, cuDoubleComplex* d_U_out) {
            run_propagation(t0, T, dt, eps0, W, M);
            CHECK_CUDA(cudaMemcpy(d_U_out, ws.d_U_total, bytes, cudaMemcpyDeviceToDevice));
        }

        CMatrix solve(double t0, double T, double dt, double eps0, double W, int M = 15) {
            run_propagation(t0, T, dt, eps0, W, M);
            CMatrix U_final(size);
            CHECK_CUDA(cudaMemcpy(U_final.data(), ws.d_U_total, bytes, cudaMemcpyDeviceToHost));
            return U_final;
        }

        CMatrix solve_coeffs(const std::vector<StepCoeffs>& steps_coeffs, int M = 16) {
            run_propagation_coeffs(steps_coeffs, M);
            CMatrix U_final(size);
            CHECK_CUDA(cudaMemcpy(U_final.data(), ws.d_U_total, bytes, cudaMemcpyDeviceToHost));
            return U_final;
        }
    };

    // === УНИВЕРСАЛЬНЫЙ GPU-РЕШАТЕЛЬ ДЛЯ УРОВНЕЙ 0, 2 И 3 ===
    class GeneralMagnusChebyshevGPU {
    private:
        GpuWorkspace& ws;
        std::unique_lock<std::recursive_mutex> lock;
        int N = 0;
        int size = 0;
        size_t bytes = 0;

        void expm_cheb_on_device(const cuDoubleComplex* d_Om, int cheb_degree) {
            const int threads = 256;
            const int blocks = (size + threads - 1) / threads;

            const double norm = compute_gpu_one_norm(ws, N, d_Om);
            if (norm < 1e-14) {
                set_identity_kernel << <blocks, threads >> > (ws.d_Res, N);
                CHECK_CUDA(cudaGetLastError());
                return;
            }

            int s = 0;
            double alpha = norm;
            while (alpha > 1.0) {
                alpha *= 0.5;
                ++s;
            }
            const double scale_factor = 1.0 / (std::ldexp(1.0, s) * alpha);

            omega_to_X_kernel << <blocks, threads >> > (d_Om, scale_factor, ws.d_P[1], size);
            CHECK_CUDA(cudaGetLastError());

            expm_cheb_from_X_ps(ws, N, alpha, s, cheb_degree);
        }

        // Буферы alpha1/2/3 = d_A0/d_A1/d_C1; рабочие C1/C2/R1/Inner = d_C2/d_C3/d_C4/d_C56
        const cuDoubleComplex* build_gl_omega_from_alphas(int order) {
            cuDoubleComplex* d_alpha1 = ws.d_A0;
            cuDoubleComplex* d_alpha2 = ws.d_A1;
            cuDoubleComplex* d_alpha3 = ws.d_C1;
            if (order == 2) {
                return d_alpha1;
            }

            cuDoubleComplex* d_C1 = ws.d_C2;
            cuDoubleComplex* d_C2 = ws.d_C3;
            cuDoubleComplex* d_R1 = ws.d_C4;
            cuDoubleComplex* d_Inner = ws.d_C56;

            const int threads = 256;
            const int blocks = (size + threads - 1) / threads;

            gpu_commutator(ws.handle, N, d_alpha1, d_alpha2, d_C1);
            lincomb3_kernel << <blocks, threads >> > (
                d_alpha1, 1.0, d_alpha3, 1.0 / 12.0, d_C1, -1.0 / 12.0, ws.d_Omega, size
                );
            CHECK_CUDA(cudaGetLastError());

            if (order >= 6) {
                lincomb2_kernel << <blocks, threads >> > (d_alpha3, 1.0, d_C1, -1.0, d_R1, size);
                gpu_commutator(ws.handle, N, d_alpha2, d_R1, d_C2);

                lincomb2_kernel << <blocks, threads >> > (d_alpha3, 2.0, d_C1, 1.0, d_R1, size);
                gpu_commutator(ws.handle, N, d_alpha1, d_R1, d_Inner);
                gpu_commutator(ws.handle, N, d_alpha1, d_Inner, d_R1);

                axpy2_inplace_kernel << <blocks, threads >> > (
                    ws.d_Omega, d_C2, 1.0 / 240.0, d_R1, 1.0 / 720.0, size
                    );
                CHECK_CUDA(cudaGetLastError());
            }
            return ws.d_Omega;
        }

    public:
        explicit GeneralMagnusChebyshevGPU(int N_, bool /*expm_only_*/ = false)
            : ws(GpuWorkspace::instance()), lock(ws.mtx), N(N_), size(N_* N_),
            bytes(static_cast<size_t>(N_)* N_ * sizeof(cuDoubleComplex))
        {
            ws.ensure_matrix_buffers(N);
        }

        void compute_expm(const cuDoubleComplex* h_A, int cheb_degree, cuDoubleComplex* h_out) {
            CHECK_CUDA(cudaMemcpy(ws.d_Omega, h_A, bytes, cudaMemcpyHostToDevice));
            expm_cheb_on_device(ws.d_Omega, cheb_degree);
            CHECK_CUDA(cudaMemcpy(h_out, ws.d_Res, bytes, cudaMemcpyDeviceToHost));
        }

        void solve_multichannel_gl(
            const cuDoubleComplex* h_H_ops,
            size_t num_ops,
            const double* time_nodes,
            size_t num_time_nodes,
            const double* h_f_gl,
            double hbar,
            int order,
            int cheb_degree,
            cuDoubleComplex* h_U_out)
        {
            const size_t steps = num_time_nodes - 1;
            const size_t num_channels = num_ops - 1;
            const double inv_hbar = 1.0 / hbar;
            const int threads = 256;
            const int blocks = (size + threads - 1) / threads;

            const size_t h_ops_bytes = num_ops * bytes;
            const size_t f_gl_bytes = (num_channels > 0 && steps > 0) ? (steps * num_channels * 3 * sizeof(double)) : 0;
            ws.ensure_multichannel_buffers(h_ops_bytes, f_gl_bytes);

            CHECK_CUDA(cudaMemcpy(ws.d_H_ops, h_H_ops, h_ops_bytes, cudaMemcpyHostToDevice));
            if (f_gl_bytes > 0) {
                CHECK_CUDA(cudaMemcpy(ws.d_f_gl, h_f_gl, f_gl_bytes, cudaMemcpyHostToDevice));
            }

            bool u_initialized = false;
            for (size_t step = 0; step < steps; ++step) {
                const double h = time_nodes[step + 1] - time_nodes[step];
                const double* d_f_step = (f_gl_bytes > 0) ? (ws.d_f_gl + step * num_channels * 3) : nullptr;

                multichannel_gl_alphas_kernel << <blocks, threads >> > (
                    ws.d_H_ops, static_cast<int>(num_channels), d_f_step,
                    h, inv_hbar, order,
                    ws.d_A0, ws.d_A1, ws.d_C1, size
                    );
                CHECK_CUDA(cudaGetLastError());

                const cuDoubleComplex* d_Om = build_gl_omega_from_alphas(order);
                expm_cheb_on_device(d_Om, cheb_degree);

                if (!u_initialized) {
                    std::swap(ws.d_U_total, ws.d_Res);
                    u_initialized = true;
                }
                else {
                    gpu_matmul(ws.handle, N, ws.d_Res, ws.d_U_total, ws.d_Temp);
                    std::swap(ws.d_U_total, ws.d_Temp);
                }
            }

            if (!u_initialized) {
                set_identity_kernel << <blocks, threads >> > (ws.d_U_total, N);
                CHECK_CUDA(cudaGetLastError());
            }
            CHECK_CUDA(cudaMemcpy(h_U_out, ws.d_U_total, bytes, cudaMemcpyDeviceToHost));
        }

        void solve_general_gl(
            const double* time_nodes,
            size_t num_time_nodes,
            const cuDoubleComplex* h_A_gl,
            int order,
            int cheb_degree,
            cuDoubleComplex* h_U_out)
        {
            const size_t steps = num_time_nodes - 1;
            const size_t elems = static_cast<size_t>(size);
            const int threads = 256;
            const int blocks = (size + threads - 1) / threads;

            bool u_initialized = false;
            for (size_t step = 0; step < steps; ++step) {
                const double h = time_nodes[step + 1] - time_nodes[step];
                const cuDoubleComplex* base = h_A_gl + step * 3 * elems;

                CHECK_CUDA(cudaMemcpy(ws.d_C2, base + 0 * elems, bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ws.d_C3, base + 1 * elems, bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ws.d_C4, base + 2 * elems, bytes, cudaMemcpyHostToDevice));

                general_gl_alphas_kernel << <blocks, threads >> > (
                    ws.d_C2, ws.d_C3, ws.d_C4, h, order,
                    ws.d_A0, ws.d_A1, ws.d_C1, size
                    );
                CHECK_CUDA(cudaGetLastError());

                const cuDoubleComplex* d_Om = build_gl_omega_from_alphas(order);
                expm_cheb_on_device(d_Om, cheb_degree);

                if (!u_initialized) {
                    std::swap(ws.d_U_total, ws.d_Res);
                    u_initialized = true;
                }
                else {
                    gpu_matmul(ws.handle, N, ws.d_Res, ws.d_U_total, ws.d_Temp);
                    std::swap(ws.d_U_total, ws.d_Temp);
                }
            }

            if (!u_initialized) {
                set_identity_kernel << <blocks, threads >> > (ws.d_U_total, N);
                CHECK_CUDA(cudaGetLastError());
            }
            CHECK_CUDA(cudaMemcpy(h_U_out, ws.d_U_total, bytes, cudaMemcpyDeviceToHost));
        }
    };
}