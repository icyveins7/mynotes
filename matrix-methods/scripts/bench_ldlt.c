/* Pentadiagonal Cholesky vs LDL^T microbenchmark, float32 and float64.
 *
 * Storage: diag[n], off1[n-1], off2[n-2].
 * Compile from scripts/:  gcc -O3 -march=native -o bench_ldlt bench_ldlt.c -lm
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void fill_whittaker_f32(int n, float lam, float *diag, float *off1, float *off2) {
    /* A = I + lam * D2^T D2, interior stencil of D2^T D2 is [1,-4,6,-4,1]. */
    for (int i = 0; i < n; ++i) diag[i] = 1.0f;
    for (int i = 0; i < n - 1; ++i) off1[i] = 0.0f;
    for (int i = 0; i < n - 2; ++i) off2[i] = 0.0f;
    for (int r = 0; r < n - 2; ++r) {
        int i0 = r, i1 = r + 1, i2 = r + 2;
        diag[i0] += lam * 1.0f;
        diag[i1] += lam * 4.0f;
        diag[i2] += lam * 1.0f;
        off1[i0] += lam * (-2.0f);
        off1[i1] += lam * (-2.0f);
        off2[i0] += lam * 1.0f;
    }
}

static void fill_whittaker_f64(int n, double lam, double *diag, double *off1, double *off2) {
    for (int i = 0; i < n; ++i) diag[i] = 1.0;
    for (int i = 0; i < n - 1; ++i) off1[i] = 0.0;
    for (int i = 0; i < n - 2; ++i) off2[i] = 0.0;
    for (int r = 0; r < n - 2; ++r) {
        int i0 = r, i1 = r + 1, i2 = r + 2;
        diag[i0] += lam * 1.0;
        diag[i1] += lam * 4.0;
        diag[i2] += lam * 1.0;
        off1[i0] += lam * (-2.0);
        off1[i1] += lam * (-2.0);
        off2[i0] += lam * 1.0;
    }
}

static int chol_penta_f32(int n, const float *Ad, const float *Ao1, const float *Ao2,
                          float *Ld, float *Lo1, float *Lo2) {
    for (int j = 0; j < n; ++j) {
        float s = Ad[j];
        if (j >= 1) s -= Lo1[j - 1] * Lo1[j - 1];
        if (j >= 2) s -= Lo2[j - 2] * Lo2[j - 2];
        if (s <= 0.0f) return j + 1;
        Ld[j] = sqrtf(s);
        if (j + 1 < n) {
            float num = Ao1[j];
            if (j >= 1) num -= Lo1[j - 1] * Lo2[j - 1];
            Lo1[j] = num / Ld[j];
        }
        if (j + 2 < n) Lo2[j] = Ao2[j] / Ld[j];
    }
    return 0;
}

static int ldlt_penta_f32(int n, const float *Ad, const float *Ao1, const float *Ao2,
                          float *d, float *Lo1, float *Lo2) {
    for (int j = 0; j < n; ++j) {
        float dj = Ad[j];
        if (j >= 1) dj -= Lo1[j - 1] * Lo1[j - 1] * d[j - 1];
        if (j >= 2) dj -= Lo2[j - 2] * Lo2[j - 2] * d[j - 2];
        if (dj <= 0.0f) return j + 1;
        d[j] = dj;
        if (j + 1 < n) {
            float num = Ao1[j];
            if (j >= 1) num -= Lo1[j - 1] * Lo2[j - 1] * d[j - 1];
            Lo1[j] = num / d[j];
        }
        if (j + 2 < n) Lo2[j] = Ao2[j] / d[j];
    }
    return 0;
}

static int chol_penta_f64(int n, const double *Ad, const double *Ao1, const double *Ao2,
                          double *Ld, double *Lo1, double *Lo2) {
    for (int j = 0; j < n; ++j) {
        double s = Ad[j];
        if (j >= 1) s -= Lo1[j - 1] * Lo1[j - 1];
        if (j >= 2) s -= Lo2[j - 2] * Lo2[j - 2];
        if (s <= 0.0) return j + 1;
        Ld[j] = sqrt(s);
        if (j + 1 < n) {
            double num = Ao1[j];
            if (j >= 1) num -= Lo1[j - 1] * Lo2[j - 1];
            Lo1[j] = num / Ld[j];
        }
        if (j + 2 < n) Lo2[j] = Ao2[j] / Ld[j];
    }
    return 0;
}

static int ldlt_penta_f64(int n, const double *Ad, const double *Ao1, const double *Ao2,
                          double *d, double *Lo1, double *Lo2) {
    for (int j = 0; j < n; ++j) {
        double dj = Ad[j];
        if (j >= 1) dj -= Lo1[j - 1] * Lo1[j - 1] * d[j - 1];
        if (j >= 2) dj -= Lo2[j - 2] * Lo2[j - 2] * d[j - 2];
        if (dj <= 0.0) return j + 1;
        d[j] = dj;
        if (j + 1 < n) {
            double num = Ao1[j];
            if (j >= 1) num -= Lo1[j - 1] * Lo2[j - 1] * d[j - 1];
            Lo1[j] = num / d[j];
        }
        if (j + 2 < n) Lo2[j] = Ao2[j] / d[j];
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median(double *t, int n) {
    qsort(t, n, sizeof(double), cmp_double);
    return t[n / 2];
}

int main(int argc, char **argv) {
    int n = 200000;
    int repeats = 31;
    float lam = 1.5f;
    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) repeats = atoi(argv[2]);

    float *Ad = malloc((size_t)n * sizeof(float));
    float *Ao1 = malloc((size_t)(n - 1) * sizeof(float));
    float *Ao2 = malloc((size_t)(n - 2) * sizeof(float));
    float *Ld = malloc((size_t)n * sizeof(float));
    float *Lo1 = malloc((size_t)(n - 1) * sizeof(float));
    float *Lo2 = malloc((size_t)(n - 2) * sizeof(float));
    double *Ad64 = malloc((size_t)n * sizeof(double));
    double *Ao164 = malloc((size_t)(n - 1) * sizeof(double));
    double *Ao264 = malloc((size_t)(n - 2) * sizeof(double));
    double *Ld64 = malloc((size_t)n * sizeof(double));
    double *Lo164 = malloc((size_t)(n - 1) * sizeof(double));
    double *Lo264 = malloc((size_t)(n - 2) * sizeof(double));
    double *tc = malloc((size_t)repeats * sizeof(double));
    double *tl = malloc((size_t)repeats * sizeof(double));
    if (!Ad || !Ao1 || !Ao2 || !Ld || !Lo1 || !Lo2 || !Ad64 || !Ao164 || !Ao264 ||
        !Ld64 || !Lo164 || !Lo264 || !tc || !tl) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }

    fill_whittaker_f32(n, lam, Ad, Ao1, Ao2);
    fill_whittaker_f64(n, (double)lam, Ad64, Ao164, Ao264);

    /* warmup, then alternate the two kernels so a slow stretch of the
       guest lands on both medians rather than on one of them. */
    for (int w = 0; w < 3; ++w) {
        chol_penta_f32(n, Ad, Ao1, Ao2, Ld, Lo1, Lo2);
        ldlt_penta_f32(n, Ad, Ao1, Ao2, Ld, Lo1, Lo2);
    }

    for (int r = 0; r < repeats; ++r) {
        double t0 = now_sec();
        if (chol_penta_f32(n, Ad, Ao1, Ao2, Ld, Lo1, Lo2)) return 2;
        tc[r] = now_sec() - t0;
        t0 = now_sec();
        if (ldlt_penta_f32(n, Ad, Ao1, Ao2, Ld, Lo1, Lo2)) return 3;
        tl[r] = now_sec() - t0;
    }
    double chol32 = median(tc, repeats);
    double ldlt32 = median(tl, repeats);

    for (int w = 0; w < 3; ++w) {
        chol_penta_f64(n, Ad64, Ao164, Ao264, Ld64, Lo164, Lo264);
        ldlt_penta_f64(n, Ad64, Ao164, Ao264, Ld64, Lo164, Lo264);
    }
    for (int r = 0; r < repeats; ++r) {
        double t0 = now_sec();
        if (chol_penta_f64(n, Ad64, Ao164, Ao264, Ld64, Lo164, Lo264)) return 4;
        tc[r] = now_sec() - t0;
        t0 = now_sec();
        if (ldlt_penta_f64(n, Ad64, Ao164, Ao264, Ld64, Lo164, Lo264)) return 5;
        tl[r] = now_sec() - t0;
    }
    double chol64 = median(tc, repeats);
    double ldlt64 = median(tl, repeats);

    printf("n %d\n", n);
    printf("repeats %d\n", repeats);
    printf("lam %.4f\n", lam);
    printf("chol32 %.8e\n", chol32);
    printf("ldlt32 %.8e\n", ldlt32);
    printf("ratio32 %.6f\n", chol32 / ldlt32);
    printf("chol64 %.8e\n", chol64);
    printf("ldlt64 %.8e\n", ldlt64);
    printf("ratio64 %.6f\n", chol64 / ldlt64);
    return 0;
}
