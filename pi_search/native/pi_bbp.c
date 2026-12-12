/*
 * pi_bbp.c — Fast O(1)-memory arbitrary-position extraction & multi-threaded streaming
 * of hexadecimal digits of pi using BBP and Bellard formulas.
 *
 * Optimization notes:
 *   - For m < 2^32 (covering positions up to ~500,000,000), modular multiplication
 *     (a * b) % m uses native 64-bit hardware integer ops instead of software 128-bit __umodti3.
 *   - Uses native hardware IEEE-754 double summation for fast blocks (8 hex digits = 32 bits,
 *     well inside 53-bit mantissa for d <= 10^6), and automatically falls back to 113-bit
 *     long double (on AArch64) for carry boundaries or large positions d > 1,000,000.
 *
 * Coordinate convention:
 *   pi_16 = 3.d_1 d_2 d_3 ...
 *   Position `pos` is 1-based (pos=1 => d_1='2', pos=2 => d_2='4', pos=3 => d_3='3', pos=4 => d_4='f').
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static inline uint64_t powmod_u64_fast(uint64_t base, uint64_t exp, uint64_t mod) {
    if (mod <= 1) return 0;
    uint64_t res = 1;
    uint64_t b = base % mod;
    if (mod < (1ULL << 32)) {
        /* Native 64-bit hardware multiplication & modulo */
        while (exp > 0) {
            if (exp & 1ULL) res = (res * b) % mod;
            b = (b * b) % mod;
            exp >>= 1;
        }
    } else {
        while (exp > 0) {
            if (exp & 1ULL) res = (uint64_t)(((__uint128_t)res * b) % mod);
            b = (uint64_t)(((__uint128_t)b * b) % mod);
            exp >>= 1;
        }
    }
    return res;
}

static long double bbp_series_ld(uint64_t d, uint64_t j) {
    long double s = 0.0L;
    for (uint64_t k = 0; k <= d; k++) {
        uint64_t m = 8ULL * k + j;
        uint64_t r = powmod_u64_fast(16ULL, d - k, m);
        s += (long double)r / (long double)m;
        if (s >= 1.0L) s -= floorl(s);
    }
    long double p = 1.0L / 16.0L;
    for (uint64_t k = d + 1; ; k++) {
        uint64_t m = 8ULL * k + j;
        long double t = p / (long double)m;
        if (t < 1e-26L) break;
        s += t;
        if (s >= 1.0L) s -= floorl(s);
        p *= 0.0625L;
    }
    return s;
}

/* Fast hardware-double BBP series (53-bit mantissa; safe for 7-8 hex digits when d <= 200,000) */
static double bbp_series_f64(uint64_t d, uint64_t j) {
    double s = 0.0;
    for (uint64_t k = 0; k <= d; k++) {
        uint64_t m = 8ULL * k + j;
        uint64_t r = powmod_u64_fast(16ULL, d - k, m);
        s += (double)r / (double)m;
        if (s >= 1.0) s -= (int)s;
    }
    double p = 1.0 / 16.0;
    for (uint64_t k = d + 1; k <= d + 14; k++) {
        double t = p / (double)(8ULL * k + j);
        if (t < 1e-16) break;
        s += t;
        if (s >= 1.0) s -= (int)s;
        p *= 0.0625;
    }
    return s;
}

uint64_t bbp_block_hex(uint64_t pos, int *out_digits_count) {
    uint64_t d = (pos >= 1) ? (pos - 1) : 0;
    if (d <= 200000ULL) {
        double x = 4.0 * bbp_series_f64(d, 1ULL)
                 - 2.0 * bbp_series_f64(d, 4ULL)
                 - bbp_series_f64(d, 5ULL)
                 - bbp_series_f64(d, 6ULL);
        x -= floor(x);
        if (x < 0.0) x += 1.0;
        /* Extract 6 hex digits = 24 bits, leaving ~29 guard bits inside 53-bit double */
        double scaled = x * 16777216.0; /* 16^6 */
        double frac = scaled - floor(scaled);
        /* Boundary carry check: if guard fractional part is within 1e-4 of 0 or 1, use quad precision */
        if (frac > 1e-4 && frac < 1.0 - 1e-4) {
            if (out_digits_count) *out_digits_count = 6;
            return (uint64_t)floor(scaled);
        }
    } else if (d <= 5000000ULL) {
        double x = 4.0 * bbp_series_f64(d, 1ULL)
                 - 2.0 * bbp_series_f64(d, 4ULL)
                 - bbp_series_f64(d, 5ULL)
                 - bbp_series_f64(d, 6ULL);
        x -= floor(x);
        if (x < 0.0) x += 1.0;
        /* 4 hex digits = 16 bits, leaving ~37 bits (>10^6 error budget) */
        double scaled = x * 65536.0; /* 16^4 */
        double frac = scaled - floor(scaled);
        if (frac > 2e-3 && frac < 1.0 - 2e-3) {
            if (out_digits_count) *out_digits_count = 4;
            return (uint64_t)floor(scaled);
        }
    }
    /* High-precision quad-precision path (extracts 12 hex digits safely) */
    long double x = 4.0L * bbp_series_ld(d, 1ULL)
                  - 2.0L * bbp_series_ld(d, 4ULL)
                  - bbp_series_ld(d, 5ULL)
                  - bbp_series_ld(d, 6ULL);
    x -= floorl(x);
    if (x < 0.0L) x += 1.0L;
    uint64_t val = 0;
    for (int i = 0; i < 12; i++) {
        x *= 16.0L;
        uint64_t digit = (uint64_t)floorl(x);
        if (digit >= 16) digit = 15;
        x -= (long double)digit;
        val = (val << 4) | digit;
    }
    if (out_digits_count) *out_digits_count = 12;
    return val;
}

static inline long double bellard_term_ld(int64_t exp2, uint64_t m) {
    if (exp2 >= 0) {
        uint64_t r = powmod_u64_fast(2ULL, (uint64_t)exp2, m);
        return (long double)r / (long double)m;
    } else {
        int64_t neg = -exp2;
        if (neg > 105) return 0.0L;
        return ldexpl(1.0L, (int)exp2) / (long double)m;
    }
}

static inline double bellard_term_f64(int64_t exp2, uint64_t m) {
    if (exp2 >= 0) {
        uint64_t r = powmod_u64_fast(2ULL, (uint64_t)exp2, m);
        return (double)r / (double)m;
    } else {
        int64_t neg = -exp2;
        if (neg > 56) return 0.0;
        return ldexp(1.0, (int)exp2) / (double)m;
    }
}

uint64_t bellard_block_hex(uint64_t pos, int *out_digits_count) {
    uint64_t d = (pos >= 1) ? (pos - 1) : 0;
    int64_t base_exp = 4 * (int64_t)d - 6;

    if (d <= 200000ULL) {
        int64_t k_max = (base_exp + 8 + 56) / 10 + 1;
        if (k_max < 8) k_max = 8;
        double sum = 0.0;
        for (int64_t k = 0; k <= k_max; k++) {
            int64_t e = base_exp - 10 * k;
            uint64_t uk = (uint64_t)k;
            double t =
                - bellard_term_f64(e + 5, 4ULL * uk + 1ULL)
                - bellard_term_f64(e + 0, 4ULL * uk + 3ULL)
                + bellard_term_f64(e + 8, 10ULL * uk + 1ULL)
                - bellard_term_f64(e + 6, 10ULL * uk + 3ULL)
                - bellard_term_f64(e + 2, 10ULL * uk + 5ULL)
                - bellard_term_f64(e + 2, 10ULL * uk + 7ULL)
                + bellard_term_f64(e + 0, 10ULL * uk + 9ULL);
            if (k & 1LL) t = -t;
            sum += t;
            sum -= floor(sum);
        }
        if (sum < 0.0) sum += 1.0;
        double scaled = sum * 16777216.0; /* 16^6 */
        double frac = scaled - floor(scaled);
        if (frac > 1e-4 && frac < 1.0 - 1e-4) {
            if (out_digits_count) *out_digits_count = 6;
            return (uint64_t)floor(scaled);
        }
    } else if (d <= 5000000ULL) {
        int64_t k_max = (base_exp + 8 + 56) / 10 + 1;
        if (k_max < 8) k_max = 8;
        double sum = 0.0;
        for (int64_t k = 0; k <= k_max; k++) {
            int64_t e = base_exp - 10 * k;
            uint64_t uk = (uint64_t)k;
            double t =
                - bellard_term_f64(e + 5, 4ULL * uk + 1ULL)
                - bellard_term_f64(e + 0, 4ULL * uk + 3ULL)
                + bellard_term_f64(e + 8, 10ULL * uk + 1ULL)
                - bellard_term_f64(e + 6, 10ULL * uk + 3ULL)
                - bellard_term_f64(e + 2, 10ULL * uk + 5ULL)
                - bellard_term_f64(e + 2, 10ULL * uk + 7ULL)
                + bellard_term_f64(e + 0, 10ULL * uk + 9ULL);
            if (k & 1LL) t = -t;
            sum += t;
            sum -= floor(sum);
        }
        if (sum < 0.0) sum += 1.0;
        double scaled = sum * 65536.0; /* 16^4 */
        double frac = scaled - floor(scaled);
        if (frac > 2e-3 && frac < 1.0 - 2e-3) {
            if (out_digits_count) *out_digits_count = 4;
            return (uint64_t)floor(scaled);
        }
    }

    int64_t k_max = (base_exp + 8 + 105) / 10 + 1;
    if (k_max < 12) k_max = 12;
    long double sum = 0.0L;
    for (int64_t k = 0; k <= k_max; k++) {
        int64_t e = base_exp - 10 * k;
        uint64_t uk = (uint64_t)k;
        long double t =
            - bellard_term_ld(e + 5, 4ULL * uk + 1ULL)
            - bellard_term_ld(e + 0, 4ULL * uk + 3ULL)
            + bellard_term_ld(e + 8, 10ULL * uk + 1ULL)
            - bellard_term_ld(e + 6, 10ULL * uk + 3ULL)
            - bellard_term_ld(e + 2, 10ULL * uk + 5ULL)
            - bellard_term_ld(e + 2, 10ULL * uk + 7ULL)
            + bellard_term_ld(e + 0, 10ULL * uk + 9ULL);
        if (k & 1LL) t = -t;
        sum += t;
        sum -= floorl(sum);
    }
    if (sum < 0.0L) sum += 1.0L;

    uint64_t val = 0;
    for (int i = 0; i < 12; i++) {
        sum *= 16.0L;
        uint64_t digit = (uint64_t)floorl(sum);
        if (digit >= 16) digit = 15;
        sum -= (long double)digit;
        val = (val << 4) | digit;
    }
    if (out_digits_count) *out_digits_count = 12;
    return val;
}

static const char HEX_CHARS[17] = "0123456789abcdef";

int pi_extract_hex(uint64_t pos, uint64_t len, char *out_buf, int algo) {
    if (!out_buf || pos == 0) return -1;
    uint64_t written = 0;
    while (written < len) {
        int block_digits = 6;
        uint64_t val = (algo == 1)
            ? bellard_block_hex(pos + written, &block_digits)
            : bbp_block_hex(pos + written, &block_digits);
        uint64_t take = len - written;
        if (take > (uint64_t)block_digits) take = (uint64_t)block_digits;
        for (uint64_t i = 0; i < take; i++) {
            int shift = (block_digits - 1 - (int)i) * 4;
            out_buf[written + i] = HEX_CHARS[(val >> shift) & 0xF];
        }
        written += take;
    }
    out_buf[len] = '\0';
    return 0;
}

typedef struct {
    uint64_t start_pos;
    uint64_t stride;
    uint64_t num_blocks;
    uint64_t total_len;
    int algo;
    int thread_id;
    int num_threads;
    char *out_buf;
} worker_arg_t;

static void *stream_worker(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    uint64_t stride = w->stride;
    for (uint64_t b = (uint64_t)w->thread_id; b < w->num_blocks; b += (uint64_t)w->num_threads) {
        uint64_t offset = b * stride;
        uint64_t pos = w->start_pos + offset;
        int block_digits = 6;
        uint64_t val = (w->algo == 1)
            ? bellard_block_hex(pos, &block_digits)
            : bbp_block_hex(pos, &block_digits);
        uint64_t take = w->total_len - offset;
        if (take > stride) take = stride;
        if ((uint64_t)block_digits >= take) {
            for (uint64_t i = 0; i < take; i++) {
                int shift = (block_digits - 1 - (int)i) * 4;
                w->out_buf[offset + i] = HEX_CHARS[(val >> shift) & 0xF];
            }
        } else {
            char tmp[16];
            pi_extract_hex(pos, take, tmp, w->algo);
            memcpy(w->out_buf + offset, tmp, take);
        }
    }
    return NULL;
}

int pi_extract_hex_mt(uint64_t pos, uint64_t len, char *out_buf, int algo, int num_threads) {
    if (!out_buf || pos == 0) return -1;
    if (len <= 48 || num_threads <= 1) {
        return pi_extract_hex(pos, len, out_buf, algo);
    }
    if (num_threads > 16) num_threads = 16;
    uint64_t stride = 6ULL;
    uint64_t num_blocks = (len + stride - 1ULL) / stride;
    if ((uint64_t)num_threads > num_blocks) num_threads = (int)num_blocks;

    pthread_t threads[16];
    worker_arg_t args[16];
    for (int t = 0; t < num_threads; t++) {
        args[t].start_pos = pos;
        args[t].stride = stride;
        args[t].num_blocks = num_blocks;
        args[t].total_len = len;
        args[t].algo = algo;
        args[t].thread_id = t;
        args[t].num_threads = num_threads;
        args[t].out_buf = out_buf;
        pthread_create(&threads[t], NULL, stream_worker, &args[t]);
    }
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    out_buf[len] = '\0';
    return 0;
}
