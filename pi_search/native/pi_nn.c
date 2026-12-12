/*
 * pi_nn.c — Raw C99 ~700K-parameter brain (501,697 slow + 198,644 talking plastic).
 * Designed for low-latency mobile / ARM64 / Termux execution with zero external deps.
 */

#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define D_EMB 128
#define D_IN  384
#define H1    384
#define H2    128
#define N_ENT 256
#define N_NGRAM 1920
#define N_REL 16
#define N_INTENT 10

/* English character LM head (22,944 params inside 500K slow) */
#define LM_VOCAB 96
#define LM_CHAR_D 24
#define LM_CTX 4
#define LM_IN  (LM_CTX * LM_CHAR_D + D_EMB) /* 96 + 128 = 224 */
#define LM_H   64

static volatile sig_atomic_t g_stop_requested = 0;

static void _c_sigint_handler(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

void pi_nn_request_stop(void) {
    g_stop_requested = 1;
}

void pi_nn_clear_stop(void) {
    g_stop_requested = 0;
}

static inline float fast_sigmoid(float x) {
    if (x > 30.0f) x = 30.0f;
    if (x < -30.0f) x = -30.0f;
    return 1.0f / (1.0f + expf(-x));
}

static void build_sample_vec(
    const float *entity_emb,
    const float *ngram_emb,
    int32_t eid,
    const int32_t *grams,
    int32_t g_start,
    int32_t g_end,
    float *out_vec
) {
    float g_acc[D_EMB];
    memset(g_acc, 0, sizeof(g_acc));
    int32_t g_cnt = g_end - g_start;
    if (g_cnt > 0) {
        float inv = 1.0f / (float)g_cnt;
        for (int32_t g = g_start; g < g_end; g++) {
            const float *row = ngram_emb + ((size_t)grams[g] * D_EMB);
            for (int d = 0; d < D_EMB; d++) {
                g_acc[d] += row[d];
            }
        }
        for (int d = 0; d < D_EMB; d++) {
            g_acc[d] *= inv;
        }
    }
    if (eid >= 0 && eid < N_ENT) {
        const float *erow = entity_emb + ((size_t)eid * D_EMB);
        for (int d = 0; d < D_EMB; d++) {
            out_vec[d] = 0.65f * erow[d] + 0.35f * g_acc[d];
        }
    } else {
        memcpy(out_vec, g_acc, sizeof(g_acc));
    }
}

int pi_nn_score_batch(
    int32_t n,
    const float *entity_emb,
    const float *ngram_emb,
    const float *rel_emb,
    const float *intent_emb,
    const float *W1, const float *b1,
    const float *W2, const float *b2,
    const float *W3, const float *b3,
    const int32_t *s_eid,
    const int32_t *s_grams,
    const int32_t *s_off,
    const int32_t *o_eid,
    const int32_t *o_grams,
    const int32_t *o_off,
    const int32_t *r_idx,
    const int32_t *in_idx,
    float *out_probs
) {
    if (n <= 0) return 0;
    float x[D_IN];
    float h1[H1];
    float h2[H2];

    for (int32_t i = 0; i < n; i++) {
        build_sample_vec(entity_emb, ngram_emb, s_eid[i], s_grams, s_off[i], s_off[i + 1], x);
        const float *rrow = rel_emb + ((size_t)r_idx[i] * D_EMB);
        const float *irow = intent_emb + ((size_t)in_idx[i] * D_EMB);
        for (int d = 0; d < D_EMB; d++) {
            x[D_EMB + d] = rrow[d] + 0.5f * irow[d];
        }
        build_sample_vec(entity_emb, ngram_emb, o_eid[i], o_grams, o_off[i], o_off[i + 1], x + 2 * D_EMB);

        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int k = 0; k < D_IN; k++) sum += x[k] * W1[k * H1 + j];
            h1[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        }
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int k = 0; k < H1; k++) sum += h1[k] * W2[k * H2 + j];
            h2[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        }
        float logit = b3[0];
        for (int k = 0; k < H2; k++) logit += h2[k] * W3[k];
        out_probs[i] = fast_sigmoid(logit);
    }
    return 0;
}

static void adam_update(
    float *param,
    const float *grad,
    float *m,
    float *v,
    size_t count,
    float lr,
    float beta1,
    float beta2,
    float bc1,
    float bc2,
    float l2_reg
) {
    const float eps = 1e-8f;
    for (size_t i = 0; i < count; i++) {
        float g = grad[i] + l2_reg * param[i];
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * (g * g);
        m[i] = mi;
        v[i] = vi;
        float m_hat = mi / bc1;
        float v_hat = vi / bc2;
        param[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

typedef void (*pi_progress_cb_t)(int32_t epoch, float loss, float acc);

int pi_nn_train(
    int32_t n,
    int32_t epochs,
    int32_t batch_size,
    float lr,
    float l2_reg,
    float *entity_emb,
    const int32_t *unused_pad,
    float *ngram_emb,
    float *rel_emb,
    float *intent_emb,
    float *W1, float *b1,
    float *W2, float *b2,
    float *W3, float *b3,
    const int32_t *s_eid,
    const int32_t *s_grams,
    const int32_t *s_off,
    const int32_t *o_eid,
    const int32_t *o_grams,
    const int32_t *o_off,
    const int32_t *r_idx,
    const int32_t *in_idx,
    const float *y_all,
    float *out_epoch_losses,
    float *out_epoch_accs,
    int32_t *out_total_steps,
    pi_progress_cb_t on_epoch
) {
    (void)unused_pad;
    if (n <= 0 || epochs <= 0) return -1;
    if (batch_size <= 0) batch_size = 64;

    size_t sz_ent = N_ENT * D_EMB;
    size_t sz_ng = N_NGRAM * D_EMB;
    size_t sz_rel = N_REL * D_EMB;
    size_t sz_in = N_INTENT * D_EMB;
    size_t sz_w1 = D_IN * H1;
    size_t sz_w2 = H1 * H2;
    size_t sz_w3 = H2;

    float *m_ent = (float *)calloc(sz_ent, sizeof(float));
    float *v_ent = (float *)calloc(sz_ent, sizeof(float));
    float *g_ent = (float *)calloc(sz_ent, sizeof(float));
    float *m_ng = (float *)calloc(sz_ng, sizeof(float));
    float *v_ng = (float *)calloc(sz_ng, sizeof(float));
    float *g_ng = (float *)calloc(sz_ng, sizeof(float));
    float *m_rel = (float *)calloc(sz_rel, sizeof(float));
    float *v_rel = (float *)calloc(sz_rel, sizeof(float));
    float *g_rel = (float *)calloc(sz_rel, sizeof(float));
    float *m_in = (float *)calloc(sz_in, sizeof(float));
    float *v_in = (float *)calloc(sz_in, sizeof(float));
    float *g_in = (float *)calloc(sz_in, sizeof(float));
    float *m_w1 = (float *)calloc(sz_w1, sizeof(float));
    float *v_w1 = (float *)calloc(sz_w1, sizeof(float));
    float *g_w1 = (float *)calloc(sz_w1, sizeof(float));
    float m_b1[H1] = {0}, v_b1[H1] = {0}, g_b1[H1] = {0};
    float *m_w2 = (float *)calloc(sz_w2, sizeof(float));
    float *v_w2 = (float *)calloc(sz_w2, sizeof(float));
    float *g_w2 = (float *)calloc(sz_w2, sizeof(float));
    float m_b2[H2] = {0}, v_b2[H2] = {0}, g_b2[H2] = {0};
    float m_w3[H2] = {0}, v_w3[H2] = {0}, g_w3[H2] = {0};
    float m_b3 = 0.0f, v_b3 = 0.0f;

    int32_t *perm = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    float *probs_eval = (float *)malloc((size_t)n * sizeof(float));
    float *X_b = (float *)malloc((size_t)batch_size * D_IN * sizeof(float));
    float *Z1_b = (float *)malloc((size_t)batch_size * H1 * sizeof(float));
    float *H1_b = (float *)malloc((size_t)batch_size * H1 * sizeof(float));
    float *Z2_b = (float *)malloc((size_t)batch_size * H2 * sizeof(float));
    float *H2_b = (float *)malloc((size_t)batch_size * H2 * sizeof(float));
    float *dX_b = (float *)malloc((size_t)batch_size * D_IN * sizeof(float));

    if (!m_ent || !v_ent || !g_ent || !m_ng || !v_ng || !g_ng ||
        !m_rel || !v_rel || !g_rel || !m_in || !v_in || !g_in ||
        !m_w1 || !v_w1 || !g_w1 || !m_w2 || !v_w2 || !g_w2 ||
        !perm || !probs_eval || !X_b || !Z1_b || !H1_b || !Z2_b || !H2_b || !dX_b) {
        free(m_ent); free(v_ent); free(g_ent); free(m_ng); free(v_ng); free(g_ng);
        free(m_rel); free(v_rel); free(g_rel); free(m_in); free(v_in); free(g_in);
        free(m_w1); free(v_w1); free(g_w1); free(m_w2); free(v_w2); free(g_w2);
        free(perm); free(probs_eval); free(X_b); free(Z1_b); free(H1_b); free(Z2_b); free(H2_b); free(dX_b);
        return -2;
    }

    for (int32_t i = 0; i < n; i++) perm[i] = i;
    uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    const float beta1 = 0.9f, beta2 = 0.999f;
    int32_t step = 0;
    uint8_t touched_ent[N_ENT];
    uint8_t touched_ng[N_NGRAM];
    void (*prev_sig)(int) = signal(SIGINT, _c_sigint_handler);

    for (int32_t ep = 0; ep < epochs; ep++) {
        if (g_stop_requested) break;
        float cos_t = (epochs > 1) ? ((float)ep / (float)(epochs - 1)) : 1.0f;
        float lr_ep = lr * (0.20f + 0.80f * 0.5f * (1.0f + cosf(3.14159265f * cos_t)));

        for (int32_t i = n - 1; i > 0; i--) {
            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            uint64_t j = (rng_state * 0x2545F4914F6CDD1DULL) % (uint64_t)(i + 1);
            int32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }

        double ep_loss_sum = 0.0;
        int32_t ep_correct = 0;

        for (int32_t start = 0; start < n; start += batch_size) {
            if (g_stop_requested) break;
            int32_t bs = n - start;
            if (bs > batch_size) bs = batch_size;
            step++;

            memset(g_ent, 0, sz_ent * sizeof(float));
            memset(g_ng, 0, sz_ng * sizeof(float));
            memset(g_rel, 0, sz_rel * sizeof(float));
            memset(g_in, 0, sz_in * sizeof(float));
            memset(g_w1, 0, sz_w1 * sizeof(float));
            memset(g_b1, 0, sizeof(g_b1));
            memset(g_w2, 0, sz_w2 * sizeof(float));
            memset(g_b2, 0, sizeof(g_b2));
            memset(g_w3, 0, sizeof(g_w3));
            memset(touched_ent, 0, sizeof(touched_ent));
            memset(touched_ng, 0, sizeof(touched_ng));
            float g_b3 = 0.0f;

            for (int32_t bi = 0; bi < bs; bi++) {
                int32_t si = perm[start + bi];
                float *x = X_b + ((size_t)bi * D_IN);
                build_sample_vec(entity_emb, ngram_emb, s_eid[si], s_grams, s_off[si], s_off[si + 1], x);
                const float *rrow = rel_emb + ((size_t)r_idx[si] * D_EMB);
                const float *irow = intent_emb + ((size_t)in_idx[si] * D_EMB);
                for (int d = 0; d < D_EMB; d++) x[D_EMB + d] = rrow[d] + 0.5f * irow[d];
                build_sample_vec(entity_emb, ngram_emb, o_eid[si], o_grams, o_off[si], o_off[si + 1], x + 2 * D_EMB);

                /* Sequential SIMD-friendly forward pass: W1 */
                float *z1 = Z1_b + ((size_t)bi * H1);
                float *h1 = H1_b + ((size_t)bi * H1);
                memcpy(z1, b1, sizeof(float) * H1);
                for (int k = 0; k < D_IN; k++) {
                    float xk = x[k];
                    const float *wrow = W1 + ((size_t)k * H1);
                    for (int j = 0; j < H1; j++) z1[j] += xk * wrow[j];
                }
                for (int j = 0; j < H1; j++) {
                    float v = z1[j];
                    h1[j] = (v > 0.0f) ? v : (0.1f * v);
                }

                /* Sequential SIMD-friendly forward pass: W2 */
                float *z2 = Z2_b + ((size_t)bi * H2);
                float *h2 = H2_b + ((size_t)bi * H2);
                memcpy(z2, b2, sizeof(float) * H2);
                for (int k = 0; k < H1; k++) {
                    float hk = h1[k];
                    const float *wrow = W2 + ((size_t)k * H2);
                    for (int j = 0; j < H2; j++) z2[j] += hk * wrow[j];
                }
                for (int j = 0; j < H2; j++) {
                    float v = z2[j];
                    h2[j] = (v > 0.0f) ? v : (0.1f * v);
                }

                float logit = b3[0];
                for (int k = 0; k < H2; k++) logit += h2[k] * W3[k];
                float p = fast_sigmoid(logit);
                float y = y_all[si];
                float p_clip = (p < 1e-6f) ? 1e-6f : ((p > 1.0f - 1e-6f) ? (1.0f - 1e-6f) : p);
                ep_loss_sum -= (double)(y * logf(p_clip) + (1.0f - y) * logf(1.0f - p_clip));
                if ((p >= 0.5f) == (y >= 0.5f)) ep_correct++;

                float d_logit = (p - y) / (float)bs;

                g_b3 += d_logit;
                float d_h2[H2];
                for (int k = 0; k < H2; k++) {
                    g_w3[k] += h2[k] * d_logit;
                    d_h2[k] = d_logit * W3[k];
                }

                float d_z2[H2];
                for (int j = 0; j < H2; j++) {
                    d_z2[j] = d_h2[j] * ((z2[j] > 0.0f) ? 1.0f : 0.1f);
                    g_b2[j] += d_z2[j];
                }
                for (int k = 0; k < H1; k++) {
                    float hk = h1[k];
                    for (int j = 0; j < H2; j++) g_w2[k * H2 + j] += hk * d_z2[j];
                }

                float d_z1[H1];
                for (int k = 0; k < H1; k++) {
                    float acc = 0.0f;
                    for (int j = 0; j < H2; j++) acc += d_z2[j] * W2[k * H2 + j];
                    float dz = acc * ((z1[k] > 0.0f) ? 1.0f : 0.1f);
                    d_z1[k] = dz;
                    g_b1[k] += dz;
                }

                for (int k = 0; k < D_IN; k++) {
                    float xk = x[k];
                    float acc = 0.0f;
                    for (int j = 0; j < H1; j++) {
                        g_w1[k * H1 + j] += xk * d_z1[j];
                        acc += d_z1[j] * W1[k * H1 + j];
                    }
                    dX_b[(size_t)bi * D_IN + k] = acc;
                }
            }

            for (int32_t bi = 0; bi < bs; bi++) {
                int32_t si = perm[start + bi];
                const float *dx = dX_b + ((size_t)bi * D_IN);
                const float *d_s = dx;
                const float *d_ctx = dx + D_EMB;
                const float *d_o = dx + 2 * D_EMB;

                float *gr = g_rel + ((size_t)r_idx[si] * D_EMB);
                float *gi = g_in + ((size_t)in_idx[si] * D_EMB);
                for (int d = 0; d < D_EMB; d++) { gr[d] += d_ctx[d]; gi[d] += 0.5f * d_ctx[d]; }

                int32_t seid = s_eid[si];
                int32_t s_cnt = s_off[si + 1] - s_off[si];
                float w_gs = (seid >= 0 && seid < N_ENT) ? (0.35f / (float)(s_cnt > 0 ? s_cnt : 1)) : (1.0f / (float)(s_cnt > 0 ? s_cnt : 1));
                if (seid >= 0 && seid < N_ENT) {
                    touched_ent[seid] = 1;
                    float *ge = g_ent + ((size_t)seid * D_EMB);
                    for (int d = 0; d < D_EMB; d++) ge[d] += 0.65f * d_s[d];
                }
                for (int32_t g = s_off[si]; g < s_off[si + 1]; g++) {
                    int32_t gid = s_grams[g];
                    touched_ng[gid] = 1;
                    float *gn = g_ng + ((size_t)gid * D_EMB);
                    for (int d = 0; d < D_EMB; d++) gn[d] += w_gs * d_s[d];
                }

                int32_t oeid = o_eid[si];
                int32_t o_cnt = o_off[si + 1] - o_off[si];
                float w_go = (oeid >= 0 && oeid < N_ENT) ? (0.35f / (float)(o_cnt > 0 ? o_cnt : 1)) : (1.0f / (float)(o_cnt > 0 ? o_cnt : 1));
                if (oeid >= 0 && oeid < N_ENT) {
                    touched_ent[oeid] = 1;
                    float *ge = g_ent + ((size_t)oeid * D_EMB);
                    for (int d = 0; d < D_EMB; d++) ge[d] += 0.65f * d_o[d];
                }
                for (int32_t g = o_off[si]; g < o_off[si + 1]; g++) {
                    int32_t gid = o_grams[g];
                    touched_ng[gid] = 1;
                    float *gn = g_ng + ((size_t)gid * D_EMB);
                    for (int d = 0; d < D_EMB; d++) gn[d] += w_go * d_o[d];
                }
            }

            float bc1 = 1.0f - powf(beta1, (float)step);
            float bc2 = 1.0f - powf(beta2, (float)step);
            adam_update(W1, g_w1, m_w1, v_w1, sz_w1, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
            adam_update(b1, g_b1, m_b1, v_b1, H1, lr_ep, beta1, beta2, bc1, bc2, 0.0f);
            adam_update(W2, g_w2, m_w2, v_w2, sz_w2, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
            adam_update(b2, g_b2, m_b2, v_b2, H2, lr_ep, beta1, beta2, bc1, bc2, 0.0f);
            adam_update(W3, g_w3, m_w3, v_w3, sz_w3, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
            adam_update(b3, &g_b3, &m_b3, &v_b3, 1, lr_ep, beta1, beta2, bc1, bc2, 0.0f);
            for (int32_t r = 0; r < N_ENT; r++) {
                if (touched_ent[r]) {
                    size_t off = (size_t)r * D_EMB;
                    adam_update(entity_emb + off, g_ent + off, m_ent + off, v_ent + off, D_EMB, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
                }
            }
            for (int32_t r = 0; r < N_NGRAM; r++) {
                if (touched_ng[r]) {
                    size_t off = (size_t)r * D_EMB;
                    adam_update(ngram_emb + off, g_ng + off, m_ng + off, v_ng + off, D_EMB, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
                }
            }
            adam_update(rel_emb, g_rel, m_rel, v_rel, sz_rel, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
            adam_update(intent_emb, g_in, m_in, v_in, sz_in, lr_ep, beta1, beta2, bc1, bc2, l2_reg);
        }
        if (g_stop_requested) break;

        out_epoch_losses[ep] = (float)(ep_loss_sum / (double)n);
        out_epoch_accs[ep] = (float)ep_correct / (float)n;
        if (on_epoch) {
            on_epoch(ep + 1, out_epoch_losses[ep], out_epoch_accs[ep]);
        }
    }

    if (out_total_steps) *out_total_steps = step;
    signal(SIGINT, prev_sig);

    free(m_ent); free(v_ent); free(g_ent); free(m_ng); free(v_ng); free(g_ng);
    free(m_rel); free(v_rel); free(g_rel); free(m_in); free(v_in); free(g_in);
    free(m_w1); free(v_w1); free(g_w1); free(m_w2); free(v_w2); free(g_w2);
    free(perm); free(probs_eval); free(X_b); free(Z1_b); free(H1_b); free(Z2_b); free(H2_b); free(dX_b);
    return 0;
}

/*
 * ============================================================================
 * English Character-Level Neural Language Model Head (15,240 params inside 150K)
 * ============================================================================
 */
static void lm_forward_one(
    const int32_t *ctx4,
    const float *cond_vec,
    const float *char_emb,
    const float *lm_W1, const float *lm_b1,
    const float *lm_W2, const float *lm_b2,
    float *out_probs,
    float *out_z1,
    float *out_h1,
    float *out_x
) {
    float x[LM_IN];
    for (int c = 0; c < LM_CTX; c++) {
        const float *ce = char_emb + ((size_t)ctx4[c] * LM_CHAR_D);
        memcpy(x + c * LM_CHAR_D, ce, LM_CHAR_D * sizeof(float));
    }
    memcpy(x + LM_CTX * LM_CHAR_D, cond_vec, D_EMB * sizeof(float));
    if (out_x) memcpy(out_x, x, sizeof(x));

    float h1[LM_H];
    for (int j = 0; j < LM_H; j++) {
        float sum = lm_b1[j];
        for (int k = 0; k < LM_IN; k++) sum += x[k] * lm_W1[k * LM_H + j];
        if (out_z1) out_z1[j] = sum;
        h1[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        if (out_h1) out_h1[j] = h1[j];
    }

    float max_l = -1e30f;
    float logits[LM_VOCAB];
    for (int v = 0; v < LM_VOCAB; v++) {
        float sum = lm_b2[v];
        for (int k = 0; k < LM_H; k++) sum += h1[k] * lm_W2[k * LM_VOCAB + v];
        logits[v] = sum;
        if (sum > max_l) max_l = sum;
    }
    float denom = 0.0f;
    for (int v = 0; v < LM_VOCAB; v++) {
        float e = expf(logits[v] - max_l);
        out_probs[v] = e;
        denom += e;
    }
    float inv = 1.0f / denom;
    for (int v = 0; v < LM_VOCAB; v++) out_probs[v] *= inv;
}

int pi_nn_train_lm(
    int32_t n_windows,
    int32_t epochs,
    int32_t batch_size,
    float lr,
    const int32_t *ctx_all,       /* n_windows * 4 */
    const int32_t *target_all,    /* n_windows */
    const float *cond_vecs,       /* n_windows * D_EMB */
    float *char_emb,
    float *lm_W1, float *lm_b1,
    float *lm_W2, float *lm_b2,
    float *out_init_loss,
    float *out_final_loss
) {
    if (n_windows <= 0 || epochs <= 0) return -1;
    if (batch_size <= 0) batch_size = 64;

    size_t sz_ce = LM_VOCAB * LM_CHAR_D;
    size_t sz_w1 = LM_IN * LM_H;
    size_t sz_w2 = LM_H * LM_VOCAB;

    float *m_ce = (float *)calloc(sz_ce, sizeof(float));
    float *v_ce = (float *)calloc(sz_ce, sizeof(float));
    float *g_ce = (float *)calloc(sz_ce, sizeof(float));
    float *m_w1 = (float *)calloc(sz_w1, sizeof(float));
    float *v_w1 = (float *)calloc(sz_w1, sizeof(float));
    float *g_w1 = (float *)calloc(sz_w1, sizeof(float));
    float m_b1[LM_H] = {0}, v_b1[LM_H] = {0}, g_b1[LM_H] = {0};
    float *m_w2 = (float *)calloc(sz_w2, sizeof(float));
    float *v_w2 = (float *)calloc(sz_w2, sizeof(float));
    float *g_w2 = (float *)calloc(sz_w2, sizeof(float));
    float m_b2[LM_VOCAB] = {0}, v_b2[LM_VOCAB] = {0}, g_b2[LM_VOCAB] = {0};
    int32_t *perm = (int32_t *)malloc((size_t)n_windows * sizeof(int32_t));

    if (!m_ce || !v_ce || !g_ce || !m_w1 || !v_w1 || !g_w1 || !m_w2 || !v_w2 || !g_w2 || !perm) {
        free(m_ce); free(v_ce); free(g_ce);
        free(m_w1); free(v_w1); free(g_w1);
        free(m_w2); free(v_w2); free(g_w2);
        free(perm);
        return -2;
    }

    /* Evaluate initial loss */
    double loss_sum = 0.0;
    float probs[LM_VOCAB];
    for (int32_t i = 0; i < n_windows; i++) {
        lm_forward_one(ctx_all + (size_t)i * LM_CTX, cond_vecs + (size_t)i * D_EMB,
                       char_emb, lm_W1, lm_b1, lm_W2, lm_b2, probs, NULL, NULL, NULL);
        float p = probs[target_all[i]];
        if (p < 1e-6f) p = 1e-6f;
        loss_sum -= (double)logf(p);
    }
    if (out_init_loss) *out_init_loss = (float)(loss_sum / (double)n_windows);

    for (int32_t i = 0; i < n_windows; i++) perm[i] = i;
    uint64_t rng = 0x517cc1b727220a95ULL;
    const float beta1 = 0.9f, beta2 = 0.999f;
    int32_t step = 0;

    for (int32_t ep = 0; ep < epochs; ep++) {
        if (g_stop_requested) break;
        for (int32_t i = n_windows - 1; i > 0; i--) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t j = (rng * 0x2545F4914F6CDD1DULL) % (uint64_t)(i + 1);
            int32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        for (int32_t start = 0; start < n_windows; start += batch_size) {
            if (g_stop_requested) break;
            int32_t bs = n_windows - start;
            if (bs > batch_size) bs = batch_size;
            step++;

            memset(g_ce, 0, sz_ce * sizeof(float));
            memset(g_w1, 0, sz_w1 * sizeof(float));
            memset(g_b1, 0, sizeof(g_b1));
            memset(g_w2, 0, sz_w2 * sizeof(float));
            memset(g_b2, 0, sizeof(g_b2));

            for (int32_t bi = 0; bi < bs; bi++) {
                int32_t si = perm[start + bi];
                const int32_t *ctx = ctx_all + (size_t)si * LM_CTX;
                float z1[LM_H], h1[LM_H], x[LM_IN];
                lm_forward_one(ctx, cond_vecs + (size_t)si * D_EMB,
                               char_emb, lm_W1, lm_b1, lm_W2, lm_b2, probs, z1, h1, x);

                float inv_bs = 1.0f / (float)bs;
                int32_t tgt = target_all[si];
                float d_logits[LM_VOCAB];
                for (int v = 0; v < LM_VOCAB; v++) {
                    float dl = (probs[v] - (v == tgt ? 1.0f : 0.0f)) * inv_bs;
                    d_logits[v] = dl;
                    g_b2[v] += dl;
                }
                for (int k = 0; k < LM_H; k++) {
                    float hk = h1[k];
                    for (int v = 0; v < LM_VOCAB; v++) {
                        g_w2[k * LM_VOCAB + v] += hk * d_logits[v];
                    }
                }
                float d_z1[LM_H];
                for (int k = 0; k < LM_H; k++) {
                    float acc = 0.0f;
                    for (int v = 0; v < LM_VOCAB; v++) acc += d_logits[v] * lm_W2[k * LM_VOCAB + v];
                    float dz = acc * ((z1[k] > 0.0f) ? 1.0f : 0.1f);
                    d_z1[k] = dz;
                    g_b1[k] += dz;
                }
                for (int k = 0; k < LM_IN; k++) {
                    float xk = x[k];
                    float acc = 0.0f;
                    for (int j = 0; j < LM_H; j++) {
                        g_w1[k * LM_H + j] += xk * d_z1[j];
                        acc += d_z1[j] * lm_W1[k * LM_H + j];
                    }
                    if (k < LM_CTX * LM_CHAR_D) {
                        int c = k / LM_CHAR_D;
                        int d = k % LM_CHAR_D;
                        g_ce[(size_t)ctx[c] * LM_CHAR_D + d] += acc;
                    }
                }
            }

            float bc1 = 1.0f - powf(beta1, (float)step);
            float bc2 = 1.0f - powf(beta2, (float)step);
            adam_update(lm_W1, g_w1, m_w1, v_w1, sz_w1, lr, beta1, beta2, bc1, bc2, 1e-5f);
            adam_update(lm_b1, g_b1, m_b1, v_b1, LM_H, lr, beta1, beta2, bc1, bc2, 0.0f);
            adam_update(lm_W2, g_w2, m_w2, v_w2, sz_w2, lr, beta1, beta2, bc1, bc2, 1e-5f);
            adam_update(lm_b2, g_b2, m_b2, v_b2, LM_VOCAB, lr, beta1, beta2, bc1, bc2, 0.0f);
            adam_update(char_emb, g_ce, m_ce, v_ce, sz_ce, lr, beta1, beta2, bc1, bc2, 1e-5f);
        }
    }

    loss_sum = 0.0;
    for (int32_t i = 0; i < n_windows; i++) {
        lm_forward_one(ctx_all + (size_t)i * LM_CTX, cond_vecs + (size_t)i * D_EMB,
                       char_emb, lm_W1, lm_b1, lm_W2, lm_b2, probs, NULL, NULL, NULL);
        float p = probs[target_all[i]];
        if (p < 1e-6f) p = 1e-6f;
        loss_sum -= (double)logf(p);
    }
    if (out_final_loss) *out_final_loss = (float)(loss_sum / (double)n_windows);

    free(m_ce); free(v_ce); free(g_ce);
    free(m_w1); free(v_w1); free(g_w1);
    free(m_w2); free(v_w2); free(g_w2);
    free(perm);
    return 0;
}

int pi_nn_generate_text(
    const int32_t *init_ctx4,
    const float *cond_vec,
    const float *char_emb,
    const float *lm_W1, const float *lm_b1,
    const float *lm_W2, const float *lm_b2,
    int32_t max_chars,
    char *out_buf
) {
    if (!out_buf || max_chars <= 0) return -1;
    int32_t ctx[LM_CTX];
    for (int i = 0; i < LM_CTX; i++) ctx[i] = init_ctx4[i];
    float probs[LM_VOCAB];
    int32_t len = 0;

    for (int32_t step = 0; step < max_chars; step++) {
        lm_forward_one(ctx, cond_vec, char_emb, lm_W1, lm_b1, lm_W2, lm_b2, probs, NULL, NULL, NULL);
        /* Suppress noisy non-prose characters & double spaces */
        char prev_ch = (len > 0) ? out_buf[len - 1] : (char)(ctx[LM_CTX - 1] + 32);
        if (prev_ch == ' ') {
            probs[0] = 0.0f; /* no double space */
        }
        if (len < 12) {
            probs['.' - 32] *= 0.05f; /* avoid premature period */
            probs[95] *= 0.05f;       /* avoid premature EOS */
        }
        for (int v = 0; v < 95; v++) {
            char c = (char)(v + 32);
            if ((c >= '0' && c <= '9') || c == '[' || c == ']' || c == '(' || c == ')' || c == '/' || c == ';') {
                probs[v] *= 0.12f;
            }
            /* Prevent mid-word uppercase jumps */
            if (c >= 'A' && c <= 'Z' && prev_ch >= 'a' && prev_ch <= 'z') {
                probs[v] *= 0.05f;
            }
        }
        /* Penalize repeating 3-char suffix cycles inside generated buffer */
        if (len >= 6) {
            for (int p_i = 0; p_i <= len - 4; p_i++) {
                if (out_buf[p_i] == (char)(ctx[1] + 32) &&
                    out_buf[p_i + 1] == (char)(ctx[2] + 32) &&
                    out_buf[p_i + 2] == (char)(ctx[3] + 32)) {
                    int rep_v = (int)(unsigned char)out_buf[p_i + 3] - 32;
                    if (rep_v >= 0 && rep_v < 95) probs[rep_v] *= 0.10f;
                }
            }
        }
        int32_t best_v = 0;
        float best_p = -1.0f;
        for (int v = 0; v < LM_VOCAB; v++) {
            if (probs[v] > best_p) {
                best_p = probs[v];
                best_v = v;
            }
        }
        if (best_v == 95) break; /* EOS */
        char ch = (char)(best_v + 32);
        out_buf[len++] = ch;
        for (int i = 0; i < LM_CTX - 1; i++) ctx[i] = ctx[i + 1];
        ctx[LM_CTX - 1] = best_v;
        if (ch == '.' && len >= 18) break;
    }
    /* Trim trailing incomplete word if we hit max_chars without a period */
    if (len == max_chars && len > 12 && out_buf[len - 1] != '.') {
        int32_t cut = len - 1;
        while (cut > 10 && out_buf[cut] != ' ') cut--;
        if (cut > 10) {
            out_buf[cut] = '.';
            len = cut + 1;
        }
    }
    out_buf[len] = '\0';
    return len;
}

/*
 * ============================================================================
 * ~200K Brain-Like Talking Plastic Module (198,644 params):
 *   - hebb_W      : 384 x 212 = 81,408  (sensory projection into 212 neurons)
 *   - hebb_proj   : 212 x 212 = 44,944  (lateral neuron-to-neuron talking matrix)
 *   - neuro_mod   : 212 x 212 = 44,944  (dopaminergic attention & efficiency gate)
 *   - synaptic_tag: 128 x 212 = 27,136  (consolidation readout -> H2=128)
 *   - homeostasis :       212 =    212  (firing threshold / metabolic budget)
 *   Total plastic = 198,644 params (~200K)
 *
 *   Mechanism:
 *     1. k-Winner-Take-All (k-WTA, K_ACTIVE=48) selects the most efficient neurons.
 *     2. 2-round recurrent lateral message passing lets winning neurons talk.
 *     3. Dynamic slow-vs-plastic efficiency arbitration picks the sharper pathway.
 * ============================================================================
 */
#define P_DIM    212
#define P_TAG_H  H2
#define K_ACTIVE 48

static void select_top_k_mask(const float *vec, int32_t dim, int32_t k_keep, uint8_t *out_mask, int32_t *out_idx) {
    /* Partial selection of top-k_keep neurons by |activation| for metabolic efficiency */
    uint8_t used[P_DIM];
    memset(used, 0, (size_t)dim);
    memset(out_mask, 0, (size_t)dim);
    for (int32_t step = 0; step < k_keep; step++) {
        int32_t best_j = -1;
        float best_val = -1.0f;
        for (int32_t j = 0; j < dim; j++) {
            if (used[j]) continue;
            float av = fabsf(vec[j]);
            if (av > best_val) {
                best_val = av;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        used[best_j] = 1;
        out_mask[best_j] = 1;
        if (out_idx) out_idx[step] = best_j;
    }
}

static void plastic_forward_one(
    const float *x,             /* D_IN = 384 */
    const float *hebb_W,        /* 384 x 212 */
    const float *hebb_proj,     /* 212 x 212 */
    const float *neuro_mod,     /* 212 x 212 */
    const float *synaptic_tag,  /* 128 x 212 */
    const float *homeostasis,   /* 212 */
    const float *W3,            /* 128 */
    float *out_pre_act,         /* 212 (optional) */
    float *out_post_act,        /* 212 (optional) */
    float *out_tag_act,         /* 128 (optional) */
    uint8_t *out_active_mask,   /* 212 (optional) */
    float *out_logit
) {
    float pre[P_DIM];
    for (int j = 0; j < P_DIM; j++) {
        float sum = -homeostasis[j];
        for (int k = 0; k < D_IN; k++) sum += x[k] * hebb_W[(size_t)k * P_DIM + j];
        pre[j] = tanhf(sum);
    }

    uint8_t mask[P_DIM];
    int32_t active_idx[K_ACTIVE];
    select_top_k_mask(pre, P_DIM, K_ACTIVE, mask, active_idx);

    float state[P_DIM];
    for (int j = 0; j < P_DIM; j++) {
        state[j] = mask[j] ? pre[j] : 0.0f;
    }

    /* 2 rounds of neuron-to-neuron talking among winning active neurons */
    float next_state[P_DIM];
    for (int round = 0; round < 2; round++) {
        for (int j = 0; j < P_DIM; j++) {
            float msg = 0.0f;
            float mod = 0.0f;
            for (int ai = 0; ai < K_ACTIVE; ai++) {
                int k = active_idx[ai];
                float sk = state[k];
                msg += sk * hebb_proj[(size_t)k * P_DIM + j];
                mod += sk * neuro_mod[(size_t)k * P_DIM + j];
            }
            float gate = fast_sigmoid(mod);
            next_state[j] = tanhf(0.60f * state[j] + 0.80f * msg * gate);
        }
        select_top_k_mask(next_state, P_DIM, K_ACTIVE, mask, active_idx);
        for (int j = 0; j < P_DIM; j++) {
            state[j] = mask[j] ? next_state[j] : 0.0f;
        }
    }

    float tag_h[P_TAG_H];
    float logit = 0.0f;
    for (int t = 0; t < P_TAG_H; t++) {
        float s = 0.0f;
        for (int ai = 0; ai < K_ACTIVE; ai++) {
            int j = active_idx[ai];
            s += synaptic_tag[(size_t)t * P_DIM + j] * state[j];
        }
        tag_h[t] = (s > 0.0f) ? s : (0.1f * s);
        logit += tag_h[t] * W3[t];
    }

    if (out_pre_act) memcpy(out_pre_act, pre, sizeof(pre));
    if (out_post_act) memcpy(out_post_act, state, sizeof(state));
    if (out_tag_act) memcpy(out_tag_act, tag_h, sizeof(tag_h));
    if (out_active_mask) memcpy(out_active_mask, mask, sizeof(mask));
    if (out_logit) *out_logit = logit;
}

int pi_nn_score_batch_brain(
    int32_t n,
    const float *entity_emb,
    const float *ngram_emb,
    const float *rel_emb,
    const float *intent_emb,
    const float *W1, const float *b1,
    const float *W2, const float *b2,
    const float *W3, const float *b3,
    const float *hebb_W,
    const float *hebb_proj,
    const float *neuro_mod,
    const float *synaptic_tag,
    const float *homeostasis,
    float plastic_gain,
    const int32_t *s_eid,
    const int32_t *s_grams,
    const int32_t *s_off,
    const int32_t *o_eid,
    const int32_t *o_grams,
    const int32_t *o_off,
    const int32_t *r_idx,
    const int32_t *in_idx,
    float *out_probs
) {
    if (n <= 0) return 0;
    float x[D_IN];
    float h1[H1];
    float h2[H2];

    for (int32_t i = 0; i < n; i++) {
        build_sample_vec(entity_emb, ngram_emb, s_eid[i], s_grams, s_off[i], s_off[i + 1], x);
        const float *rrow = rel_emb + ((size_t)r_idx[i] * D_EMB);
        const float *irow = intent_emb + ((size_t)in_idx[i] * D_EMB);
        for (int d = 0; d < D_EMB; d++) x[D_EMB + d] = rrow[d] + 0.5f * irow[d];
        build_sample_vec(entity_emb, ngram_emb, o_eid[i], o_grams, o_off[i], o_off[i + 1], x + 2 * D_EMB);

        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int k = 0; k < D_IN; k++) sum += x[k] * W1[(size_t)k * H1 + j];
            h1[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        }
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int k = 0; k < H1; k++) sum += h1[k] * W2[(size_t)k * H2 + j];
            h2[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        }
        float slow_logit = b3[0];
        for (int k = 0; k < H2; k++) slow_logit += h2[k] * W3[k];

        float plastic_logit = 0.0f;
        if (plastic_gain > 0.0f) {
            plastic_forward_one(
                x, hebb_W, hebb_proj, neuro_mod, synaptic_tag, homeostasis, W3,
                NULL, NULL, NULL, NULL, &plastic_logit
            );
        }
        /* Efficiency-gated arbitration: boost whichever pathway has sharper margin */
        float eff_gain = plastic_gain;
        if (fabsf(plastic_logit) > fabsf(slow_logit) + 0.25f) {
            eff_gain *= 1.35f;
        }
        out_probs[i] = fast_sigmoid(slow_logit + eff_gain * plastic_logit);
    }
    return 0;
}

/*
 * Sparse Winner-Take-All Three-Factor Hebbian + Homeostatic Scaling (< 1 ms).
 * Only the K_ACTIVE talking neurons update their synapses on each experience.
 */
int pi_nn_plastic_adapt(
    int32_t n,
    float eta_fast,
    float decay,
    float plastic_gain,
    const float *entity_emb,
    const float *ngram_emb,
    const float *rel_emb,
    const float *intent_emb,
    const float *W1, const float *b1,
    const float *W2, const float *b2,
    const float *W3, const float *b3,
    float *hebb_W,
    float *hebb_proj,
    float *neuro_mod,
    float *synaptic_tag,
    float *homeostasis,
    const int32_t *s_eid,
    const int32_t *s_grams,
    const int32_t *s_off,
    const int32_t *o_eid,
    const int32_t *o_grams,
    const int32_t *o_off,
    const int32_t *r_idx,
    const int32_t *in_idx,
    const float *targets,
    float *out_mean_delta
) {
    if (n <= 0) return 0;
    float x[D_IN];
    float h1[H1], h2[H2];
    float pre[P_DIM], post[P_DIM], tag_h[P_TAG_H];
    uint8_t mask[P_DIM];
    double delta_acc = 0.0;

    for (int32_t i = 0; i < n; i++) {
        build_sample_vec(entity_emb, ngram_emb, s_eid[i], s_grams, s_off[i], s_off[i + 1], x);
        const float *rrow = rel_emb + ((size_t)r_idx[i] * D_EMB);
        const float *irow = intent_emb + ((size_t)in_idx[i] * D_EMB);
        for (int d = 0; d < D_EMB; d++) x[D_EMB + d] = rrow[d] + 0.5f * irow[d];
        build_sample_vec(entity_emb, ngram_emb, o_eid[i], o_grams, o_off[i], o_off[i + 1], x + 2 * D_EMB);

        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int k = 0; k < D_IN; k++) sum += x[k] * W1[(size_t)k * H1 + j];
            h1[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        }
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int k = 0; k < H1; k++) sum += h1[k] * W2[(size_t)k * H2 + j];
            h2[j] = (sum > 0.0f) ? sum : (0.1f * sum);
        }
        float slow_logit = b3[0];
        for (int k = 0; k < H2; k++) slow_logit += h2[k] * W3[k];

        float plastic_logit = 0.0f;
        plastic_forward_one(
            x, hebb_W, hebb_proj, neuro_mod, synaptic_tag, homeostasis, W3,
            pre, post, tag_h, mask, &plastic_logit
        );
        float pred = fast_sigmoid(slow_logit + plastic_gain * plastic_logit);
        float surprise = targets[i] - pred;
        float step_eta = eta_fast * surprise;
        delta_acc += fabs((double)step_eta);

        /* 1) Update synaptic_tag (128 x 212) for active consensus neurons */
        for (int t = 0; t < P_TAG_H; t++) {
            float d_t = step_eta * W3[t];
            for (int j = 0; j < P_DIM; j++) {
                if (!mask[j]) continue;
                size_t idx = (size_t)t * P_DIM + j;
                float w = synaptic_tag[idx];
                synaptic_tag[idx] = (1.0f - decay) * w + d_t * post[j];
            }
        }

        /* 2) Update talking matrix hebb_proj (212 x 212) & neuro_mod among co-active neurons */
        for (int k = 0; k < P_DIM; k++) {
            if (!mask[k]) continue;
            float pk = pre[k];
            for (int j = 0; j < P_DIM; j++) {
                if (!mask[j]) continue;
                float pj = post[j];
                size_t idx = (size_t)k * P_DIM + j;
                float hp = hebb_proj[idx];
                hebb_proj[idx] = (1.0f - decay) * hp + step_eta * (pk * pj - pj * pj * hp);
                float nm = neuro_mod[idx];
                neuro_mod[idx] = (1.0f - decay) * nm + 0.5f * step_eta * pk * pj;
            }
        }

        /* 3) Update sensory weights hebb_W (384 x 212) + homeostatic firing threshold */
        for (int j = 0; j < P_DIM; j++) {
            if (mask[j]) {
                float pj = pre[j];
                for (int k = 0; k < D_IN; k++) {
                    size_t idx = (size_t)k * P_DIM + j;
                    float hw = hebb_W[idx];
                    hebb_W[idx] = (1.0f - decay) * hw + 0.35f * step_eta * x[k] * pj;
                }
            }
            homeostasis[j] = (1.0f - decay) * homeostasis[j] + 0.05f * eta_fast * (fabsf(pre[j]) - 0.25f);
        }
    }

    if (out_mean_delta) *out_mean_delta = (float)(delta_acc / (double)n);
    return 0;
}
