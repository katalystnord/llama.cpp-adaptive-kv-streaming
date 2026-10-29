// Time ggml CPU flash attention in the split's shape: one query row, 16 heads over 4 KV heads of 256,
// q8_0 K and q4_0 V in token-major rows (the host store layout), with a zero mask and the LSE output.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-fa-lse.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    const int64_t tokens = argc > 1 ? atoll(argv[1]) : 512;
    const int threads = argc > 2 ? atoi(argv[2]) : 4;
    const int reps = argc > 3 ? atoi(argv[3]) : 20;
    const int64_t D = 256, H = 16, KVH = 4;
    const size_t krow = ggml_row_size(GGML_TYPE_Q8_0, D), vrow = ggml_row_size(GGML_TYPE_Q4_0, D);
    std::vector<uint8_t> K(tokens*KVH*krow), V(tokens*KVH*vrow);
    for (auto & b : K) b = rand(); for (auto & b : V) b = rand();
    // keep the q8_0/q4_0 scales finite: set every block's f16 scale to 0.01
    const ggml_fp16_t sc = ggml_fp32_to_fp16(0.01f);
    for (size_t i = 0; i < K.size(); i += 34) memcpy(&K[i], &sc, 2);
    for (size_t i = 0; i < V.size(); i += 18) memcpy(&V[i], &sc, 2);
    std::vector<float> Q(H*D), out(H*D), lse(H);
    for (auto & x : Q) x = (rand()/(float)RAND_MAX - 0.5f);
    std::vector<ggml_fp16_t> M(tokens, ggml_fp32_to_fp16(0.0f));
    ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
    ggml_threadpool * pool = ggml_threadpool_new(&tpp);
    std::vector<uint8_t> work;
    double best = 1e9, total = 0;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_init_params ip = {16*ggml_tensor_overhead() + ggml_graph_overhead_custom(8,false), nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H); q->data = Q.data();
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, tokens, KVH);
        k->nb[1] = KVH*krow; k->nb[2] = krow; k->nb[3] = KVH*krow*tokens; k->data = K.data();
        ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, D, tokens, KVH);
        v->nb[1] = KVH*vrow; v->nb[2] = vrow; v->nb[3] = KVH*vrow*tokens; v->data = V.data();
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tokens, 1); m->data = M.data();
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 0.0625f, 0, 0);
        fa->data = out.data();
        ggml_flash_attn_ext_set_lse(fa, lse.data());
        ggml_cgraph * g = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(g, fa);
        ggml_cplan plan = ggml_graph_plan(g, threads, pool);
        if (plan.work_size > work.size()) work.resize(plan.work_size);
        plan.work_data = work.data();
        auto t1 = std::chrono::steady_clock::now();
        ggml_graph_compute(g, &plan);
        auto t2 = std::chrono::steady_clock::now();
        ggml_free(ctx);
        const double ms = std::chrono::duration<double, std::milli>(t2-t0).count();
        if (r == 0) printf("first call %.3f ms (setup %.3f ms), work %zu bytes\n", ms, std::chrono::duration<double, std::milli>(t1-t0).count(), plan.work_size);
        else { best = std::min(best, ms); total += ms; }
    }
    const double bytes = double(tokens)*KVH*(krow+vrow);
    printf("tokens %lld threads %d: best %.3f ms, mean %.3f ms, %.2f GB/s (best), lse[0] %g out[0] %g\n", (long long)tokens, threads,
        best, total/(reps-1), bytes/(best*1e-3)/1e9, lse[0], out[0]);
    ggml_threadpool_free(pool);
}
