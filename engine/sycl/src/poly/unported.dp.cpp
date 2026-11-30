// sycl/src/poly/unported.dp.cpp - the strata::poly entry points the SYCL kernel layer does not have yet.
//
// The same arrangement as metal/src/poly/unported.cpp: a call that would need a kernel which is not here says
// what is missing instead of computing something else.  The list is generated from kernels.hpp, so it cannot
// drift from the contract; when a kernel lands in kernels.dp.cpp its stub is dropped from here.
#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

[[noreturn]] void unported(const char* what) {
    throw std::invalid_argument(std::string("SYCL has no ") + what + " yet");
}

}  // namespace
void hc_pre(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw, float* cur, int n_embd, int rows, float norm_eps, float hc_eps, int sinkhorn_iters, void* stream) { unported("hc_pre"); }
void hc_post(const float* x, const float* hcw, float* r, int n_embd, int rows, void* stream) { unported("hc_post"); }
void hc_mean(const float* r, float* y, int n_embd, int rows, void* stream) { unported("hc_mean"); }
void hc_head(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* y, int n_embd, int rows, float norm_eps, float hc_eps, void* stream) { unported("hc_head"); }
void kda_conv(const float* proj, float* state, const float* wq, const float* wk, const float* wv, float* out, int d_inner, int rows, void* stream, float* snap, size_t stride, int n_snap) { unported("kda_conv"); }
void kda_step(float* qkv, float* g1, const float* a, const float* beta, float* s, const float* g2, const float* o_norm, float* out, int head_dim, int n_head, int rows, float gate_lower_bound, float norm_eps, void* stream, float* snap, size_t stride, int n_snap) { unported("kda_step"); }
void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream) { unported("store_f16"); }
void store_f16_at(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring, void* stream) { unported("store_f16_at"); }
void dequant_int8_to_f16(const int8_t* code, const uint16_t* delta, uint16_t* out, int64_t n_blocks, void* stream) { unported("dequant_int8_to_f16"); }
bool probe_mma_layout() { unported("probe_mma_layout"); }
bool int8_tensor_cores() { unported("int8_tensor_cores"); }
void probe_mma_speed(double* mma_ms, double* dp4a_ms) { unported("probe_mma_speed"); }
void store_int8(const float* x, int8_t* code, uint16_t* delta, int n_kv, int head_dim, int64_t pos, int rows, void* stream) { unported("store_int8"); }
void store_int8_at(const float* x, int8_t* code, uint16_t* delta, int n_kv, int head_dim, int rows, const long long* at, int ring, void* stream) { unported("store_int8_at"); }
void store_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void* stream, size_t rs) { unported("store_q8"); }
void store_q8_at(const float* x, int8_t* codes, uint16_t* scales, int n, const long long* at, int rows, int ring, void* stream, size_t rs) { unported("store_q8_at"); }
void store_q8_rows(const float* x, const RowCaches& caches, int n, const long long* at, int rows, void* stream) { unported("store_q8_rows"); }
void store_q4(const float* x, block_q4_0* out, int n, int64_t pos, int rows, void* stream) { unported("store_q4"); }
void store_q4_at(const float* x, block_q4_0* out, int n, const long long* at, int rows, int ring, void* stream) { unported("store_q4_at"); }
void dequant_q4_to_q8(const block_q4_0* in, int8_t* codes, uint16_t* scales, int n, int rows, void* stream, const long long* at) { unported("dequant_q4_to_q8"); }
void dsa_attend(void* blas, const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride, int top_rows, int kpool, int64_t pos, int rows, int dense_rows, float* keys, float* score, int chunk, float* out, int rank, int n_head, float scale, void* stream) { unported("dsa_attend"); }
void idx_store(const float* key, const float* gate, float* ring, int ring_rows, int dim, int64_t pos, int rows, void* stream) { unported("idx_store"); }
void idx_pool(const float* ring, int ring_rows, float* pool, const float* ape, int dim, int kpool, int64_t pos, int rows, void* stream) { unported("idx_pool"); }
void idx_score(const float* q, const float* w, const float* pool, float* score, int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows, void* stream) { unported("idx_score"); }
void idx_score_batch(void* blas, const float* q, const float* w, const float* pool, float* score, int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows, float* work, size_t work_floats, void* stream) { unported("idx_score_batch"); }
void idx_select(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int kpool, int64_t pos, int rows, void* stream) { unported("idx_select"); }
void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream) { unported("swiglu_clamp"); }
void scale_expert_rows(const float* gate_up, float* out, int n, int rows, const ExpertScales* scales, void* stream) { unported("scale_expert_rows"); }
void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream, const ExpertScales* scales) { unported("swiglu_clamp_rows"); }
void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8, const ExpertScales* scales) { unported("situ_rows"); }
void swiglu_clamp_i8_rows(const float* gate_up, void* xq, int n, int rows, float limit, void* stream, const ExpertScales* scales) { unported("swiglu_clamp_i8_rows"); }
void geglu(const float* gate, const float* up, float* out, int n, void* stream) { unported("geglu"); }
void geglu_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales) { unported("geglu_rows"); }
void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream) { unported("expert_weights"); }
void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias, const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream) { unported("route_rows"); }
void far_plan(const void* const* slots, const void* const* far, const int32_t* ids, int rr, int n_expert, uint8_t* stage, size_t stride, void** tab, FarFetch* fetch, int* count, void* stream) { unported("far_plan"); }
void count_picks(const int32_t* ids, int rr, int n_expert, int32_t* uses, void* stream) { unported("count_picks"); }
void far_pull(const FarFetch* fetch, const int* count, int most, size_t bytes, void* stream) { unported("far_pull"); }
void bell_ring(const void* const* slots, const int32_t* ids, const float* w, int n_used, int skip_from, int layer, const float* x, float* hx, int n, ExpertBell* bell, uint32_t* seq, void* stream, int rows) { unported("bell_ring"); }
void bell_add(const ExpertBell* bell, const uint32_t* seq, const float* hy, float* acc, int n, void* stream) { unported("bell_add"); }
void bell_ack(ExpertBell* bell, uint32_t seq, void* stream) { unported("bell_ack"); }
void gather_pieces(const GatherPiece* pieces, int n, void* stream) { unported("gather_pieces"); }
void add_scaled(const ScaledRows& rows, int count, int n, void* stream) { unported("add_scaled"); }
void add_bias(const float* b, float* acc, int n, int rows, void* stream) { unported("add_bias"); }
void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot, float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq, const int32_t* axes, int sections, const long long* at) { unported("head_norm_rope"); }
bool attend_seqs_plan(AttnSeqs& seqs, float* score, size_t score_floats, int chunk, int dim, int n_head, int kv_heads) { unported("attend_seqs_plan"); }
void attend_seqs(const AttnSeqs& seqs, int dim, int n_head, int kv_heads, float scale, void* stream) { unported("attend_seqs"); }
void head_norm_rope_rows(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot, float theta_scale, int rows, float eps, void* stream, int sections, const long long* turns) { unported("head_norm_rope_rows"); }
void head_norm_rope_yarn(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot, float theta_scale, int64_t pos, int rows, float eps, void* stream, const RopeYarn& yarn, const long long* at) { unported("head_norm_rope_yarn"); }
void attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* score, int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window, int ring, bool whole, const long long* at, int room, size_t score_floats, Kvq8 kq8, Kvq8 vq8, const float* sinks, size_t part_floats, float* ml_out) { unported("attend"); }
void merge_attn_piece(float* acc_out, float* acc_ml, const float* piece_out, const float* piece_ml, int rows, int n_head, int dim, void* stream) { unported("merge_attn_piece"); }
size_t attend_split_floats(int chunk, int n_head, int max_rows, int dim) { unported("attend_split_floats"); }
void attend_batch(void* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* score, size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window, int ring, bool whole, Kvq8 kq8, Kvq8 vq8, uint16_t* kwork, uint16_t* vwork, size_t work_halves, const float* sinks, float* ml_out, const AttnBias* bias) { unported("attend_batch"); }
void attend_int8(const float* q, KvInt8 q8, KvInt8 k, KvInt8 v, int64_t pos, int rows, float* score, int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window, int ring, bool whole, const long long* at, int room) { unported("attend_int8"); }
void attend_int8_mixed(const float* q, KvInt8 q8, KvInt8 k, const uint16_t* v_h, int64_t pos, int rows, float* score, int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window, int ring, bool whole, const long long* at, int room) { unported("attend_int8_mixed"); }
void likeliest(const float* logits, int n, Likeliest* out, void* stream) { unported("likeliest"); }
void likeliest_rows(const float* logits, int n, int rows, Likeliest* out, void* stream) { unported("likeliest_rows"); }
void mul_sigmoid(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) { unported("mul_sigmoid"); }
void mul_softplus(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) { unported("mul_softplus"); }
void conv4_silu(const float* x, float* state, const float* w, float* out, int channels, int rows, void* stream, float* snap, size_t stride, unsigned snaps) { unported("conv4_silu"); }
void shortconv(const float* bcx, float* state, const float* w, float* out, int channels, int rows, void* stream, float* snap, size_t stride, unsigned snaps) { unported("shortconv"); }
void gdn_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream, float* snap, size_t stride, unsigned snaps) { unported("gdn_step"); }
void conv4_silu_seqs(const float* x, const SeqStates& seqs, const float* w, float* out, int channels, void* stream) { unported("conv4_silu_seqs"); }
void shortconv_seqs(const float* bcx, const SeqStates& seqs, const float* w, float* out, int channels, void* stream) { unported("shortconv_seqs"); }
void gdn_step_seqs(float* qkv, float* alpha, float* beta, const float* dt, const float* a, const SeqStates& seqs, const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream) { unported("gdn_step_seqs"); }
void conv4_block_silu(const float* x, const float* state, const float* w, const float* right, float* out, int channels, int rows, void* stream) { unported("conv4_block_silu"); }
void gdn_block(float* qkv, float* alpha, float* beta, const float* dt, const float* a, const float* s, const float* z, const float* o_norm, const float* logit_scale, const float* hist_b, const float* hist_c, float* out, float* w, int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream) { unported("gdn_block"); }
void coreset_mask(float* logits, int n_expert, int n_used, int rows, float share, void* stream) { unported("coreset_mask"); }
void dsv4_rope(const float* x, float* y, int dim, int heads, int off, int n_rot, const Rope& r, int64_t pos, int step, int rows, bool norm, float eps, bool back, void* stream, const long long* at) { unported("dsv4_rope"); }
void dsv4_state(const float* kv, const float* score, const float* ape, float* ring_kv, float* ring_score, int ring, int width, int ratio, int64_t pos, int rows, void* stream, const long long* at) { unported("dsv4_state"); }
void dsv4_squeeze(const float* ring_kv, const float* ring_score, int ring, int dim, int ratio, bool overlap, const float* norm, float eps, const Rope& r, int n_rot, int64_t pos, int rows, uint16_t* cache, void* stream, const long long* at) { unported("dsv4_squeeze"); }
void dsv4_idx_score(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int dim, int n_head, int ratio, int64_t pos, int rows, float scale, void* stream, const long long* at, int room) { unported("dsv4_idx_score"); }
void dsv4_select(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int ratio, int64_t pos, int rows, void* stream, const long long* at) { unported("dsv4_select"); }
void dsv4_attend(const float* q, const uint16_t* raw, int ring, int window, const uint16_t* comp, int ratio, const int32_t* sel, int sel_stride, int top, const float* sinks, float* out, int dim, int n_head, float scale, int64_t pos, int rows, void* stream, const long long* at, int room) { unported("dsv4_attend"); }
void permute_groups(const float* x, float* y, int n, int groups, int rows, bool back, void* stream) { unported("permute_groups"); }

}  // namespace strata::poly
