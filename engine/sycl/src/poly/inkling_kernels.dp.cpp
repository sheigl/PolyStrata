// sycl/src/poly/inkling_kernels.dp.cpp - Inkling 2's own kernels and the flash-attention entry points.
//
// inkling2_kernels.hpp declares what src/poly/inkling2.cu and ink_flash run on CUDA; fattn.hpp declares the
// flash-attention calls llama.cpp's graph goes through.  None is ported yet.  A caller that asks whether a shape
// fits gets "no" and keeps to a path it has; a call that would compute says what is missing.
#include "fattn.hpp"
#include "inkling2_kernels.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

[[noreturn]] void unported(const char* what) {
    throw std::invalid_argument(std::string("SYCL has no ") + what + " yet");
}

}  // namespace
void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, void* stream) { unported("ink_mix"); }
void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs, int n_embd, void* stream, int rows) { unported("ink_mix_many"); }
void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) { unported("ink_mix_norm"); }
void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n, float eps, void* stream) { unported("ink_norm_many_q8"); }
void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n, int rows, float eps, void* stream) { unported("ink_norm_many_q8_rows"); }
void ink_add_norm_q8_rows(float* x, const float* add, const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) { unported("ink_add_norm_q8_rows"); }
void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch, const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank, int rows, void* stream, int count, bool bf16) { unported("ink_control3_gate_rows"); }
void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out, const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) { unported("ink_gate_norm_q8_rows"); }
void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out, const float* w, float* y, void* q8, int n, float eps, void* stream) { unported("ink_gate_norm_q8"); }
void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) { unported("ink_cat_norm"); }
void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd, int rows, void* stream) { unported("ink_cat_norm_set"); }
bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch, int count, int n_embd, int rank, int rows, void* stream, bool bf16) { unported("ink_ctrl_down"); }
void ink_set_fast_ctrl(bool on) { unported("ink_set_fast_ctrl"); }
void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch, const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank, void* stream, int count, bool bf16) { unported("ink_control3_gate"); }
void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain, const float* const* forget, float* const* out, int count, size_t n, void* stream) { unported("ink_gate_set"); }
bool ink_ctrl_up_gate(const float* cur, const float* msg, const float* ch, const void* gain_w, const void* forget_w, float* out, int n_embd, int rank, int rows, void* stream, bool bf16) { unported("ink_ctrl_up_gate"); }
void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n, void* stream) { unported("ink_gate"); }
void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads, int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) { unported("ink_conv"); }
void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode, int channels, int taps, void* stream) { unported("ink_conv_add"); }
void ink_conv_add_rows(const float* x, const InkStateRows& state, const float* w, float* out, float* acc, float* keep, float a, int mode, int channels, int taps, int rows, void* stream) { unported("ink_conv_add_rows"); }
void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, float* state, const float* cw, float* out, float* acc, float a, int channels, int taps, void* stream) { unported("ink_moe_conv_add"); }
void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, const float* norm_w, float* norm_out, float eps, void* stream, void* q8) { unported("ink_conv_mix"); }
void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) { unported("ink_conv_mix"); }
void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, const float* norm_w, float* norm_out, float eps, void* stream, void* q8) { unported("ink_moe_conv_mix"); }
void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, float* state, const float* cw, float* out, float* acc, float a, int channels, int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) { unported("ink_moe_conv_add_rows"); }
void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo, int channels, int rows, void* stream) { unported("ink_moe_sum_rows"); }
void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8) { unported("ink_conv_mix_rows"); }
void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) { unported("ink_conv_mix_rows"); }
void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap, size_t snap_stride, unsigned snap_bits, void* stream) { unported("ink_conv_state_update"); }
void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1, float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits, void* stream) { unported("ink_conv_state_update2"); }
void ink_warmup() { unported("ink_warmup"); }
void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha, float floor, void* stream, const long long* at) { unported("ink_clip"); }
void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) { unported("ink_head_rms"); }
void ink_clips(const InkClips& c, void* stream) { unported("ink_clips"); }
void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream, size_t snap_stride, unsigned snap_bits) { unported("ink_conv_few"); }
void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream) { unported("ink_mul_sigmoid"); }
void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream) { unported("ink_store_ring"); }
void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) { unported("ink_softcap"); }
void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream) { unported("ink_loopcd_extrap"); }
void ink_qkv(const InkQkv& a, void* stream) { unported("ink_qkv"); }
void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits, void* stream) { unported("ink_qkv_win"); }
void ink_qkv_rows(const InkQkv& a, const InkQkvRows& r, int rows, void* stream) { unported("ink_qkv_rows"); }
void ink_attend(const InkAttn& a, void* stream) { unported("ink_attend"); }
void ink_attend_rows(const InkAttn& a, const InkAttnRows& c, void* stream) { unported("ink_attend_rows"); }
int ink_attend_parts(int n_head, int n_kv, int dim, int window, int64_t last) { unported("ink_attend_parts"); }
bool ink_attend_batch(const InkAttn& a, void* stream) { unported("ink_attend_batch"); }
bool ink_attend_batch_rows(const InkAttn& a, void* stream, int tokens) { unported("ink_attend_batch_rows"); }
int ink_flash_tokens(const InkAttn& a) { unported("ink_flash_tokens"); }
size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys) { return 0; }
void ds_mix(const DsMix& m, int n, int rows, float eps, void* stream) { unported("ds_mix"); }
void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache, int64_t cap, const float* v, uint16_t* vcache, void* stream, long long* tags) { unported("ds_rope"); }
void ds_rope_qkv(float* q, float* k, const float* v, int heads, int kv_heads, int rows, const float* qw, const float* kw, float eps, float theta, const DsPos& p, uint16_t* kcache, uint16_t* vcache, int64_t cap, long long* tags, void* stream) { unported("ds_rope_qkv"); }
void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap, const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out, void* stream) { unported("ds_attend"); }
void ds_attend_q8(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap, const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out, void* stream, void* q8) { unported("ds_attend_q8"); }
void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap, const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out, void* stream, void* q8) { unported("ds_attend"); }
size_t ds_attend_floats(int kv_heads) { return 0; }
void ds_swiglu(float* g, const float* u, size_t n, void* stream) { unported("ds_swiglu"); }
void ds_block_in(float* x, const float* mask, int n, int rows, const DsPos& p, const long long* token, float* state, int rank, int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream) { unported("ds_block_in"); }
void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream) { unported("ds_markov_in"); }
void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state, float* latent, int rank, void* stream) { unported("ds_markov_step"); }
void ds_markov_fused(const float* state_in, const uint16_t* w1, const int32_t* prev, const uint16_t* wsp, const float* ctx_h, const float* ctx_f, const float* bias, float* state_out, float* latent, void* lat_q8, int rank, void* stream) { unported("ds_markov_fused"); }
void ds_pick(const float* base, const float* fy, const float* fb, int n_keep, float cap, float* scratch, Likeliest* out, int32_t* prev, void* stream) { unported("ds_pick"); }
size_t ds_pick_floats() { return 0; }
void ds_fold_q8(const float* ft, int n_rows, int blocks, int b, void* fold, void* stream) { unported("ds_fold_q8"); }
bool ds_screens(int n_embd, int rank) { unported("ds_screens"); }
size_t ds_screen_bytes(int n_in, int64_t n_rows) { return 0; }
void ds_screen_pack(const void* w, int n_in, int64_t n_rows, void* copy, void* stream, uint32_t type) { unported("ds_screen_pack"); }
int64_t ds_screen_rows(int64_t n_rows) { unported("ds_screen_rows"); }
void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void* stream) { unported("ds_screen_order"); }
size_t ds_screen_scratch_bytes(int64_t n_rows) { return 0; }
void ds_head_base(const DsScreen& h, const void* hq, int rows, float* approx, void* stream) { unported("ds_head_base"); }
void ds_head_pick(const DsScreen& h, const void* hq, const void* latq, const float* approx, int i, void* scratch, int32_t* prev, Likeliest* out, void* stream) { unported("ds_head_pick"); }
bool fattn_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats) { return false; }
bool fattn_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream) { unported("fattn_q8"); }
bool fattn_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream) { unported("fattn_f16"); }
bool fdec_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats) { return false; }
bool fdec_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, const long long* at, int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream, bool whole, float* ml_out) { unported("fdec_q8"); }
bool fdec_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, const long long* at, int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream, bool whole, float* ml_out) { unported("fdec_f16"); }

// the int8 KV caches Inkling 2 opts into (--kv int8): not ported
bool ink_kv8_ok() { return false; }

}  // namespace strata::poly
