#ifndef MINI_INFER_ENGINE_HPP_
#define MINI_INFER_ENGINE_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "mini_infer/backend.hpp"
#include "mini_infer/model.hpp"
#include "mini_infer/profiler.hpp"

namespace mini_infer {

class Engine {
public:
  Engine(const ModelWeights &weights, BackendOps backend,
         int32_t max_seq_len = 2048);

  std::span<const float> Forward(std::span<const int32_t> tokens,
                                 Profiler *prof = nullptr);

  const ModelConfig &config() const { return weights_.cfg; }

private:
  const ModelWeights &weights_;
  BackendOps ops_;
  int32_t max_seq_len_;
  RopeTable rope_table_;

  std::vector<float> hidden_; // residual stream      [tokens][hidden_dim]
  std::vector<float> normed_hidden_; // RMSNorm output [tokens][hidden_dim]
  std::vector<float> query_;         //                      [tokens][q_dim]
  std::vector<float> key_;           //                      [tokens][kv_dim]
  std::vector<float> value_;         //                      [tokens][kv_dim]
  std::vector<float> attn_out_;      //                      [tokens][q_dim]
  std::vector<float> gate_;          //                      [tokens][ffn_dim]
  std::vector<float> up_;            //                      [tokens][ffn_dim]
  std::vector<float> ffn_hidden_;    // SwiGLU output        [tokens][ffn_dim]
  std::vector<float> logits_;        // last-token logits    [vocab]
  std::vector<int32_t> positions_;   // RoPE position per token

  void ensure_activation_buffers(int32_t num_tokens);
};

} // namespace mini_infer

#endif // MINI_INFER_ENGINE_HPP_
