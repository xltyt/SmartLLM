// M890P 上 Qwen3.8-27B 的 BF16 投影。构建时合并相同的内核和相邻的 M 区间。
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <vector>
#include "csrc/jit_kernels/heuristics/adaptive_tile_selector.hpp"
#include "csrc/jit_kernels/heuristics/bf16_memory_policy.hpp"

int main() {
  constexpr int cu = 39;
  using Tile = std::array<int, 10>;
  std::map<Tile, int> ids;
  struct Plan { int n, k, last_m, blocks, id; };
  std::vector<Plan> plans;
  // QKVZ、GDN/Attention 输出、打包的 QKV、Gate/Up、Down、Decode QKVZAB。每项为 (N, K)。
  for (auto [n, k] : {std::pair{16384, 5120}, {5120, 6144}, {14336, 5120},
                      {34816, 5120}, {5120, 17408}, {16480, 5120}}) {
    const int max_m = n == 16480 ? 16 : 65536;
    for (int m = 1; m <= max_m; ++m) {
      auto [sms, bm, bn, bk, wm, wn, wk, stages] = deep_gemm_adaptive::get_adaptive_configs(m, n, k, cu);
      // 对齐上游 bf16_gemm_impl 的 shared memory、驻留 block 数和调度策略。
      int smem = 2 * std::max(bm * bn, stages * (bm + bn) * bk);
      int occupancy = std::max(1, (256 * 1024) / smem);
      auto policy = deep_gemm_bf16_common::get_memory_execution_policy(m, n, bm, bn, sms, occupancy, cu, cu);
      int blocks = policy.nonpersistent ? deep_gemm::ceil_div(m, bm) * deep_gemm::ceil_div(n, bn) : sms * occupancy;
      Tile tile{bm, bn, bk, wm, wn, wk, stages, n % bn == 0, policy.b_cache_policy, policy.nonpersistent};
      int id = ids.emplace(tile, ids.size()).first->second;
      if (m == 1 || plans.back().id != id || plans.back().blocks != blocks)
        plans.push_back({n, k, m, blocks, id});
      else
        plans.back().last_m = m;
    }
  }

  std::ofstream table("sail_plans.inc");
  std::ofstream kernels;
  int count = 0;
  for (const auto& [tile, id] : ids) {
    // 分文件编译，避免 hgcc 一次实例化所有模板。
    if (count % 8 == 0) {
      kernels = std::ofstream("gemm_" + std::to_string(count / 8) + ".cu");
      kernels << "#include \"sail_kernel.cuh\"\n";
    }
    ++count;
    kernels << "SAIL_GEMM(sail_gemm_" << id;
    for (int v : tile) kernels << ", " << v;
    kernels << ")\n";
    table << "extern Launch sail_gemm_" << id << ";\n";
  }
  table << "static const Plan plans[] = {\n";
  for (auto p : plans)
    table << "  {" << p.n << ", " << p.k << ", " << p.last_m << ", " << p.blocks
          << ", sail_gemm_" << p.id << "},\n";
  table << "};\n";
  return !kernels || !table;
}
