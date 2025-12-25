import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.nvtx as nvtx
from contextlib import nullcontext

import transformer_engine.pytorch as te
from transformer_engine.common import recipe

# --- 1. 配置区域 ---
device = "cuda"
# 建议在 B300 上优先试 bf16（更稳的动态范围），当然 fp16 也可以
dtype = torch.bfloat16  # 或 torch.float16

DIM = 4096
HEADS = 32
HEAD_DIM = DIM // HEADS  # 128

# FP8 配方：推理/纯前向 benchmark 可以用 E4M3（训练一般用 HYBRID）
FP8_RECIPE = recipe.DelayedScaling(
    fp8_format=recipe.Format.E4M3,
    amax_history_len=16,
    amax_compute_algo="max",
)

print(f"=== Transformer Benchmark (TE FP8) : Eager vs CUDA Graph ===")
print(f"设备: {device}, dtype: {dtype}")
print("-" * 60)


def te_autocast_ctx(fp8_enabled: bool):
    # enabled=False 时也可以进 te.autocast（等效 no-op）
    return te.autocast(enabled=fp8_enabled, recipe=FP8_RECIPE)


# --- 2. 定义 Attention (TE Linear + SDPA) ---
class Attention(nn.Module):
    def __init__(self, params_dtype: torch.dtype):
        super().__init__()
        # 用 TE Linear，参数直接分配成 params_dtype，避免 weight=fp32 导致 assert :contentReference[oaicite:2]{index=2}
        self.q_proj = te.Linear(DIM, DIM, bias=False, params_dtype=params_dtype)
        self.k_proj = te.Linear(DIM, DIM, bias=False, params_dtype=params_dtype)
        self.v_proj = te.Linear(DIM, DIM, bias=False, params_dtype=params_dtype)
        self.o_proj = te.Linear(DIM, DIM, bias=False, params_dtype=params_dtype)

        # decode KV cache 模拟：预分配 + 固定位置写入（更适合 CUDA Graph）
        self.testing_kv_len = 0
        self.k_cache = None
        self.v_cache = None

    def _ensure_kv_cache(self, b: int, kv_len: int, dev: str, dt: torch.dtype):
        if kv_len <= 0:
            self.k_cache, self.v_cache = None, None
            return
        need = (self.k_cache is None or
                self.k_cache.shape != (b, HEADS, kv_len, HEAD_DIM) or
                self.k_cache.device.type != dev or
                self.k_cache.dtype != dt)
        if need:
            self.k_cache = torch.empty((b, HEADS, kv_len, HEAD_DIM), device=dev, dtype=dt)
            self.v_cache = torch.empty((b, HEADS, kv_len, HEAD_DIM), device=dev, dtype=dt)
            # 初始化一次（避免第一次使用时触发额外行为）
            self.k_cache.zero_()
            self.v_cache.zero_()

    def forward(self, x):
        b, s, d = x.shape

        # NVTX Range: QKV
        nvtx.range_push("Attention: QKV Proj")
        q = self.q_proj(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)  # (b, h, s, hd)
        k = self.k_proj(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
        nvtx.range_pop()

        # Decode：q_len=1, kv_len=testing_kv_len
        if s == 1 and self.testing_kv_len > 0:
            self._ensure_kv_cache(b, self.testing_kv_len, x.device.type, x.dtype)
            # 写入固定位置（这里写到 [:, :, 0:1, :]），避免 concat/expand 造成不稳定或额外开销
            self.k_cache[:, :, 0:1, :].copy_(k)  # 一次小拷贝 kernel
            self.v_cache[:, :, 0:1, :].copy_(v)
            k = self.k_cache
            v = self.v_cache

        # NVTX Range: SDPA
        nvtx.range_push(f"Attention: SDPA (Q={s}, KV={k.size(2)})")
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        nvtx.range_pop()

        # NVTX Range: Output Proj
        nvtx.range_push("Attention: Output Proj")
        out = out.transpose(1, 2).contiguous().view(b, s, DIM)
        out = self.o_proj(out)
        nvtx.range_pop()

        return out


# --- 3. 定义 FFN (TE Linear) ---
class FeedForward(nn.Module):
    def __init__(self, params_dtype: torch.dtype):
        super().__init__()
        self.up_proj = te.Linear(DIM, 4 * DIM, bias=False, params_dtype=params_dtype)
        self.down_proj = te.Linear(4 * DIM, DIM, bias=False, params_dtype=params_dtype)

    def forward(self, x):
        nvtx.range_push("FFN: Up & Act")
        x = F.gelu(self.up_proj(x))
        nvtx.range_pop()

        nvtx.range_push("FFN: Down")
        x = self.down_proj(x)
        nvtx.range_pop()
        return x


# --- 4. Transformer Block ---
class TransformerBlock(nn.Module):
    def __init__(self, params_dtype: torch.dtype):
        super().__init__()
        self.attn = Attention(params_dtype)
        self.ffn = FeedForward(params_dtype)
        # LN 先保留 PyTorch 版本（TE 也有 fused 版本，后面可以进一步提速）
        self.ln1 = nn.LayerNorm(DIM)
        self.ln2 = nn.LayerNorm(DIM)

    def forward(self, x):
        nvtx.range_push("Block: LN1")
        residual = x
        x_norm = self.ln1(x)
        nvtx.range_pop()

        x = residual + self.attn(x_norm)

        nvtx.range_push("Block: LN2")
        residual = x
        x_norm = self.ln2(x)
        nvtx.range_pop()

        x = residual + self.ffn(x_norm)
        return x


# --- 5. 通用 Benchmark 函数 (集成 CUDA Graph + TE FP8) ---
def run_benchmark(model, batch_size, seq_len, kv_len=0, impl="eager", fp8=False, desc=""):
    model.eval()
    model.attn.testing_kv_len = kv_len

    static_input = torch.randn(batch_size, seq_len, DIM, device=device, dtype=dtype)

    # Warmup：必须在相同 autocast 状态下做，让 TE/SDPA 的初始化都完成
    for _ in range(10):
        with torch.inference_mode():
            with te_autocast_ctx(fp8):
                _ = model(static_input)
    torch.cuda.synchronize()

    graph = None
    if impl == "cudagraph":
        # Graph 预热：稳定 allocator / kernels
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(20):
                with torch.inference_mode():
                    with te_autocast_ctx(fp8):
                        _ = model(static_input)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # 捕获
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                with te_autocast_ctx(fp8):
                    _ = model(static_input)
        torch.cuda.synchronize()

    # Event 计时
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    iters = 100

    nvtx.range_push(f"Benchmark: {desc} [{impl}] fp8={fp8}")
    start_event.record()

    if impl == "cudagraph":
        for _ in range(iters):
            graph.replay()
    else:
        with torch.inference_mode():
            with te_autocast_ctx(fp8):
                for _ in range(iters):
                    _ = model(static_input)

    end_event.record()
    nvtx.range_pop()

    torch.cuda.synchronize()
    avg_ms = start_event.elapsed_time(end_event) / iters

    total_tokens = batch_size * seq_len
    tps = total_tokens * 1000 / avg_ms
    print(f"场景: {desc:<25} | 模式: {impl:^10} | fp8: {str(fp8):^5} | {avg_ms:.3f} ms | {tps:.0f} tok/s")
    return avg_ms


def compare_runs(model, batch_size, seq_len, kv_len=0, desc=""):
    # BF16/FP16 baseline（fp8=False）
    t_eager = run_benchmark(model, batch_size, seq_len, kv_len, impl="eager", fp8=False, desc=desc)
    t_graph = run_benchmark(model, batch_size, seq_len, kv_len, impl="cudagraph", fp8=False, desc=desc)
    print(f"   >>> Speedup (Graph vs Eager, fp8=0): {t_eager/t_graph:.2f}x")
    print("-" * 60)

    # TE FP8（fp8=True）
    t_eager_fp8 = run_benchmark(model, batch_size, seq_len, kv_len, impl="eager", fp8=True, desc=desc)
    t_graph_fp8 = run_benchmark(model, batch_size, seq_len, kv_len, impl="cudagraph", fp8=True, desc=desc)
    print(f"   >>> Speedup (Graph vs Eager, fp8=1): {t_eager_fp8/t_graph_fp8:.2f}x")
    print(f"   >>> Speedup (FP8 vs Base, eager): {t_eager/t_eager_fp8:.2f}x")
    print(f"   >>> Speedup (FP8 vs Base, graph): {t_graph/t_graph_fp8:.2f}x")
    print("-" * 60)


# --- 6. 执行测试 ---
model = TransformerBlock(params_dtype=dtype).to(device)
# LN 参数也转成 dtype（TE Linear 已经按 params_dtype 分配了）
model = model.to(dtype)

compare_runs(model, 16, 2048, 0, "Prefill (B=16, S=2048)")
compare_runs(model, 8, 1, 128,  "Decode (B=8, KV=128)")
compare_runs(model, 8, 1, 2048, "Decode (B=8, KV=2048)")
compare_runs(model, 8, 1, 4096, "Decode (B=8, KV=4096)")
compare_runs(model, 8, 1, 8192, "Decode (B=8, KV=8192)")
