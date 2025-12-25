import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.nvtx as nvtx
import time

# --- 1. 配置区域 ---
device = "cuda"
dtype = torch.float16

# 默认配置
DIM = 4096 
HEADS = 32
HEAD_DIM = DIM // HEADS # 128

print(f"=== Transformer Benchmark (Eager vs CUDA Graph) ===")
print(f"设备: {device}, 精度: {dtype}")
print("-" * 60)

# --- 2. 定义 Attention (保持不变) ---
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(DIM, DIM, bias=False)
        self.k_proj = nn.Linear(DIM, DIM, bias=False)
        self.v_proj = nn.Linear(DIM, DIM, bias=False)
        self.o_proj = nn.Linear(DIM, DIM, bias=False)
        
        # [Benchmark专用] Decode 阶段 KV Cache 模拟长度
        self.testing_kv_len = 0 

    def forward(self, x):
        b, s, d = x.shape

        # NVTX Range: QKV
        nvtx.range_push("Attention: QKV Proj")
        q = self.q_proj(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
        nvtx.range_pop()

        # [Hack] 模拟 Decode KV Cache
        if s == 1 and self.testing_kv_len > 0:
            k = k.expand(-1, -1, self.testing_kv_len, -1) 
            v = v.expand(-1, -1, self.testing_kv_len, -1)

        # NVTX Range: SDPA
        nvtx.range_push(f"Attention: SDPA (Q={s}, KV={k.size(2)})")
        output = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        nvtx.range_pop()

        # NVTX Range: Output Proj
        nvtx.range_push("Attention: Output Proj")
        output = output.transpose(1, 2).contiguous().view(b, s, DIM)
        output = self.o_proj(output)
        nvtx.range_pop()

        return output

# --- 3. 定义 FFN (保持不变) ---
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(DIM, 4 * DIM, bias=False)
        self.down_proj = nn.Linear(4 * DIM, DIM, bias=False)

    def forward(self, x):
        nvtx.range_push("FFN: Up & Gate")
        x = F.gelu(self.up_proj(x))
        nvtx.range_pop()
        
        nvtx.range_push("FFN: Down")
        x = self.down_proj(x)
        nvtx.range_pop()
        return x

# --- 4. Transformer Block (保持不变) ---
class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = FeedForward()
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

# --- 5. 通用 Benchmark 函数 (集成 CUDA Graph) ---
def run_benchmark(model, batch_size, seq_len, kv_len=0, impl="eager", desc=""):
    """
    :param impl: 'eager' 或 'cudagraph'
    """
    # 1. 设置模型状态
    model.eval()
    model.attn.testing_kv_len = kv_len 
    
    # 2. 准备静态输入数据 (CUDA Graph 需要固定的内存地址)
    static_input = torch.randn(batch_size, seq_len, DIM, device=device, dtype=dtype)
    
    # 3. Warmup (Eager 模式预热，确保 lazy init 完成)
    for _ in range(5):
        with torch.inference_mode():
            _ = model(static_input)
    torch.cuda.synchronize()

    # --- CUDA Graph 捕获逻辑 ---
    graph = None
    if impl == "cudagraph":
        # Graph 预热: 确保 caching allocator 稳定
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(10):
                with torch.inference_mode():
                    model(static_input)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        
        # 开始捕获
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode(): # 必须在 graph context 内部
                # 这里的 static_input 会被记录到 graph 中
                model(static_input) 
        torch.cuda.synchronize()

    # 4. 准备计时器
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    iters = 100
    
    # 5. 正式 Loop
    nvtx.range_push(f"Benchmark: {desc} [{impl}]")
    
    start_event.record()
    if impl == "cudagraph":
        # --- Graph 重放 ---
        for i in range(iters):
            graph.replay()
    else:
        # --- Eager 执行 ---
        with torch.inference_mode():
            for i in range(iters):
                _ = model(static_input)
                
    end_event.record()
    
    nvtx.range_pop()

    torch.cuda.synchronize()
    elapsed_time_ms = start_event.elapsed_time(end_event)
    avg_time = elapsed_time_ms / iters
    
    # 计算吞吐
    total_tokens = batch_size * seq_len
    tps = total_tokens * 1000 / avg_time

    print(f"场景: {desc:<25} | 模式: {impl:^10} | 耗时: {avg_time:.3f} ms | 吞吐: {tps:.0f} tok/s")
    return avg_time

# --- 6. 辅助运行函数 (对比两者) ---
def compare_runs(model, batch_size, seq_len, kv_len=0, desc=""):
    t_eager = run_benchmark(model, batch_size, seq_len, kv_len, impl="eager", desc=desc)
    t_graph = run_benchmark(model, batch_size, seq_len, kv_len, impl="cudagraph", desc=desc)
    speedup = t_eager / t_graph
    print(f"   >>> Speedup (Graph vs Eager): {speedup:.2f}x")
    print("-" * 60)

# --- 7. 执行测试 ---

model = TransformerBlock().to(device).to(dtype)

# 场景 1: Prefill (大算子，Kernel Launch 占比小，加速通常不明显)
compare_runs(model, 16, 2048, 0, "Prefill (B=16, S=2048)")

# 场景 2: Decode (小算子，Kernel Launch 是瓶颈，加速应该明显)
compare_runs(model, 1, 1, 128,  "Decode (B=1, KV=128)")
compare_runs(model, 1, 1, 2048, "Decode (B=1, KV=2048)")
compare_runs(model, 1, 1, 4096, "Decode (B=1, KV=4096)")
compare_runs(model, 1, 1, 8192, "Decode (B=1, KV=8192)")