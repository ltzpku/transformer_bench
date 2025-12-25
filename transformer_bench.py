import torch
import torch.nn as nn
import torch.nn.functional as F
import time

# --- 1. 配置区域 ---
device = "cuda"
dtype = torch.bfloat16  # 现代大模型标配

# 模拟 Llama-3-8B 的一层所需的参数
# Batch=16: 一次处理16句话
# Seq=2048: 每句话2048个字
# Dim=4096: 每个字用4096个数字来表示 (Embedding维度)
BATCH = 16
SEQ_LEN = 2048
DIM = 4096 
HEADS = 32
HEAD_DIM = DIM // HEADS # 4096 / 32 = 128

print(f"=== 单层 Transformer Block 测试 ===")
print(f"输入形状: [{BATCH}, {SEQ_LEN}, {DIM}]")
print(f"设备: {device}, 精度: {dtype}")
print("-" * 50)

# --- 2. 定义 Attention (混合 token 之间的信息) ---
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        # Q, K, V 投影层
        self.q_proj = nn.Linear(DIM, DIM, bias=False)
        self.k_proj = nn.Linear(DIM, DIM, bias=False)
        self.v_proj = nn.Linear(DIM, DIM, bias=False)
        # 输出融合层
        self.o_proj = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x):
        # x: [Batch, Seq, Dim]
        
        # 1. 生成 Q, K, V
        # 形状变换: [Batch, Seq, Dim] -> [Batch, Seq, Heads, Head_Dim] -> [Batch, Heads, Seq, Head_Dim]
        # 这一步 transpose 是为了让 Heads 这一维独立出来并行计算
        q = self.q_proj(x).view(BATCH, SEQ_LEN, HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(BATCH, SEQ_LEN, HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(BATCH, SEQ_LEN, HEADS, HEAD_DIM).transpose(1, 2)

        # 2. 计算注意力 (FlashAttention 加速)
        # 这一步算出了每个字和其他字的关系，并融合了 V 的信息
        # 形状: [Batch, Heads, Seq, Head_Dim]
        output = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        # 3. 拼回去
        # [Batch, Heads, Seq, Head_Dim] -> [Batch, Seq, Dim]
        output = output.transpose(1, 2).contiguous().view(BATCH, SEQ_LEN, DIM)

        # 4. 最后融合
        return self.o_proj(output)

# --- 3. 定义 FFN (混合特征信息，记忆知识) ---
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        # 放大 4 倍 (4096 -> 16384)
        self.up_proj = nn.Linear(DIM, 4 * DIM, bias=False)
        # 缩小回原样 (16384 -> 4096)
        self.down_proj = nn.Linear(4 * DIM, DIM, bias=False)

    def forward(self, x):
        # 经典的 "扩维 -> 激活 -> 降维" 三明治结构
        return self.down_proj(F.gelu(self.up_proj(x)))

# --- 4. 组装 Transformer Block (核心) ---
class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = FeedForward()
        
        # 两个归一化层 (LayerNorm)
        # 作用：让数据保持稳定，不要太大也不要太小
        self.ln1 = nn.LayerNorm(DIM)
        self.ln2 = nn.LayerNorm(DIM)

    def forward(self, x):
        # 这里的结构叫 "Pre-Norm" (现代 Transformer 的标准写法)
        
        # 第一回合：Attention (交流)
        # 公式：结果 = 旧信息 + Attention(归一化(旧信息))
        residual = x
        x_norm = self.ln1(x)
        attn_out = self.attn(x_norm)
        x = residual + attn_out  # <--- 残差连接 (关键！)

        # 第二回合：FFN (思考/消化)
        # 公式：结果 = 旧信息 + FFN(归一化(旧信息))
        residual = x
        x_norm = self.ln2(x)
        ffn_out = self.ffn(x_norm)
        x = residual + ffn_out   # <--- 再次残差连接

        return x

# --- 5. 运行与测速 ---

# 实例化模型
model = TransformerBlock().to(device).to(dtype)

# 打印参数量
num_params = sum(p.numel() for p in model.parameters())
print(f"该层参数量: {num_params / 1_000_000:.2f} M (百万)")

# 造一点假数据
x = torch.randn(BATCH, SEQ_LEN, DIM, device=device, dtype=dtype)

# 预热
print("正在预热 GPU...")
for _ in range(10):
    _ = model(x)
torch.cuda.synchronize()

# 测速
print("开始测速...")
start_time = time.time()
for _ in range(100):
    _ = model(x)
torch.cuda.synchronize()
end_time = time.time()

avg_time = (end_time - start_time) / 100 * 1000
print(f"平均耗时: {avg_time:.2f} ms")
print(f"理论吞吐量: {BATCH * SEQ_LEN * 1000 / avg_time:.0f} tokens/秒")