from functools import wraps

import numpy as np

import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, repeat

from torch_cluster import fps

from timm.models.layers import DropPath

# 辅助函数，简单的存在性检查，很多地方用来判断参数是否提供
def exists(val):
    return val is not None
# 辅助函数，如果 val 存在就返回 val，否则返回默认值 d
def default(val, d):
    return val if exists(val) else d
# 辅助函数
'''
用：函数缓存装饰器。第一次调用时计算结果并缓存，后续直接返回缓存结果。

为什么需要：在 Transformer 的多层中，有些层是相同的（weight_tie_layers=True），可以用缓存避免重复创建。
'''
def cache_fn(f):
    cache = None
    @wraps(f)
    def cached_fn(*args, _cache = True, **kwargs):
        if not _cache:
            return f(*args, **kwargs)
        nonlocal cache
        if cache is not None:
            return cache
        cache = f(*args, **kwargs)
        return cache
    return cached_fn
# 基础模块,层归一化 + 函数
class PreNorm(nn.Module):
    '''
    作用：在调用函数 fn 之前先做层归一化。如果有 context，也对 context 做归一化。

这是 Transformer 的标准做法：先 norm，再 attention/ffn。
    '''
    def __init__(self, dim, fn, context_dim = None):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if exists(context_dim) else None

    def forward(self, x, **kwargs):
        x = self.norm(x)# query 侧的输入

        if exists(self.norm_context):
            context = kwargs['context']#在 cross-attention 中，对 context（key/value 的来源）也做层归一化。
            normed_context = self.norm_context(context)
            kwargs.update(context = normed_context)
        '''
        对于 context 中的一个 token 向量 [c1, c2, ..., c512]：
mean = (c1 + c2 + ... + c512) / 512
std = sqrt( ( (c1-mean)^2 + ... + (c512-mean)^2 ) / 512 )
normalized = (c - mean) / std * γ + β  # γ和β是可学习参数
为什么需要：让 context 的特征分布更稳定，帮助 attention 更好地计算相似度。
        '''
        return self.fn(x, **kwargs)
# 基础模块
class GEGLU(nn.Module):
    '''
    GLU (Gated Linear Unit) 的一种变体。输入被分成两半，一半经过 GELU 激活后作为门控，与另一半相乘。

为什么用 GEGLU：比标准 FFN 表达能力更强，在 Transformer 中常用。
    '''
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return x * F.gelu(gates)
    

    '''
    作用
把输入分成两半，一半作为值，一半作为门控（经过 GELU 激活后相乘）。

具体例子
假设：

batch size = 2

序列长度 = 512

输入维度 = 2048（因为 FFN 先升维到 dim * mult * 2 = 512 * 4 * 2 = 4096）

输入张量 x 的形状：[2, 512, 4096]

第一步：x.chunk(2, dim=-1)

python
x1, x2 = x.chunk(2, dim=-1)  # 沿着最后一维切成两半
x1.shape: [2, 512, 2048]（值部分）

x2.shape: [2, 512, 2048]（门控部分）

x1 和 x2 不是完全一样的，它们是同一个 4096 维向量的前一半和后一半。

第二步：计算

python
output = x1 * F.gelu(x2)

网络学会了根据 x2 的内容，决定 x1 的哪些部分应该被保留或抑制，比简单激活函数更灵活。

假设一个具体位置：

text
x1 中的值: [0.5, -0.3, 0.8, ...]  (2048 维)
x2 中的值: [1.2, -0.5, 0.1, ...]  (2048 维)

GELU(1.2) ≈ 1.1
GELU(-0.5) ≈ -0.15
GELU(0.1) ≈ 0.05

输出 = [0.5*1.1, -0.3*(-0.15), 0.8*0.05, ...] = [0.55, 0.045, 0.04, ...]
为什么用 GEGLU：门控机制让网络可以选择性地传递信息，比简单激活函数表达能力更强
    
    '''
# 基础模块
class FeedForward(nn.Module):
    '''
    标准的 Transformer FFN：

升维到 dim * mult * 2（因为 GEGLU 会切半，实际中间维度是 dim * mult）

GEGLU 激活

降维回 dim

DropPath 随机丢弃（正则化）
    '''
    def __init__(self, dim, mult = 4, drop_path_rate = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Linear(dim * mult, dim)
        )

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.net(x))
    
    '''
    假设：

dim = 512

mult = 4

batch size = 2

序列长度 = 512

输入 x：[2, 512, 512]

第一步：线性升维

python
linear1 = nn.Linear(512, 512 * 4 * 2 = 4096)
h = linear1(x)  # [2, 512, 4096]
第二步：GEGLU

python
h1, h2 = h.chunk(2, dim=-1)  # [2, 512, 2048] 和 [2, 512, 2048]
h = h1 * F.gelu(h2)           # [2, 512, 2048]
第三步：线性降维

python
linear2 = nn.Linear(2048, 512)
out = linear2(h)  # [2, 512, 512]
第四步：DropPath

python
out = self.drop_path(out)  # 随机丢弃整个 token
DropPath 的工作原理：在训练时，以概率 drop_path_rate 随机丢弃整个样本，而不是单个元素。
    
    '''
# 基础模块
class Attention(nn.Module):
    def __init__(self, query_dim, context_dim = None, heads = 8, dim_head = 64, drop_path_rate = 0.0):
        '''
        query_dim：查询的维度

context_dim：context 的维度（默认等于 query_dim）

heads：多头注意力的头数

dim_head：每个头的维度
        '''
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias = False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias = False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
    '''Attention 中的线性投影
代码片段
python
self.to_q = nn.Linear(query_dim, inner_dim, bias = False)
self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias = False)
self.to_out = nn.Linear(inner_dim, query_dim)
具体例子
假设：

query_dim = 512

context_dim = 512

heads = 8

dim_head = 64

inner_dim = heads * dim_head = 8 * 64 = 512

输入：

x (query): [2, 512, 512] (batch=2, 序列长度=512, 维度=512)

context (key/value): [2, 2048, 512] (batch=2, 序列长度=2048, 维度=512) 是因为有 2048 个点经过位置编码作为 k 和 v 吗

to_q 投影：

python
q = self.to_q(x)  # [2, 512, 512] → [2, 512, 512]
每个 token 的 512 维被投影到另一个 512 维空间（inner_dim=512）。

to_kv 投影：

python
kv = self.to_kv(context)  # [2, 2048, 512] → [2, 2048, 1024]
k, v = kv.chunk(2, dim=-1)  # 各 [2, 2048, 512]
因为 inner_dim * 2 = 1024，输出维度 1024

切成两半，分别得到 key 和 value，各 512 维



    '''
    def forward(self, x, context = None, mask = None):
        h = self.heads
        q = self.to_q(x)                         # 生成 Q
        context = default(context, x)             # 如果没有 context，就用 x 自己
        k, v = self.to_kv(context).chunk(2, dim = -1)  # 生成 K, V
        
        # 重塑为多头格式: (b n (h d)) -> ((b h) n d)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h = h), (q, k, v))
        
        # 计算注意力分数
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        
        # 如果有 mask，应用 mask
        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h = h)
            sim.masked_fill_(~mask, max_neg_value)
        
        attn = sim.softmax(dim = -1)              # softmax 归一化
        out = einsum('b i j, b j d -> b i d', attn, v)  # 加权求和
        out = rearrange(out, '(b h) n d -> b n (h d)', h = h)  # 合并多头
        
        return self.drop_path(self.to_out(out))   # 输出投影 + dropoutd)', h = h)
        
        return self.drop_path(self.to_out(out))
    '''

    先看注意力提示.md
    2.1 先看你的图里的形状
在图2中，每个头的计算是独立的：

Head 1 处理自己的 Q₁、K₁、V₁ → 得到 Z₁

Head 2 处理自己的 Q₂、K₂、V₂ → 得到 Z₂

如果按图里的方式写代码，需要循环：

python
heads_outputs = []
for i in range(h):
    q_i = q_proj[i](x)  # 第i个头自己的Q
    k_i = k_proj[i](x)  # 第i个头自己的K
    v_i = v_proj[i](x)  # 第i个头自己的V
    attn_i = attention(q_i, k_i, v_i)
    heads_outputs.append(attn_i)
concat = torch.cat(heads_outputs, dim=-1)
每个头（各自的q,k,v）分别和输入向量x计算一次这样写效率很低，因为要串行计算 h 次。

2.2 代码里的优化：合并计算
在 models_ae.py 的 Attention 类里，它是一次性把所有头的 Q、K、V 都算出来：

python
self.to_q = nn.Linear(query_dim, inner_dim)  # inner_dim = h * d
self.to_kv = nn.Linear(context_dim, inner_dim * 2)
假设：

h = 8（8个头）

d = 64（每个头的维度）

inner_dim = 8 * 64 = 512

to_q 的输出是 [b, n, 512]，这 512 维已经包含了所有 8 个头的 各自Q

2.3 怎么拆分？
用 rearrange 把 [b, n, 512] 拆成 [b, n, 8, 64]：


b是 batch size，n是序列长度，8是头数，64是每个头的维度
q = rearrange(q, 'b n (h d) -> b n h d', h=8, d=64)
原本是 [b, n, 512]，现在变成 [b, n, 8, 64]，每个头的 Q 都在自己的维度里了。
但为了并行计算所有头的 attention，需要把 batch 和 head 合并：

q = rearrange(q, 'b n h d -> (b h) n d')
这样：

原来：batch=2, head=8 → 2×8=16 个独立的 attention 计算

现在：合并成一个大的 batch，一次性计算 16 个 attention

2.4 用你的图来解释
假设你的图里：

batch = 2（两个句子）

heads = 2（两个头）

按代码的合并方式：

原始数据：
batch 0: 句子 A → 需要计算 head 1 和 head 2
batch 1: 句子 B → 需要计算 head 1 和 head 2

合并后：
[句子A的head1, 句子A的head2, 句子B的head1, 句子B的head2] 作为一个大batch
索引0-3：对应这4个独立的attention计算
这样就能一次性计算所有头的 attention，而不需要循环。

'''

# 基础模块，点云位置编码
class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        '''
        hidden_dim=48：编码后的维度（位置编码部分）

生成 3 组频率基，分别对应 x、y、z 轴

最终用 MLP 把位置编码（48维）和原始坐标（3维）映射到目标维度 dim
        '''
        super().__init__()

        assert hidden_dim % 6 == 0
        '''
        对于每个频率，位置编码会生成 2 个值：

sin(频率 × 坐标)

cos(频率 × 坐标)

总维度 = 频率数 × 2（sin/cos） × 3（坐标轴）
       = 频率数 × 6

       如果总维度 = hidden_dim = 48，那么：

频率数 = hidden_dim / 6 = 48 / 6 = 8

假设 hidden_dim = 48，8 个频率：

频率索引	频率值	x 轴的 sin	x 轴的 cos	y 轴的 sin	y 轴的 cos	z 轴的 sin	z 轴的 cos
0	π	sin(π·x)	cos(π·x)	sin(π·y)	cos(π·y)	sin(π·z)	cos(π·z)
1	2π	sin(2π·x)	cos(2π·x)	sin(2π·y)	cos(2π·y)	sin(2π·z)	cos(2π·z)
2	4π	sin(4π·x)	cos(4π·x)	sin(4π·y)	cos(4π·y)	sin(4π·z)	cos(4π·z)
3	8π	sin(8π·x)	cos(8π·x)	sin(8π·y)	cos(8π·y)	sin(8π·z)	cos(8π·z)
4	16π	sin(16π·x)	cos(16π·x)	sin(16π·y)	cos(16π·y)	sin(16π·z)	cos(16π·z)
5	32π	sin(32π·x)	cos(32π·x)	sin(32π·y)	cos(32π·y)	sin(32π·z)	cos(32π·z)
6	64π	sin(64π·x)	cos(64π·x)	sin(64π·y)	cos(64π·y)	sin(64π·z)	cos(64π·z)
7	128π	sin(128π·x)	cos(128π·x)	sin(128π·y)	cos(128π·y)	sin(128π·z)	cos(128π·z)

        '''

        self.embedding_dim = hidden_dim
        '''
        我们要构建一个矩阵 basis，形状为 [3, embedding_dim/2]，作用是把每个点的 3D 坐标 (x,y,z) 投影到频率空间。

假设 embedding_dim = 48，那么：

embedding_dim/2 = 24（因为后面要取 sin/cos，实际每个频率产生 2 个维度）

embedding_dim/6 = 8（频率数量）
        '''
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        #第一步：生成频率基向量
        '''
        # torch.arange(8) → [0,1,2,3,4,5,6,7]
# torch.pow(2, ...) → [2^0, 2^1, 2^2, 2^3, 2^4, 2^5, 2^6, 2^7] = [1,2,4,8,16,32,64,128]
# 乘以 π → [π, 2π, 4π, 8π, 16π, 32π, 64π, 128π]
        '''
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6)]),# 第0行：e + 0 + 0
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                        torch.zeros(self.embedding_dim // 6)]),# 第1行：0 + e + 0
            torch.cat([torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6), e]),# 第2行：0 + 0 + e
        ])
        '''
        第 0 行：对应 x 轴的频率（e 放在前 8 个位置，后 16 个是 0）

第 1 行：对应 y 轴的频率（e 放在中间 8 个位置）

第 2 行：对应 z 轴的频率（e 放在最后 8 个位置）
        '''
        self.register_buffer('basis', e)  # 3 x 24
        '''
         basis 矩阵是：

行0 (x轴): [π, 2π, 4π, 8π, 16π, 32π, 64π, 128π, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0]
行1 (y轴): [0,0,0,0,0,0,0,0, π,2π,4π,8π,16π,32π,64π,128π, 0,0,0,0,0,0,0,0]
行2 (z轴): [0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, π,2π,4π,8π,16π,32π,64π,128π]
        register_buffer 的作用：

把这个矩阵注册为模型的持久化状态

它会随模型一起保存和加载

不会被优化器更新（不是可训练参数）
        '''

        self.mlp = nn.Linear(self.embedding_dim+3, dim)
    '''
   self.embedding_dim + 3 = 48 + 3 = 51 位置编码（48 维） + 原始坐标（3 维）= 51 维

    dim 是输出维度（默认 512）
    '''
    @staticmethod
    def embed(input, basis):#basis：[3, hidden_dim/2]（频率基向量）上面构造的矩阵
        #这其实就是 NeRF 用的位置编码：用不同频率的 sin/cos 函数把低维坐标映射到高维，让网络能学习高频细节
        basis = basis.to(device=input.device, dtype=input.dtype)
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        '''
        einsum 是 Einstein summation convention（爱因斯坦求和约定），用字符串表达式描述张量运算。
        bnd：第一个张量 input 的维度标签（b=batch, n=points, d=3）

de：第二个张量 basis 的维度标签（d=3, e=frequency）

->bne：输出张量的维度标签（b=batch, n=points, e=frequency）

字母 d 同时出现在两个输入中，表示要对这个维度求和

把 input 看作 [B*N, 3] 的矩阵

把 basis 看作 [3, e] 的矩阵

相乘得到 [B*N, D]，再 reshape 回 [B, N, e]

举一个例子
input 张量：

[
  [  # batch 0
    [0.1, -0.3, 0.5],  # 点0
    [-0.2, 0.4, -0.6]  # 点1
  ]
]
basis=
行0: [π, 2π, 4π, 8π, 16π, 32π, 64π, 128π, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0]  # 只有前8列非零
行1: [0,0,0,0,0,0,0,0, π,2π,4π,8π,16π,32π,64π,128π, 0,0,0,0,0,0,0,0]  # 中间8列非零
行2: [0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, π,2π,4π,8π,16π,32π,64π,128π]  # 最后8列非零
计算点0的第0个频率（π）：

projection[0,0,0] = 
  x(0.1) × basis[0,0](π) + 
  y(-0.3) × basis[1,0](0) + 
  z(0.5) × basis[2,0](0)
  = 0.1 × π + (-0.3) × 0 + 0.5 × 0 = 0.1π ≈ 0.314
点0的第8个频率（对应 y 轴的第一个频率）：

projection[0,0,8] = 
  x(0.1) × basis[0,8](0) + 
  y(-0.3) × basis[1,8](π) + 
  z(0.5) × basis[2,8](0)
  = 0.1×0 + (-0.3)×π + 0.5×0 = -0.3π ≈ -0.942
这样对每个点、每个频率计算，得到 projections 形状 [1,2,24]  1个批次，2个点，24个频率
        '''
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        '''
        对于每个投影值 p，我们生成两个值：

sin(p)

cos(p)

这样做的原因是：

单一的正弦波无法区分方向和相位

用 sin 和 cos 对可以唯一确定一个角度

对于点0的第0个频率（投影值 0.314）：

sin(0.314) = 0.309
cos(0.314) = 0.951

原来 projections 形状 [1,2,24],因为basis 矩阵是原始的频率值，还没有经过 sin/cos 变换

取 sin 得到 [1,2,24]

取 cos 得到 [1,2,24]

在最后一维拼接 → [1,2,48]

这就是最终的 embeddings。
        '''
        return embeddings
    
    def forward(self, input):#input=sampled_pc[B, 512, 3]/pc[B, 2048, 3]
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2)) # B x N x C
        '''
        self.embed(input, self.basis)位置编码：得到 48 维
         concat = torch.cat([pos_enc, input], dim=2)# 2. 拼接原始坐标：48 + 3 = 51 维
          # 3. MLP 投影到 512 维
        embed = self.mlp(concat)
        '''
        return embed

# 基础模块，高斯分布工具类
class DiagonalGaussianDistribution(object):
    #用于 VAE 中的重参数化采样和 KL 损失计算。
    def __init__(self, mean, logvar, deterministic=False):
        self.mean = mean
        self.logvar = logvar
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)# 限制方差范围
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean).to(device=self.mean.device)

    def sample(self):# 重参数化采样: mean + std * eps
        x = self.mean + self.std * torch.randn(self.mean.shape).to(device=self.mean.device)
        return x

    def kl(self, other=None): # KL 散度计算 
        if self.deterministic:
            return torch.Tensor([0.])
        else:
            if other is None:
                # 标准正态的 KL: 0.5 * (mean^2 + var - 1 - logvar)
                return 0.5 * torch.mean(torch.pow(self.mean, 2)
                                       + self.var - 1.0 - self.logvar,
                                       dim=[1, 2])
            else:
                # 两个高斯分布之间的 KL
                return 0.5 * torch.mean(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var - 1.0 - self.logvar + other.logvar,
                    dim=[1, 2, 3])

    def nll(self, sample, dims=[1,2,3]):
        #（负对数似然），衡量在给定高斯分布下，一个样本出现的概率的负对数。
        '''
        为什么 dims=[1,2,3]？
因为 latent 的形状可能是 [B, M, C]（batch, latents, channels）：

dim=0：batch 维度（保留）

dim=1,2,3：latent 索引和通道维度（要求和）

这样每个样本得到一个标量 NLL。
        '''
        if self.deterministic:
            return torch.Tensor([0.])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims)

    def mode(self):
        return self.mean
# 主模型
class AutoEncoder(nn.Module):
    def __init__(
        self,
        *,
        depth=24,                    # Transformer 深度
        dim=512,                      # 特征维度
        queries_dim=512,              # 查询点维度
        output_dim=1,                  # 输出维度 (occupancy)
        num_inputs=2048,               # 输入点云数量
        num_latents=512,               # latent 数量
        heads=8,                       # 注意力头数
        dim_head=64,                   # 每个头的维度
        weight_tie_layers=False,       # 是否权重共享
        decoder_ff=False                # 解码器是否加 FFN
    ):
        super().__init__()

        self.depth = depth

        self.num_inputs = num_inputs
        self.num_latents = num_latents

        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads = 1, dim_head = dim), context_dim = dim),
            PreNorm(dim, FeedForward(dim))
        ])#这是编码器的第一层，负责把 FPS 采样的点（query）从全部点（key/value）中聚合信息
        '''
        heads=1：只用单头注意力

dim_head=dim：每个头的维度等于总维度

这其实就是一个标准 attention，没有多头
为什么 heads=1？因为这是 cross-attention，query 和 key/value 来自不同集合，单头就够了。
        '''

        self.point_embed = PointEmbed(dim=dim)

        get_latent_attn = lambda: PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, drop_path_rate=0.1))
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim, drop_path_rate=0.1))
        get_latent_attn, get_latent_ff = map(cache_fn, (get_latent_attn, get_latent_ff))
        '''
        3.1 这是做什么的？
这是定义解码器中的 self-attention 层的工厂函数。

3.2 和 cross-attention 的区别
cross-attention：heads=1，query 和 context 来自不同集合

self-attention：heads=8（默认），query 和 key/value 都是 latents 自己
        '''
        self.layers = nn.ModuleList([])
        cache_args = {'_cache': weight_tie_layers}

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                get_latent_attn(**cache_args),
                get_latent_ff(**cache_args)
            ]))

        self.decoder_cross_attn = PreNorm(queries_dim, Attention(queries_dim, dim, heads = 1, dim_head = dim), context_dim = dim)
        self.decoder_ff = PreNorm(queries_dim, FeedForward(queries_dim)) if decoder_ff else None

        self.to_outputs = nn.Linear(queries_dim, output_dim) if exists(output_dim) else nn.Identity()

    def encode(self, pc):
        # pc: B x N x 3  pc = point cloud（点云），是编码器的输入。
        '''
        B = batch size一个 batch 里有多少个 3D 形状。
        每个模型有自己的：

2048 个表面点（surface）

2048 个查询点（points）

2048 个 occupancy 标签（labels）



N = number of input points（默认 2048）

3 = x, y, z 坐标
        '''
        B, N, D = pc.shape
        assert N == self.num_inputs
        
        # 1. FPS 采样：从 2048 个点里选出 512 个作为 latent 锚点
        flattened = pc.view(B*N, D)#所有点拼在一起 [B一个批次*N, 3]

        batch = torch.arange(B).to(pc.device)
        '''
        torch.arange(B) 生成一个从 0 到 B-1 的序列

假设 B = 2，则得到：[0, 1]
        '''
        batch = torch.repeat_interleave(batch, N)#每个点属于哪个 batch，比如 [0,0,...,0, 1,1,...,1]
        '''
        repeat_interleave 把每个元素重复 N 次

假设 N = 2048，则：

输入：[0, 1]

输出：[0,0,0,...,0, 1,1,1,...,1]（2048 个 0，然后 2048 个 1）

为什么需要这个？
3.1 fps 函数的要求

idx = fps(flattened, batch, ratio=ratio)
fps（farthest point sampling）函数需要知道每个点属于哪个 batch，这样它才能：

在每个 batch 内部独立采样，不会混着采

保证每个形状都采样出相同数量的点

        '''
        pos = flattened

        ratio = 1.0 * self.num_latents / self.num_inputs#采样比例，从 num_inputs=2048 个点里选 num_latents=512 个（0.25×2048=512）

        idx = fps(pos, batch, ratio=ratio)

        sampled_pc = pos[idx]#输入：FPS 采样出的 512 个点
        sampled_pc = sampled_pc.view(B, -1, 3)#输出：[B, 512, 512]（每个采样点变成 512 维向量）

        '''
        设定一个小规模的例子
假设：

B = 2（2个形状）

N = 4（每个形状只有 4 个点，简化）

D = 3（3D 坐标）

num_latents = 2（每个形状要采样 2 个点）

所以 ratio = num_latents / N = 2/4 = 0.5

1.1 输入数据 pc
python
pc = torch.tensor([
    # 第0个形状的4个点
    [[0.0, 0.0, 0.0],  # 点A0
     [1.0, 0.0, 0.0],  # 点B0
     [0.0, 1.0, 0.0],  # 点C0
     [0.0, 0.0, 1.0]], # 点D0
     
    # 第1个形状的4个点
    [[2.0, 2.0, 2.0],  # 点A1
     [3.0, 2.0, 2.0],  # 点B1
     [2.0, 3.0, 2.0],  # 点C1
     [2.0, 2.0, 3.0]]  # 点D1
])
# pc.shape = [2, 4, 3]
二、第一步：展平点云
python
flattened = pc.view(B*N, D)
# B*N = 2*4 = 8
# flattened.shape = [8, 3]
flattened 的内容：

text
索引 0: [0.0, 0.0, 0.0]  ← 形状0的点A0
索引 1: [1.0, 0.0, 0.0]  ← 形状0的点B0
索引 2: [0.0, 1.0, 0.0]  ← 形状0的点C0
索引 3: [0.0, 0.0, 1.0]  ← 形状0的点D0
索引 4: [2.0, 2.0, 2.0]  ← 形状1的点A1
索引 5: [3.0, 2.0, 2.0]  ← 形状1的点B1
索引 6: [2.0, 3.0, 2.0]  ← 形状1的点C1
索引 7: [2.0, 2.0, 3.0]  ← 形状1的点D1
三、第二步：创建 batch 标签
python
batch = torch.arange(B)  # [0, 1]
batch = torch.repeat_interleave(batch, N)  # 每个重复 N=4 次
# batch = [0,0,0,0, 1,1,1,1]
batch 和 flattened 一一对应：

text
flattened索引: 0  1  2  3  4  5  6  7
batch标签:    0  0  0  0  1  1  1  1
含义:       形状0  形状0  形状0  形状0  形状1  形状1  形状1  形状1
四、第三步：调用 FPS
python
idx = fps(flattened, batch, ratio=0.5)
# 返回的是 flattened 中的索引
4.1 FPS 内部如何工作？
FPS 算法（每个 batch 独立执行）：

对形状0（batch 0）：
可选的点的索引：0,1,2,3（对应点 A0,B0,C0,D0）
要选 ceil(4*0.5)=2 个点

第1步：随机选第一个点，假设随机选到索引 2（点 C0）

第2步：找离已选点集最远的点

已选点集：{2}

计算每个未选点到索引2的距离：

点0（A0）到点2的距离 = √[(0-0)² + (0-1)² + (0-0)²] = √(0+1+0) = 1.0

点1（B0）到点2的距离 = √[(1-0)² + (0-1)² + (0-0)²] = √(1+1+0) = 1.414

点3（D0）到点2的距离 = √[(0-0)² + (0-1)² + (1-0)²] = √(0+1+1) = 1.414

最远距离是 1.414，有两个点并列（点1和点3）。假设算法选择索引 1（点B0）

形状0的采样结果：索引 [2, 1]

对形状1（batch 1）：
可选的点的索引：4,5,6,7（对应点 A1,B1,C1,D1）
要选 2 个点

第1步：随机选第一个点，假设随机选到索引 5（点B1）

第2步：找最远的点

已选点集：{5}

计算未选点到索引5的距离：

点4（A1）到点5的距离 = √[(2-3)² + (2-2)² + (2-2)²] = √(1+0+0) = 1.0

点6（C1）到点5的距离 = √[(2-3)² + (3-2)² + (2-2)²] = √(1+1+0) = 1.414

点7（D1）到点5的距离 = √[(2-3)² + (2-2)² + (3-2)²] = √(1+0+1) = 1.414

最远距离 1.414，有两个点并列。假设算法选择索引 7（点D1）

形状1的采样结果：索引 [5, 7]

4.2 最终 idx
python
idx = [2, 1, 5, 7]  # flattened 中的索引
# 前2个是形状0的，后2个是形状1的
五、第四步：还原成 batch 形式
python
sampled_pc = flattened[idx].view(B, -1, 3)
view 的规则
所有维度的乘积必须等于原张量的元素总数

-1 是一个占位符，表示“让 PyTorch 自动计算这个维度的大小”

# sampled_pc.shape = [2, 2, 3]
中间这个2代表最后fps采样了2个点

5.1 先用索引取出点
python
flattened[2] = [0.0, 1.0, 0.0]  # 点C0
flattened[1] = [1.0, 0.0, 0.0]  # 点B0
flattened[5] = [3.0, 2.0, 2.0]  # 点B1
flattened[7] = [2.0, 2.0, 3.0]  # 点D1
5.2 重新排列成 [B, num_latents, 3]
python
sampled_pc = [
    # 形状0的2个采样点
    [[0.0, 1.0, 0.0],  # 点C0（原索引2）
     [1.0, 0.0, 0.0]], # 点B0（原索引1）
    
    # 形状1的2个采样点
    [[3.0, 2.0, 2.0],  # 点B1（原索引5）
     [2.0, 2.0, 3.0]]  # 点D1（原索引7）
]
        '''
        ######用 PointEmbed 把 3D 坐标变成 512 维特征向量

        sampled_pc_embeddings = self.point_embed(sampled_pc)#512个点，输入[B, 512, 3]，PointEmbed类的forward

        pc_embeddings = self.point_embed(pc)#全部 2048 个点，输出：[B, 2048, 512]（每个点变成 512 维向量）

        cross_attn, cross_ff = self.cross_attend_blocks
        '''
        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim=512, dim=512, heads = 1, dim_head = dim=512), context_dim = dim=512),
            PreNorm(dim, FeedForward(dim))
        ])

        class PreNorm(nn.Module):
        def __init__(self, dim, fn, context_dim = None):
            super().__init__()
            self.fn = fn
            self.norm = nn.LayerNorm(dim)
            self.norm_context = nn.LayerNorm(context_dim) if exists(context_dim) else None
        先做 LayerNorm，再调用函数 fn。
        dim = 512（特征维度）

        fn = Attention(...)

        context_dim = dim = 512

        Attention(dim, dim, heads = 1, dim_head = dim)
        class Attention(nn.Module):
        def __init__(self, query_dim, context_dim = None, heads = 8, dim_head = 64, drop_path_rate = 0.0):
        第一个 dim：query 的维度（512）

        第二个 dim：context 的维度（512）

        heads = 1：只用单头注意力（不是多头）因为cross-attention只需要一个头

        dim_head = dim：每个头的维度等于总维度（512）因为只是用单头注意力机制


        注意这里是init初始化
        因为cross_attend_blocks是在AutoEncoder的__init__方法里定义的
        在 __init__ 方法中

        用了 Attention( 和 FeedForward( 这样直接的类名

        参数是 dim、heads=1 等配置和init里的参数匹配
        '''

        x = cross_attn(sampled_pc_embeddings, context = pc_embeddings, mask = None) + sampled_pc_embeddings
        
        '''
        注意这里是用到了forward方法里的 cross_attn 和 cross_ff
        因为在 encode 方法中

        用的是变量 cross_attn 和 cross_ff，不是直接的类名

        参数是张量 sampled_pc_embeddings 和 pc_embeddings复合forward函数的输入要求


        cross-attention：采样点（query）从全部点（context）聚合信息

        为什么用残差连接（+ x）？
防止梯度消失，让网络可以堆得很深（24 层）

        sampled_pc_embeddings=> [B, 512, 512]（512 个采样点，每个点 512 维特征）
        pc_embeddings => [B, 2048, 512]（全部点，每个点 512 维特征）
        heads = 1
        query_dim=512
        context_dim=512
        inner_dim = dim_head * heads = 512
        q = self.to_q(x)= [B, 512, 512]
        k = self.to_k(context) = [B, 2048, 512]
        v = self.to_v(context) = [B, 2048, 512]
        
        einsum 计算每个 query 和每个 key 的点积
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        结果形状：[2, 512, 2048]

        attn = sim.softmax(dim = -1)  # 对最后一个维度（key 维度）做 softmax
        结果 attn 形状 [2, 512, 2048]，每行（每个 query 对 2048 个 key 的权重）和为 1
        
        out = einsum('b i j, b j d -> b i d', attn, v)
        attn：[2, 512, 2048]（权重）
        v：[2, 2048, 512]（value）
        输出 out：[2, 512, 512]

        out = rearrange(out, '(b h) n d -> b n (h d)', h = h)合并多头
        当 h=1 时：
        (b h) = 2 → b = 2
        (h d) = 512
        out 形状 [2, 512, 512]（没变）

        return self.drop_path(self.to_out(out))
        to_out：nn.Linear(512, 512)，把结果投影回原始维度
        drop_path：随机丢弃整个样本（正则化）
        '''
        x = cross_ff(x) + x
        '''
        def forward(self, x):
        return self.drop_path(self.net(x))
        '''
        return x#x=[B, 512, 512]


    def decode(self, x, queries):
        # x=(latents): B x 512 x 512 
    # queries=points: [B, 2048, 3]

        # 1. 多层 self-attention 让 latents 之间互相交流
        for self_attn, self_ff in self.layers:
            x = self_attn(x) + x # [B, 512, 512] → [B, 512, 512]
            x = self_ff(x) + x # [B, 512, 512] → [B, 512, 512]

        ''''
        for i in range(depth):
            self.layers.append(nn.ModuleList([
                get_latent_attn(**cache_args),
                get_latent_ff(**cache_args)
            ]))
        get_latent_attn = lambda: PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, drop_path_rate=0.1))
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim, drop_path_rate=0.1))
        注意以上实现初始化init
        后面x = self_attn(x) + x x = self_ff(x) + x 才会调用到了 forward 方法
        
        for self_attn, self_ff in self.layers: 迭代 depth=24 层

        x = self_attn(x) + x：每层的 self-attention，带残差连接

        x = self_ff(x) + x：每层的 feedforward，带残差连接
        这样 latents 之间可以互相交流信息，逐渐提取全局特征。
        '''

         # 2. 对查询点做位置编码
        queries_embeddings = self.point_embed(queries)# [B, 2048, 3] → [B, 2048, 512]
        '''
        queries_embeddings = self.point_embed(queries) # [B, 2048, 512]
        '''
        # 3. Cross-attention：用查询点作为 query，x=latents 作为 key/value，让查询点从 latents 中提取信息
        latents = self.decoder_cross_attn(queries_embeddings, context = x)
        '''
        query：queries_embeddings [B, 2048, 512]
        key/value：x [B, 512, 512]
        self.decoder_cross_attn = 
        PreNorm(queries_dim, Attention(queries_dim, dim, heads = 1, dim_head = dim), context_dim = dim)
        latents=[B, 2048, 512]（每个查询点的特征向量）
        '''
         # 4. 可选 FFN
        if exists(self.decoder_ff):
            latents = latents + self.decoder_ff(latents)


        '''
        self.to_outputs = nn.Linear(queries_dim=512, output_dim=1) if exists(output_dim) else nn.Identity()
        '''
         # 5. 输出 occupancy logits
        return self.to_outputs(latents)
        # [B, 2048, 512] → [B, 2048, 1]

    def forward(self, pc, queries):
        x = self.encode(pc) # 编码点云得到 latents=[B, 512, 512]

        o = self.decode(x, queries).squeeze(-1) # 解码查询点的 occupancy

        return {'logits': o}
# 主模型
class KLAutoEncoder(nn.Module):
    #和 AutoEncoder 几乎一样，只在编码器后加了 KL 压缩：
    def __init__(
        self,
        *,
        depth=24,
        dim=512,
        queries_dim=512,
        output_dim = 1,
        num_inputs = 2048,
        num_latents = 512,
        latent_dim = 64,
        heads = 8,
        dim_head = 64,
        weight_tie_layers = False,
        decoder_ff = False,
        # ========== 新增 Nested Dropout 参数 ==========
        nested_dropout=True,           # 是否启用
        fixed_k_epochs=50,             # 前50个epoch用固定k
        fixed_k=512                  # 固定k阶段保留全部512个latent
    ):
        super().__init__()

        self.depth = depth
        # ========== 新增：Nested Dropout 设置 ==========
        self.nested_dropout = nested_dropout
        self.fixed_k_epochs = fixed_k_epochs
        self.fixed_k = fixed_k
        # k 的取值范围（2的幂次，1到512）
        self.nd_rates = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
         # 新增：用于统计 k 分布
        self.k_stats = []  # 存储每个 batch 的 k 值
        self.num_inputs = num_inputs
        self.num_latents = num_latents

        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads = 1, dim_head = dim), context_dim = dim),
            PreNorm(dim, FeedForward(dim))
        ])

        self.point_embed = PointEmbed(dim=dim)

        get_latent_attn = lambda: PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, drop_path_rate=0.1))
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim, drop_path_rate=0.1))
        get_latent_attn, get_latent_ff = map(cache_fn, (get_latent_attn, get_latent_ff))
        #这是定义解码器中的 self-attention 层的工厂函数。
        self.layers = nn.ModuleList([])
        cache_args = {'_cache': weight_tie_layers}

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                get_latent_attn(**cache_args),
                get_latent_ff(**cache_args)
            ]))

        self.decoder_cross_attn = PreNorm(queries_dim, Attention(queries_dim, dim, heads = 1, dim_head = dim), context_dim = dim)
        self.decoder_ff = PreNorm(queries_dim, FeedForward(queries_dim)) if decoder_ff else None

        self.to_outputs = nn.Linear(queries_dim, output_dim) if exists(output_dim) else nn.Identity()
        
        ## 新增：压缩到 latent_dim(看kl_d512_m512_l32  就是latent_dim=32) 的层
        self.proj = nn.Linear(latent_dim, dim)# 解码时投影回原维度
        '''从原来KL压到多少维度投影回512维'''

        self.mean_fc = nn.Linear(dim, latent_dim)


        self.logvar_fc = nn.Linear(dim, latent_dim)


    def encode(self, pc):
        # ... 和 AutoEncoder 相同，得到 x: B x 512 x 512 ...
        # pc: B x N x 3
        B, N, D = pc.shape
        assert N == self.num_inputs
        
        ###### fps
        flattened = pc.view(B*N, D)

        batch = torch.arange(B).to(pc.device)
        batch = torch.repeat_interleave(batch, N)

        pos = flattened

        ratio = 1.0 * self.num_latents / self.num_inputs

        idx = fps(pos, batch, ratio=ratio)

        sampled_pc = pos[idx]
        sampled_pc = sampled_pc.view(B, -1, 3)
        ######

        sampled_pc_embeddings = self.point_embed(sampled_pc)

        pc_embeddings = self.point_embed(pc)

        cross_attn, cross_ff = self.cross_attend_blocks

        x = cross_attn(sampled_pc_embeddings, context = pc_embeddings, mask = None) + sampled_pc_embeddings
        x = cross_ff(x) + x
        #[B, 512, 512]

         # 新增：压缩到 latent_dim
        mean = self.mean_fc(x)# B x 512 x latent_dim
        logvar = self.logvar_fc(x)# B x 512 x latent_dim

        posterior = DiagonalGaussianDistribution(mean, logvar)
        x = posterior.sample()# 重参数化采样    
        kl = posterior.kl()# KL 损失

        return kl, x


    def decode(self, x, queries):

        x = self.proj(x) # 从 latent_dim 投影回 dim (512)
        '''
        ## 新增：压缩到 latent_dim(看kl_d512_m512_l32  就是latent_dim=32) 的层
        self.proj = nn.Linear(latent_dim, dim)# 解码时投影回原维度
        '''

        for self_attn, self_ff in self.layers:
            x = self_attn(x) + x
            x = self_ff(x) + x

        # cross attend from decoder queries to latents
        queries_embeddings = self.point_embed(queries)
        latents = self.decoder_cross_attn(queries_embeddings, context = x)

        # optional decoder feedforward
        if exists(self.decoder_ff):
            latents = latents + self.decoder_ff(latents)
        
        return self.to_outputs(latents)#            这个结果是Occupancy Logit不是SDF， 只是置信度分数，sigmoid(logits) = 0.5 等价于 logits = 0，所以 Marching Cubes 用 threshold=0 提取的就是 logits=0 的等值面，即物体的表面。


    def forward(self, pc, queries, epoch=None):
        kl, x = self.encode(pc)
        current_ks = None
        
        if self.training and self.nested_dropout:
            B, M, D = x.shape
            
            if epoch is not None and epoch < self.fixed_k_epochs:
                x[:, self.fixed_k:, :] = 0
                fixed_k = min(self.fixed_k, M)
                current_ks = torch.full((B,), fixed_k, device=x.device, dtype=torch.long)#丢弃第 fixed_k 个之后的 latent
                # 记录每个样本使用的 k 值（全是 fixed_k）
                if not hasattr(self, '_logged_fixed_k'):
                    print(f"[Epoch {epoch}] Using fixed k={self.fixed_k} (phase 1)")
                    self._logged_fixed_k = True
            else:
                # 每个样本独立随机 k
                indices = torch.randint(0, len(self.nd_rates), (B,), device=x.device)
                ks = torch.tensor([self.nd_rates[i] for i in indices], device=x.device)
                ks = torch.clamp(ks, max=M)#限制 k 的最大值不能超过 latent 的总数量 M（512）。
                current_ks = ks
                
                # 记录 k 值用于统计（不打印）
                self.k_stats.extend(ks.cpu().tolist())
                
                mask = torch.arange(M, device=x.device).unsqueeze(0) < ks.unsqueeze(1)
                x = x * mask.unsqueeze(-1).float()
        
        o = self.decode(x, queries).squeeze(-1)
        out = {'logits': o, 'kl': kl}
        if current_ks is not None:
            out['k'] = current_ks
        return out
    def get_k_stats(self):
        """获取 k 的统计信息"""
        if not self.k_stats:
            return None
        stats = {
            'mean': np.mean(self.k_stats),
            'std': np.std(self.k_stats),
            'min': np.min(self.k_stats),
            'max': np.max(self.k_stats),
            'distribution': {
                k: self.k_stats.count(k) for k in set(self.k_stats)
            }
        }
        return stats
    
    def reset_k_stats(self):
        """重置统计"""
        self.k_stats = []
# 模型创建函数
def create_autoencoder(dim=512, M=512, latent_dim=64, N=2048, determinisitc=False,
                       nested_dropout=True, fixed_k_epochs=50, fixed_k=512):  # ← 新增参数
    if determinisitc:
        model = AutoEncoder(
            depth=24,
            dim=dim,
            queries_dim=dim,
            output_dim=1,
            num_inputs=N,
            num_latents=M,
            heads=8,
            dim_head=64,
        )
    else:
        model = KLAutoEncoder(
            depth=24,
            dim=dim,
            queries_dim=dim,
            output_dim=1,
            num_inputs=N,
            num_latents=M,
            latent_dim=latent_dim,
            heads=8,
            dim_head=64,
            nested_dropout=nested_dropout,      # ← 传递
            fixed_k_epochs=fixed_k_epochs,      # ← 传递
            fixed_k=fixed_k,                    # ← 传递
        )
    return model
# 模型创建函数
def kl_d512_m512_l512(N=2048):
    '''
    kl：有 KL 压缩

d512：特征维度 512

m512：latent 数量 512

l32：压缩后 latent 维度 32
    '''
    return create_autoencoder(
        dim=512, M=512, latent_dim=8, N=N, 
        deterministic=False,
        nested_dropout=True,      # ← 启用
        fixed_k_epochs=50,        # ← 前50个epoch固定k
        fixed_k=512               # ← 固定保留全部512个latent
    )
    
def kl_d512_m512_l64(N=2048):
    return create_autoencoder(dim=512, M=512, latent_dim=64, N=N, determinisitc=False)

def kl_d512_m512_l32(N=2048):# latent_dim=32
    return create_autoencoder(dim=512, M=512, latent_dim=32, N=N, determinisitc=False)

def kl_d512_m512_l16(N=2048):
    return create_autoencoder(dim=512, M=512, latent_dim=16, N=N, determinisitc=False)

def kl_d512_m512_l8(N=2048):
    return create_autoencoder(dim=512, M=512, latent_dim=8, N=N, determinisitc=False)

def kl_d512_m512_l4(N=2048):
    return create_autoencoder(dim=512, M=512, latent_dim=4, N=N, determinisitc=False)

def kl_d512_m512_l2(N=2048):
    return create_autoencoder(dim=512, M=512, latent_dim=2, N=N, determinisitc=False)

def kl_d512_m512_l1(N=2048):
    return create_autoencoder(dim=512, M=512, latent_dim=1, N=N, determinisitc=False)

# 模型创建函数
def ae_d512_m512(N=2048):
    return create_autoencoder(dim=512, M=512, N=N, determinisitc=True)

def ae_d512_m256(N=2048):
    return create_autoencoder(dim=512, M=256, N=N, determinisitc=True)

def ae_d512_m128(N=2048):
    return create_autoencoder(dim=512, M=128, N=N, determinisitc=True)

def ae_d512_m64(N=2048):
    return create_autoencoder(dim=512, M=64, N=N, determinisitc=True)

###
def ae_d256_m512(N=2048):
    return create_autoencoder(dim=256, M=512, N=N, determinisitc=True)

def ae_d128_m512(N=2048):
    return create_autoencoder(dim=128, M=512, N=N, determinisitc=True)

def ae_d64_m512(N=2048):
    return create_autoencoder(dim=64, M=512, N=N, determinisitc=True)