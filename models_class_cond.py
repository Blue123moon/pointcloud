import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange

from timm.models.layers import DropPath

import numpy as np

def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

class PositionalEmbedding(torch.nn.Module):
    '''
    把一个标量（如噪声水平 sigma 或时间步 t）编码成一个高维向量  和之前的PointEmbed
    '''
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        '''
        num_channels=256
        '''
        super().__init__()
        self.num_channels = num_channels # 输出向量的维度
        self.max_positions = max_positions# 最大位置值
        self.endpoint = endpoint# 是否包含端点

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
        '''
        torch.arange(0, num_channels//2)：生成从 0 到 num_channels//2 - 1 的整数序列

如果 num_channels=256，则 num_channels//2=128，得到 [0, 1, 2, ..., 127]
        '''
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        '''
        归一化：把 freqs 缩放到 [0, 1] 之间

如果 endpoint=False，除以 num_channels//2（即 128），freqs 范围 [0, 1)

如果 endpoint=True，除以 num_channels//2 - 1（即 127），freqs 范围 [0, 1]
        '''
        freqs = (1 / self.max_positions) ** freqs
        '''
        计算每个频率的实际值

(1/10000)^freqs，freqs=0 → 1，freqs=1 → 0.0001，freqs=2 → 1e-8，...

这样频率按指数递减，覆盖从高频到低频的多个尺度

结果：freqs 是一个长度为 num_channels//2 的向量，包含递减的频率值。
        '''
        x = x.ger(freqs.to(x.dtype))
        '''
        x 是输入标量，比如 x = 0.5

x.ger(freqs) 计算外积：x * freqs

结果：[0.5, 0.5*0.1=0.05, 0.5*0.01=0.005, 0.5*0.001=0.0005] = [0.5, 0.05, 0.005, 0.0005]
        '''
        x = torch.cat([x.cos(), x.sin()], dim=1)
        '''
        对每个值取 cos 和 sin

cos([0.5, 0.05, 0.005, 0.0005]) = [0.8776, 0.9988, 0.9999, 1.0000]

sin([0.5, 0.05, 0.005, 0.0005]) = [0.4794, 0.0500, 0.0050, 0.0005]

拼接得到 8 维向量：[0.8776, 0.9988, 0.9999, 1.0000, 0.4794, 0.0500, 0.0050, 0.0005]


        '''
        return x

class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads

        if context_dim is None:
            context_dim = query_dim

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None):
        h = self.heads

        q = self.to_q(x)

        if context is None:
            context = x

        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(
            t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        sim = torch.einsum('b i d, b j d -> b i j', q, k) * self.scale

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = torch.einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        if dim_out is None:
            dim_out = dim

        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)

class AdaLayerNorm(nn.Module):
    '''
    传统 LayerNorm：所有样本使用相同的 scale 和 shift（可学习参数）

自适应 LayerNorm：根据时间步动态生成 scale 和 shif
    '''
    def __init__(self, n_embd):
        '''
        参数 n_embd
特征维度（如 512）

和输入 x 的最后一维相同
        '''
        super().__init__()

        self.silu = nn.SiLU()
        '''SiLU 激活函数：silu(x) = x * sigmoid(x)

也叫 Swish 激活，比 ReLU 更平滑'''
        self.linear = nn.Linear(n_embd, n_embd*2)
        '''
        线性层：n_embd → n_embd * 2

输出是 scale 和 shift 的拼接'''
        self.layernorm = nn.LayerNorm(n_embd, elementwise_affine=False)
        '''
        elementwise_affine=False：不使用可学习的 scale 和 shift

只做中心化和归一化：(x - mean) / std

真正的 scale 和 shift 由时间步动态生成
        '''
    def forward(self, x, timestep):
        emb = self.linear(timestep)# 1. 线性投影
        scale, shift = torch.chunk(emb, 2, dim=2)# 2. 切分成 scale 和 shift
        x = self.layernorm(x) * (1 + scale) + shift# 3. 自适应归一化
        return x
'''

四、用数字例子演示
假设：

B=2, N=512, n_embd=4（简化）

时间步嵌入 timestep 形状 [2, 1, 4]

输入 x 形状 [2, 512, 4]

4.1 输入数据
python
# 假设一个样本的第一个 token
x[0, 0] = [1.0, 2.0, 3.0, 4.0]

# 时间步嵌入
timestep[0, 0] = [0.1, 0.2, 0.3, 0.4]
4.2 第一步：线性投影
python
emb = linear(timestep)  # [2,1,4] → [2,1,8]
# 假设输出
emb[0,0] = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
4.3 第二步：切分成 scale 和 shift
python
scale = emb[0,0, :4] = [0.5, 0.6, 0.7, 0.8]
shift = emb[0,0, 4:] = [0.9, 1.0, 1.1, 1.2]
4.4 第三步：归一化
python
# 计算均值和标准差
mean = (1.0+2.0+3.0+4.0)/4 = 2.5
std = sqrt(((1-2.5)²+(2-2.5)²+(3-2.5)²+(4-2.5)²)/4)
    = sqrt((2.25+0.25+0.25+2.25)/4) = sqrt(5/4) = sqrt(1.25) = 1.118

# 标准化
norm_x = (x - mean) / std = [-1.5/1.118, -0.5/1.118, 0.5/1.118, 1.5/1.118]
       = [-1.341, -0.447, 0.447, 1.341]

# 自适应缩放和偏移
output = norm_x * (1 + scale) + shift
       = [-1.341*1.5, -0.447*1.6, 0.447*1.7, 1.341*1.8] + [0.9, 1.0, 1.1, 1.2]
       = [-2.0115, -0.7152, 0.7599, 2.4138] + [0.9, 1.0, 1.1, 1.2]
       = [-1.1115, 0.2848, 1.8599, 3.6138]
'''
class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True):
        '''
        [BasicTransformerBlock(inner_dim=512, n_heads=8, d_head=64, dropout=dropout, context_dim=context_dim=None)
                for _ in range(depth)]
    BasicTransformerBlock 是一个标准的 Transformer 层，包含三个主要操作：

Self-Attention：让序列中的元素互相交流

Cross-Attention：从条件嵌入中提取信息（可选）

FeedForward：非线性变换

dim	特征维度	512
n_heads	注意力头数	8
d_head	每个头的维度	64
dropout	Dropout 概率	0.0
context_dim	条件嵌入维度	512（类别嵌入）
gated_ff	FFN 是否使用门控	True
checkpoint	是否使用梯度检查点	True
        '''
        super().__init__()
        # 1. Self-Attention（没有 context，就是自注意力）
        self.attn1 = CrossAttention(
            query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention
        # 2. FeedForward
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        # 3. Cross-Attention（有 context，从条件中提取信息）
        self.attn2 = CrossAttention(query_dim=dim, context_dim=context_dim,
                                    heads=n_heads, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        self.norm1 = AdaLayerNorm(dim)
        '''
        AdaLayerNorm 是自适应层归一化：

输入：x 和时间步嵌入 t  在下面forward函数有这个t
1.1 加噪过程（前向）
从一个干净的图像（或 latent）开始，逐步添加噪声，直到变成完全随机的噪声。

text
干净数据 → 加一点噪声 → 再加噪声 → ... → 完全随机噪声
   t=0        t=1         t=2              t=T
t 就是时间步，表示加噪的进度

t=0：完全干净

t=T：完全噪声

1.2 去噪过程（反向）
学习从噪声开始，逐步去噪，恢复成干净数据。

text
完全随机噪声 → 去一点噪声 → 再去噪声 → ... → 干净数据
   t=T          t=T-1        t=T-2            t=0


在 AdaLayerNorm 中
python
x = self.norm1(x, t)  # t 就是 sigma 的编码
时间步 t 被编码成嵌入，然后注入到每个 Transformer 层，告诉网络当前噪声水平。


输出：归一化后的 x

归一化的参数（scale 和 shift）是由时间步动态生成的
        '''
        self.norm2 = AdaLayerNorm(dim)
        self.norm3 = AdaLayerNorm(dim)
        self.checkpoint = checkpoint

        init_values = 0
        drop_path = 0.0


        self.ls1 = LayerScale(
            dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()

        self.ls2 = LayerScale(
            dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()

        self.ls3 = LayerScale(
            dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path3 = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, t, context=None):
        x = self.drop_path1(self.ls1(self.attn1(self.norm1(x, t)))) + x
        x = self.drop_path2(self.ls2(self.attn2(self.norm2(x, t), context=context))) + x
        x = self.drop_path3(self.ls3(self.ff(self.norm3(x, t)))) + x
        return x

class LatentArrayTransformer(nn.Module):
    """
    LatentArrayTransformer 是去噪的主体，它接收带噪声的 latent，输出更干净的 latent。
    Transformer block for image-like data.
    First, project the input (aka embedding)
    and reshape to b, t, d.
    Then apply standard transformer action.
    Finally, reshape to image
    """
    '''
    self.model = LatentArrayTransformer(in_channels=channels=8, t_channels=256, n_heads=n_heads=8, d_head=d_head=64, depth=depth=24)
    输入：latent 序列 [B, N, C]（B个样本，N个latent，每个C维）

输出：同样形状的序列

特点：结合了时间步嵌入和条件嵌入
    '''

    def __init__(self, in_channels, t_channels, n_heads, d_head,
                 depth=1, dropout=0., context_dim=None, out_channels=None):
        '''
        in_channels	输入 latent 的维度	8（latent_dim）
t_channels	时间步编码的维度	256
n_heads	多头注意力的头数	8
d_head	每个头的维度	64
depth	Transformer 层数	12 或 24
dropout	Dropout 概率	0.0
context_dim	条件嵌入的维度	512（类别嵌入）
out_channels	输出维度（None 表示和输入相同）	None
        '''
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head#inner_dim 是 Transformer 内部的特征维度,输入先被投影到这个维度，处理后再投影回去

        self.t_channels = t_channels

        self.proj_in = nn.Linear(in_channels, inner_dim, bias=False)
        '''
        投影
        输入：[B, N, in_channels]（如 8 维）

输出：[B, N, inner_dim]（如 512 维）
        '''

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim)
                for _ in range(depth)]
        )
        '''
        创建 depth 层 BasicTransformerBlock，每层包含：

Self-Attention

Cross-Attention（如果有 context）

FeedForward
        '''

        self.norm = nn.LayerNorm(inner_dim)

        if out_channels is None:
            self.proj_out = zero_module(nn.Linear(inner_dim, in_channels, bias=False))
        #zero_module：把线性层的权重初始化为 0，让网络开始时输出接近 0
        #输出投影：[B, N, inner_dim] → [B, N, in_channels]
        else:
            self.num_cls = out_channels
            self.proj_out = zero_module(nn.Linear(inner_dim, out_channels, bias=False))

        self.context_dim = context_dim

        self.map_noise = PositionalEmbedding(t_channels)
        #时间步 t（即噪声水平 sigma）会被编码成嵌入，注入到 Transformer 中。

        self.map_layer0 = nn.Linear(in_features=t_channels, out_features=inner_dim)# 256 → 512
        self.map_layer1 = nn.Linear(in_features=inner_dim, out_features=inner_dim)# 512 → 512


        # ###
        # self.pos_emb = nn.Embedding(512, inner_dim)
        # ###

    def forward(self, x, t, cond=None):

        t_emb = self.map_noise(t)[:, None]
        '''
        self.map_noise(t)

输入：t [B]（噪声水平） 时间步（告诉模型噪声多大）

输出：[B, t_channels]（256 维的位置编码）

[:, None]

增加一个维度：[B, 1, 256]
        '''
        t_emb = F.silu(self.map_layer0(t_emb))
        '''
        线性层：256 → 512

SiLU 激活
        '''
        t_emb = F.silu(self.map_layer1(t_emb))
        '''
        线性层：512 → 512

再次 SiLU 激活
        '''

        x = self.proj_in(x)
        '''
        输入 x：[B, N, in_channels]（如 8 维）

输出：[B, N, inner_dim]（如 512 维
        '''
        # ###
        # x = x + self.pos_emb.weight[None]
        # ###

        for block in self.transformer_blocks:
            x = block(x, t_emb, context=cond)
            '''
            每层 BasicTransformerBlock 接收：

x：latent 序列 [B, N, 512]

t_emb：时间步嵌入 [B, 1, 512]

cond：条件嵌入（如类别嵌入）[B, 1, 512

 为什么 Self-Attention 能帮助去噪？
因为 latent 之间不是独立的！

例如，一个椅子的 512 个 latent：

椅背的 latent 和椅座的 latent 有空间关系

Self-Attention 让它们互相"看到"对方

如果一个 latent 被噪声破坏，可以从其他相关的 latent 获取信息来修复

类比：如果你要修复一张模糊的照片，你知道鼻子应该在眼睛下面，嘴巴在鼻子下面。即使某个部位模糊了，你也可以从其他部位推断出来。
            '''
        
        x = self.norm(x)

        x = self.proj_out(x)#线性投影回原始维度 [B, N, in_channels]
        return x

def edm_sampler(
    net, latents, class_labels=None, randn_like=torch.randn_like,
    num_steps=18, sigma_min=0.002, sigma_max=80, rho=7,
    # S_churn=40, S_min=0.05, S_max=50, S_noise=1.003,
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
):
    '''
    edm_sampler 实现了 EDM 的采样算法，通过 18 步从完全随机噪声逐步去噪，最终得到干净的 latent 向量。
    完全噪声latents = rnd.randn([batch_size, self.n_latents, self.channels], device=device)

    edm_sampler(self, latents, cond, randn_like=rnd.randn_like)

     net,                    # 扩散模型 (EDMPrecond 实例)
    latents,                # 初始噪声 [B, 512, 8]
    class_labels=None,      # 类别标签
    randn_like=torch.randn_like,  # 随机数生成函数
    num_steps=18,           # 去噪步数
    sigma_min=0.002,        # 最小噪声水平
    sigma_max=80,           # 最大噪声水平
    rho=7,                  # 噪声调度参数
    S_churn=0,              # 增加噪声的参数（设为0表示不增加）
    '''
    # Adjust noise levels based on what's supported by the network.
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)
    '''确保噪声水平在模型支持的范围内。
    
    '''
    # Time step discretization.噪声水平调度
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    # step_indices = [0, 1, 2, ..., 17]
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        #计算每一步的噪声水平t[i] = [σ_max^(1/ρ) + i/(N-1) × (σ_min^(1/ρ) - σ_max^(1/ρ))] ^ ρ

    #添加终点,结果：t_steps 有 19 个值：[σ_max, ..., σ_min, 0]
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])]) # t_N = 0

    # 主采样循环
    x_next = latents.to(torch.float64) * t_steps[0]
    '''
    latents 是标准正态噪声（均值0，方差1）

乘以最大噪声水平 σ_max，得到初始状态 x_T

例如：如果 σ_max=80，则 x_T 的方差 ≈ 80²
    '''
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1
        # t_cur: 当前噪声水平
    # t_next: 下一噪声水平
        x_cur = x_next

        #  增加噪声
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = net.round_sigma(t_cur + gamma * t_cur)
        x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * randn_like(x_cur)

        # Euler step.
        denoised = net(x_hat, t_hat, class_labels).to(torch.float64)
        d_cur = (x_hat - denoised) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur

        # Apply 2nd order correction.
        if i < num_steps - 1:
            denoised = net(x_next, t_next, class_labels).to(torch.float64)
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

    return x_next#返回 x (干净 latent [B,512,8])

def ablation_sampler(
    net, latents, class_labels=None, randn_like=torch.randn_like,
    num_steps=512, sigma_min=None, sigma_max=None, rho=7,
    solver='euler', discretization='vp', schedule='linear', scaling='none',
    epsilon_s=1e-3, C_1=0.001, C_2=0.008, M=1000, alpha=1,
    S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
    replace_noise=None,
):
    assert solver in ['euler', 'heun']
    assert discretization in ['vp', 've', 'iddpm', 'edm']
    assert schedule in ['vp', 've', 'linear']
    assert scaling in ['vp', 'none']

    # Helper functions for VP & VE noise level schedules.
    vp_sigma = lambda beta_d, beta_min: lambda t: (np.e ** (0.5 * beta_d * (t ** 2) + beta_min * t) - 1) ** 0.5
    vp_sigma_deriv = lambda beta_d, beta_min: lambda t: 0.5 * (beta_min + beta_d * t) * (sigma(t) + 1 / sigma(t))
    vp_sigma_inv = lambda beta_d, beta_min: lambda sigma: ((beta_min ** 2 + 2 * beta_d * (sigma ** 2 + 1).log()).sqrt() - beta_min) / beta_d
    ve_sigma = lambda t: t.sqrt()
    ve_sigma_deriv = lambda t: 0.5 / t.sqrt()
    ve_sigma_inv = lambda sigma: sigma ** 2

    # Select default noise level range based on the specified time step discretization.
    if sigma_min is None:
        vp_def = vp_sigma(beta_d=19.9, beta_min=0.1)(t=epsilon_s)
        sigma_min = {'vp': vp_def, 've': 0.02, 'iddpm': 0.002, 'edm': 0.002}[discretization]
    if sigma_max is None:
        vp_def = vp_sigma(beta_d=19.9, beta_min=0.1)(t=1)
        sigma_max = {'vp': vp_def, 've': 100, 'iddpm': 81, 'edm': 80}[discretization]

    # Adjust noise levels based on what's supported by the network.
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)

    # Compute corresponding betas for VP.
    vp_beta_d = 2 * (np.log(sigma_min ** 2 + 1) / epsilon_s - np.log(sigma_max ** 2 + 1)) / (epsilon_s - 1)
    vp_beta_min = np.log(sigma_max ** 2 + 1) - 0.5 * vp_beta_d

    # Define time steps in terms of noise level.
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    if discretization == 'vp':
        orig_t_steps = 1 + step_indices / (num_steps - 1) * (epsilon_s - 1)
        sigma_steps = vp_sigma(vp_beta_d, vp_beta_min)(orig_t_steps)
    elif discretization == 've':
        orig_t_steps = (sigma_max ** 2) * ((sigma_min ** 2 / sigma_max ** 2) ** (step_indices / (num_steps - 1)))
        sigma_steps = ve_sigma(orig_t_steps)
    elif discretization == 'iddpm':
        u = torch.zeros(M + 1, dtype=torch.float64, device=latents.device)
        alpha_bar = lambda j: (0.5 * np.pi * j / M / (C_2 + 1)).sin() ** 2
        for j in torch.arange(M, 0, -1, device=latents.device): # M, ..., 1
            u[j - 1] = ((u[j] ** 2 + 1) / (alpha_bar(j - 1) / alpha_bar(j)).clip(min=C_1) - 1).sqrt()
        u_filtered = u[torch.logical_and(u >= sigma_min, u <= sigma_max)]
        sigma_steps = u_filtered[((len(u_filtered) - 1) / (num_steps - 1) * step_indices).round().to(torch.int64)]
    else:
        assert discretization == 'edm'
        sigma_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho

    # Define noise level schedule.
    if schedule == 'vp':
        sigma = vp_sigma(vp_beta_d, vp_beta_min)
        sigma_deriv = vp_sigma_deriv(vp_beta_d, vp_beta_min)
        sigma_inv = vp_sigma_inv(vp_beta_d, vp_beta_min)
    elif schedule == 've':
        sigma = ve_sigma
        sigma_deriv = ve_sigma_deriv
        sigma_inv = ve_sigma_inv
    else:
        assert schedule == 'linear'
        sigma = lambda t: t
        sigma_deriv = lambda t: 1
        sigma_inv = lambda sigma: sigma

    # Define scaling schedule.
    if scaling == 'vp':
        s = lambda t: 1 / (1 + sigma(t) ** 2).sqrt()
        s_deriv = lambda t: -sigma(t) * sigma_deriv(t) * (s(t) ** 3)
    else:
        assert scaling == 'none'
        s = lambda t: 1
        s_deriv = lambda t: 0

    # Compute final time steps based on the corresponding noise levels.
    t_steps = sigma_inv(net.round_sigma(sigma_steps))
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])]) # t_N = 0

    if replace_noise is None:
        noise_list = []

    # Main sampling loop.
    t_next = t_steps[0]
    x_next = latents.to(torch.float64) * (sigma(t_next) * s(t_next))
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1
        x_cur = x_next

        # Increase noise temporarily.
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= sigma(t_cur) <= S_max else 0
        t_hat = sigma_inv(net.round_sigma(sigma(t_cur) + gamma * sigma(t_cur)))
        x_hat = s(t_hat) / s(t_cur) * x_cur + (sigma(t_hat) ** 2 - sigma(t_cur) ** 2).clip(min=0).sqrt() * s(t_hat) * S_noise * randn_like(x_cur)

        # Euler step.
        h = t_next - t_hat
        if replace_noise is None:
            denoised = net(x_hat / s(t_hat), sigma(t_hat), class_labels).to(torch.float64)
            noise_list.append(denoised)
        else:
            if i >= 0 and i < 5:
                print('replace', i)
                denoised = replace_noise[i]

        d_cur = (sigma_deriv(t_hat) / sigma(t_hat) + s_deriv(t_hat) / s(t_hat)) * x_hat - sigma_deriv(t_hat) * s(t_hat) / sigma(t_hat) * denoised
        x_prime = x_hat + alpha * h * d_cur
        t_prime = t_hat + alpha * h

        # Apply 2nd order correction.
        if solver == 'euler' or i == num_steps - 1:
            x_next = x_hat + h * d_cur
        else:
            assert solver == 'heun'
            denoised = net(x_prime / s(t_prime), sigma(t_prime), class_labels).to(torch.float64)
            d_prime = (sigma_deriv(t_prime) / sigma(t_prime) + s_deriv(t_prime) / s(t_prime)) * x_prime - sigma_deriv(t_prime) * s(t_prime) / sigma(t_prime) * denoised
            x_next = x_hat + h * ((1 - 1 / (2 * alpha)) * d_cur + 1 / (2 * alpha) * d_prime)

    if replace_noise is None:
        # noise_list#.reverse()
        return x_next, noise_list
    else:
        return x_next

def random_masking(self, x, mask_ratio):
    """
    Perform per-sample random masking by per-sample shuffling.
    Per-sample shuffling is done by argsort random noise.
    x: [N, L, D], sequence
    """
    N, L, D = x.shape  # batch, length, dim
    len_keep = int(L * (1 - mask_ratio))
    
    noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
    
    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    # keep the first subset
    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

    # generate the binary mask: 0 is keep, 1 is remove
    mask = torch.ones([N, L], device=x.device)
    mask[:, :len_keep] = 0
    # unshuffle to get the binary mask
    mask = torch.gather(mask, dim=1, index=ids_restore)

    return x_masked, mask, ids_restore

class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1):
        self.P_mean = P_mean#噪声水平分布的对数均值
        self.P_std = P_std#噪声水平分布的对数标准差
        self.sigma_data = sigma_data#数据的标准差
        '''
        为什么这样设置？
扩散模型需要在不同噪声水平上训练，让网络学会从不同程度损坏的数据中恢复原始数据。这些参数控制着噪声水平的分布范围。
        '''
    def __call__(self, net, inputs, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([inputs.shape[0], 1, 1], device=inputs.device)
        
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        '''
        torch.randn([inputs.shape[0], 1, 1])

生成形状为 [B, 1, 1] 的标准正态分布随机数

例如：[[[-0.5]], [[1.2]], ...]

rnd_normal * self.P_std + self.P_mean

把标准正态分布映射到均值为 P_mean、标准差为 P_std 的分布

例如：-0.5 × 1.2 + (-1.2) = -1.8

.exp()

取指数，得到实际的噪声水平 sigma

例如：exp(-1.8) = 0.165

结果：每个样本得到一个不同的噪声水平 sigma，值域大约在 0.01 到 100 之间。
        '''

        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        '''
        这个权重是 EDM 推导出的最优加权，目的是让网络在不同噪声水平上的损失尺度一致。

简化理解：

当 sigma 很小（几乎无噪声）时，权重 ≈ 1/sigma²，很大

当 sigma 很大（全是噪声）时，权重 ≈ 1/sigma_data²，很小

这样网络在所有噪声水平上都能学到东西
        '''
        y, augment_labels = augment_pipe(inputs) if augment_pipe is not None else (inputs, None)
        '''
        
        如果有数据增强管道，对输入做增强

这里没有使用，所以 y = inputs
        '''
        n = torch.randn_like(y) * sigma
        '''
        生成和 y 相同形状的标准正态噪声

乘以 sigma，得到对应噪声水平的噪声
        '''

        D_yn = net(y + n, sigma, labels)
        '''
        输入：加噪后的数据 y + n，当前噪声水平 sigma，类别标签 labels=categories

输出：网络预测的去噪结果，应该接近原始数据 y
        '''
        loss = weight * ((D_yn - y) ** 2)
        '''
        (D_yn - y) ** 2：预测和原始数据的平方误差

weight * ...：用之前计算的权重加权

.mean()：对所有元素取平均，得到标量损失
        '''
        return loss.mean()

class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

    def randn_like(self, input):
        return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])


class EDMPrecond(torch.nn.Module):
    def __init__(self,
        n_latents = 512,# latent 的数量（每个形状有 512 个 latent）
        channels = 8, # 每个 latent 的维度
        use_fp16 = False,# 是否使用半精度
        sigma_min = 0,# 最小噪声水平
        sigma_max = float('inf'),# 最大噪声水平
        sigma_data  = 1,# 数据的标准差
        n_heads = 8,# 多头注意力的头数
        d_head = 64, # 每个头的维度
        depth = 12,# Transformer 的深度
        # depth = 6,
    ):
        super().__init__()
        self.n_latents = n_latents
        self.channels = channels
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data

        # LatentArrayTransformer 是一个处理 latent 序列的 Transformer，负责实际的去噪计算
        self.model = LatentArrayTransformer(in_channels=channels, t_channels=256, n_heads=n_heads, d_head=d_head, depth=depth)
        '''
         in_channels=channels,   # 输入通道数（latent 维度）
    t_channels=256,          # 时间步编码的维度
    n_heads=n_heads,         # 注意力头数
    d_head=d_head,           # 每个头的维度
    depth=depth              # Transformer 层数
        
    
        '''
        #创建类别嵌入层
        self.category_emb = nn.Embedding(55, n_heads * d_head)
        '''
        55：ShapeNet 有 55 个类别

n_heads * d_head：输出维度 = 8 × 64 = 512

作用：把类别标签（0-54）映射成 512 维的嵌入向量
        
        '''


    def emb_category(self, class_labels):
        return self.category_emb(class_labels).unsqueeze(1)
    '''
    输入：class_labels [B]（整数标签）

输出：[B, 1, 512]（每个类别一个 512 维向量）

unsqueeze(1) 增加一个维度，方便和 latent 序列拼接
    '''
    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        '''
        输入：加噪后的数据 y + n，当前噪声水平 sigma，类别标签 labels=categories

输出：网络预测的去噪结果，应该接近原始数据 y
        '''
        if class_labels.dtype == torch.float32:# 处理类别条件
            cond_emb = class_labels# 如果已经是嵌入，直接使用
        else:
            cond_emb = self.category_emb(class_labels).unsqueeze(1)## [B] → [B, 1, 512]

        x = x.to(torch.float32)#转成 float32
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1)
        '''
        输入 sigma 形状可能是 [B] 或 [B, 1, 1]

reshape(-1, 1, 1) 确保形状为 [B, 1, 1]

这样 sigma 可以和 x 做广播运算
        '''
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32
        '''
         确定数据类型,如果 use_fp16=True 且 force_fp32=False 且运行在 GPU 上，用 float16
        否则用 float32
        '''
        #计算 EDM 系数
        '''
        EDM 的目标是让网络学习：
D_θ(x, σ) = c_skip(σ) * x + c_out(σ) * F_θ(c_in(σ) * x, c_noise(σ))
当 σ 很小时（几乎无噪声）：c_skip ≈ 1，c_out ≈ 0 → 输出接近输入

当 σ 很大时（全是噪声）：c_skip ≈ 0，c_out ≈ σ_data → 输出全靠网络预测

这样网络不需要自己学会"什么情况下直接跳过"，系数已经处理好了。'''
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        '''
        sigma_data = 1：数据的标准差
        sigma：当前噪声水平
        假设 sigma_data = 1，sigma = 0.5
        sigma**2 = 0.25
sigma**2 + sigma_data**2 = 0.25 + 1 = 1.25
        c_skip = 1 / 1.25 = 0.8控制直接跳过网络的比重
        '''
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        '''c_out = 0.5 * 1 / sqrt(1.25) = 0.5 / 1.118 = 0.447缩放网络输出'''
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        '''c_in = 1 / sqrt(1.25) = 1 / 1.118 = 0.894缩放输入，使输入方差在不同 σ 下一致'''
        c_noise = sigma.log() / 4
        '''c_noise = log(0.5) / 4 = (-0.693) / 4 = -0.173把 σ 映射到更容易处理的范围 '''
        #调用 LatentArrayTransformer
        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), cond=cond_emb, **model_kwargs)
        '''
        输入1：c_in * x：缩放后的加噪 latent [B, 512, 8]

输入2：c_noise.flatten()：时间步编码 [B]

输入3：cond=cond_emb：类别嵌入 [B, 1, 512]
                '''


        '''
        3.1 整体流程
text
输入 x [B,512,8]
输入 t [B]
输入 cond [B,1,512]
        ↓
┌───────────────────────────────────────────────────────────┐
│ 1. 时间步编码                                              │
│    t → PositionalEmbedding → Linear → SiLU → Linear → SiLU │
│    输出 t_emb [B,1,512]                                    │
└───────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────┐
│ 2. 输入投影                                                │
│    x = proj_in(x)  [B,512,8] → [B,512,512]                │
└───────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────┐
│ 3. Transformer 层（depth 层，如 12 或 24 层）              │
│    每层做三件事：                                           │
│    - Self-Attention：latent 之间互相交流                    │
│    - Cross-Attention：从条件 cond 中提取信息                │
│    - FeedForward：非线性变换                               │
│    每步都使用 t_emb 做自适应归一化                          │
└───────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────┐
│ 4. 输出投影                                                │
│    x = norm(x) → proj_out(x)  [B,512,512] → [B,512,8]     │
└───────────────────────────────────────────────────────────┘
        ↓
返回 [B,512,8]
3.2 核心功能分解
模块	作用	关键点
时间步编码	把标量噪声水平 t 变成高维向量	用 PositionalEmbedding + MLP
输入投影	把 8 维 latent 投影到 512 维内部空间	让 Transformer 有更大容量
Self-Attention	让 512 个 latent 之间互相交流	每个 latent 知道其他 latent
Cross-Attention	从类别条件中提取信息	让生成受类别控制
FeedForward	非线性变换	增加模型表达能力
自适应归一化	根据噪声水平调整特征分布	让模型知道当前噪声程度
输出投影	把 512 维投影回 8 维	恢复原始 latent 维度
四、和整个扩散模型的关系
text
EDMPrecond（外层扩散模型）
    ↓
    输入：加噪 latent x, sigma, class_labels
    ↓
    计算 c_in, c_out, c_skip, c_noise（EDM 预处理）
    ↓
    ┌─────────────────────────────────────────┐
    │ LatentArrayTransformer（本模块）        │
    │    输入：c_in * x, c_noise, cond        │
    │    输出：F_x                            │
    └─────────────────────────────────────────┘
    ↓
    输出：D_x = c_skip * x + c_out * F_x
    ↓
    返回去噪后的 latent
        '''
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x# # [2, 512, 8] 去噪后的 latent

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)
    
    @torch.no_grad()
    def sample(self, cond, batch_seeds=None):
        '''
        category_id in [18]# 18 是椅子的类别ID
        model.sample(cond=torch.Tensor([category_id]*iters).long().to(device), batch_seeds=torch.arange(i*iters, (i+1)*iters).to(device)).float()
        cond	torch.Tensor	条件信息（如类别标签），形状 [B] 或 [B, 1, 512]
batch_seeds	torch.Tensor	随机种子，用于生成可重复的结果
        '''
        # print(batch_seeds)
        if cond is not None:#有条件的情况
            batch_size, device = *cond.shape, cond.device
            '''
            *cond.shape 解包 cond 的形状

如果 cond 是 [B]，则 batch_size = B, device = cond.device

如果 cond 是 [B, 1, 512]，则 batch_size = B, device = cond.device
            '''
            if batch_seeds is None:
                batch_seeds = torch.arange(batch_size)#如果没有提供种子，就用 0,1,2,...,B-1 作为种子，保证每次生成结果一致。
        else:#cond is None，则从 batch_seeds 推断 batch_size 和 device
            device = batch_seeds.device
            batch_size = batch_seeds.shape[0]

        # batch_size, device = *cond.shape, cond.device
        # batch_seeds = torch.arange(batch_size)

        rnd = StackedRandomGenerator(device, batch_seeds)
        '''
        StackedRandomGenerator 是什么？
这是一个自定义的随机数生成器，确保：

每个样本使用不同的种子

生成的随机数是独立的

结果可重复
        '''
        latents = rnd.randn([batch_size, self.n_latents, self.channels], device=device)
        '''
        生成初始噪声
        self.n_latents = 512（latent 数量）

self.channels = 8（latent 维度）

输出形状：[B, 512, 8]
这就是完全随机的初始 latent（噪声）
        '''
        return edm_sampler(self, latents, cond, randn_like=rnd.randn_like)


def kl_d512_m512_l8_edm():
    model = EDMPrecond(n_latents=512, channels=8)
    return model

def kl_d512_m512_l16_edm():
    model = EDMPrecond(n_latents=512, channels=16)
    return model

def kl_d512_m512_l32_edm():
    model = EDMPrecond(n_latents=512, channels=32)
    return model

def kl_d512_m512_l4_d24_edm():
    model = EDMPrecond(n_latents=512, channels=4, depth=24)
    return model

def kl_d512_m512_l8_d24_edm():
    model = EDMPrecond(n_latents=512, channels=8, depth=24)
    return model

def kl_d512_m512_l32_d24_edm():
    model = EDMPrecond(n_latents=512, channels=32, depth=24)
    return model
