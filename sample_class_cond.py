import argparse
import math

import numpy as np

import mcubes
from skimage import measure

import torch

import trimesh

import models_class_cond, models_ae

from pathlib import Path


def extract_mesh(volume, level=0.0):
    # Prefer PyMCubes API if available; fallback to scikit-image for compatibility.
    if hasattr(mcubes, 'marching_cubes'):
        return mcubes.marching_cubes(volume, level)
    verts, faces, _, _ = measure.marching_cubes(volume, level=level)
    return verts, faces

'''

这个脚本的功能是：

加载训练好的自编码器和扩散模型

用扩散模型从随机噪声生成新的 latent

用自编码器解码器把 latent 变成 occupancy 场

用 marching cubes 提取 3D 网格并保存为 .obj 文件

python sample_class_cond.py \
    --ae kl_d512_m512_l8 \
    --ae-pth output/ae/kl_d512_m512_l8/checkpoint-199.pth \
    --dm kl_d512_m512_l8_d24_edm \
    --dm-pth output/class_cond_dm/kl_d512_m512_l8_d24_edm/checkpoint-499.pth

'''
if __name__ == "__main__":

    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--ae', type=str, required=True) # 'kl_d512_m512_l16'# 自编码器架构
    parser.add_argument('--ae-pth', type=str, required=True) # 'output/ae/kl_d512_m512_l16/checkpoint-199.pth'# 自编码器权重路径
    parser.add_argument('--dm', type=str, required=True) # 'kl_d512_m512_l16_edm'# 扩散模型架构
    parser.add_argument('--dm-pth', type=str, required=True) # 'output/uncond_dm/kl_d512_m512_l16_edm/checkpoint-999.pth'# 扩散模型权重路径
    parser.add_argument('--chunk-size', type=int, default=30000, help='query points per decode chunk')
    args = parser.parse_args()
    print(args)

    Path("class_cond_obj/{}".format(args.dm)).mkdir(parents=True, exist_ok=True)
    '''
    创建 class_cond_obj/kl_d512_m512_l8_d24_edm/ 目录

生成的 .obj 文件会保存在这里
    '''
    device = torch.device('cuda:1')
    '''
    这里修改了成用1为了防止他不够显存
    '''

    ae = models_ae.__dict__[args.ae]()# 创建自编码器实例
    ae.eval()# 设置为评估模式
    ae.load_state_dict(torch.load(args.ae_pth)['model'])# 加载权重
    ae.to(device)

    model = models_class_cond.__dict__[args.dm]()# 创建扩散模型实例
    model.eval()#两个模型都设置为 eval() 模式，因为这里是推理，不是训练。

    model.load_state_dict(torch.load(args.dm_pth)['model'])# 加载权重
    model.to(device)

    density = 128
    gap = 2. / density# 2/128 = 0.015625
    x = np.linspace(-1, 1, density+1)# [-1, -0.984, -0.969, ..., 1] 共129个点
    y = np.linspace(-1, 1, density+1)
    z = np.linspace(-1, 1, density+1)
    xv, yv, zv = np.meshgrid(x, y, z)# 3个 129×129×129 的网格
    grid = torch.from_numpy(np.stack([xv, yv, zv]).astype(np.float32)).view(3, -1).transpose(0, 1)[None].to(device, non_blocking=True)
    '''
    为什么需要这个网格？
自编码器的解码器需要查询空间中许多点的 occupancy，才能重建 3D 形状。这里创建了一个 129×129×129 的 3D 网格（约 214 万个点），每个点都有 (x, y, z) 坐标。
    我先举一个例子解释
    当density = 2  density+1 = 3
    x = np.linspace(-1, 1, 3)  # [-1, 0, 1]
    y = np.linspace(-1, 1, 3)  # [-1, 0, 1]
    z = np.linspace(-1, 1, 3)  # [-1, 0, 1]
    这三个的意思是在 [-1, 1] 的范围内，x,y,z方向上有 3 个点：-1、0、1
    所以就是在一个1x1x1的立方体内（可以被分成8个0.5x0.5x0.5的子立方体），x、y、z 轴上分别有 3 个点，形成一个 3×3×3 的网格，总共有 27 个点。
    所有可能的 (x, y, z) 组合：

    x 可以是 -1, 0, 1

    y 可以是 -1, 0, 1

    z 可以是 -1, 0, 1

    meshgrid(x, y, z)生成了3个 3×3×3 的网格
    np.stack([xv, yv, zv]
    点云.md有解释
    
    xv 是一个 3 层（z方向）的数组，每一层是一个 3×3 的矩阵。
    你可以想象刚刚那个立方体被切成了3层，每层都是一个平面，z=-1, z=0, z=1
    而且被分成8个0.5x0.5x0.5的子立方体），x、y、z 轴上分别有 3 个点
    
        xv[0] (z=-1):就是z=-1平面上的x坐标：
        [[-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]]

        xv[1] (z=0):
        [[-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]]

        xv[2] (z=1):
        [[-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]]
    
    查看yv
    yv[0] (z=-1):
        [[-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]]

        yv[1] (z=0):
        [[-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]]

        yv[2] (z=1):
        [[-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]]
    查看zv
    zv[0] (z=-1):
        [[-1, -1, -1],
        [-1, -1, -1],
        [-1, -1, -1]]

        zv[1] (z=0):
        [[0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]]

        zv[2] (z=1):
        [[1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]]

        stacked = np.stack([xv, yv, zv])
        作用：把三个数组堆叠在一起，形成一个新的 4D 数组。

        形状变化：

        xv：(3, 3, 3)

        yv：(3, 3, 3)

        zv：(3, 3, 3)

        堆叠后：(3, 3, 3, 3)

        第 0 维（轴 0）：3 个通道（x, y, z）

        第 1 维（轴 1）：z 方向（3 层）

        第 2 维（轴 2）：y 方向（3 行）

        第 3 维（轴 3）：x 方向（3 列）

        可视化：

        stacked[0] = xv  # 形状 (3,3,3)
        stacked[1] = yv  # 形状 (3,3,3)
        stacked[2] = zv  # 形状 (3,3,3)

        flattened = stacked.view(3, -1)
        作用：把后三维展平成一维。
        原形状：(3, 3, 3, 3)

        -1 自动计算：3×3×3 = 27

        新形状：(3, 27)

        结果：一个 3×27 的矩阵

        第 0 行：所有 27 个点的 x 坐标
            索引0: -1
索引1: 0
索引2: 1
索引3: -1
索引4: 0
索引5: 1
索引6: -1
索引7: 0
索引8: 1
索引9: -1
索引10: 0
索引11: 1
索引12: -1
索引13: 0
索引14: 1
索引15: -1
索引16: 0
索引17: 1
索引18: -1
索引19: 0
索引20: 1
索引21: -1
索引22: 0
索引23: 1
索引24: -1
索引25: 0
索引26: 1

        第 1 行：所有 27 个点的 y 坐标

        第 2 行：所有 27 个点的 z 坐标

        第四步points = flattened.transpose(0, 1)交换行和列。




假设物体是一个中心在原点、半径为 0.8 的球体。
logits 是连续实数，代表模型对 occupancy 的置信度：

点	        距离	真实 occupancy	模型可能的 logit
(0,0,0)	    0	    内部	        +3.5（非常确定）
(0,0,0.5)	0.5	    内部	        +1.2（较确定）
(0,0,0.8)	0.8	    表面	        0.0
(0,0,0.9)	0.9	    外部	        -0.5（不确定）
(1,0,0)	    1.0	    外部	        -2.0（较确定）
(1,1,1)	    1.732	外部	        -5.0（非常确定）

2 在我们的 3×3×3 网格中
网格点只有：(-1, -1, -1), (-1, -1, 0), ..., (1, 1, 1)

所以只有 27 个点，大部分都在球外或球表面附近。

可能的值：


索引	(x,y,z)	距离原点	logit
0	(-1,-1,-1)	1.732	-5.0
1	(0,-1,-1)	1.414	-5.0
2	(1,-1,-1)	1.732	-5.0
3	(-1,0,-1)	1.414	-5.0
4	(0,0,-1)	1.0	-5.0
5	(1,0,-1)	1.414	-5.0
6	(-1,1,-1)	1.732	-5.0
7	(0,1,-1)	1.414	-5.0
8	(1,1,-1)	1.732	-5.0
9	(-1,-1,0)	1.414	-5.0
10	(0,-1,0)	1.0	-5.0
11	(1,-1,0)	1.414	-5.0
12	(-1,0,0)	1.0	-5.0
13	(0,0,0)	0	+3.5
14	(1,0,0)	1.0	-5.0
15	(-1,1,0)	1.414	-5.0
16	(0,1,0)	1.0	-5.0
17	(1,1,0)	1.414	-5.0
18	(-1,-1,1)	1.732	-5.0
19	(0,-1,1)	1.414	-5.0
20	(1,-1,1)	1.732	-5.0
21	(-1,0,1)	1.414	-5.0
22	(0,0,1)	1.0	-5.0
23	(1,0,1)	1.414	-5.0
24	(-1,1,1)	1.732	-5.0
25	(0,1,1)	1.414	-5.0
26	(1,1,1)	1.732	-5.0

其他点：距离更大 → logit 更负

3.3 修正后的 logits 1D 序列
logits = [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0,  # z=-1层
          -5.0, -5.0, -5.0, -5.0, +3.5, -5.0, -5.0, -5.0, -5.0,  # z=0层，中心点 +3.5
          -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0]   # z=1层


4.4 view(3,3,3) 重塑
volume = logits.view(3, 3, 3)
结果（按 [z, y, x] 顺序）：


logits = [
    # z=-1层（索引0-8）volume[0] (z=-1层)
    -5.0, -5.0, -5.0,   # y=-1, x=-1,0,1
    -5.0, -5.0, -5.0,   # y=0,  x=-1,0,1
    -5.0, -5.0, -5.0,   # y=1,  x=-1,0,1
    
    # z=0层（索引9-17）volume[1] (z=0层)
    -5.0, -5.0, -5.0,   # y=-1, x=-1,0,1
    -5.0, +3.5, -5.0,   # y=0,  x=-1,0,1  ← 中心点在这里
    -5.0, -5.0, -5.0,   # y=1,  x=-1,0,1
    
    # z=1层（索引18-26）volume[2] (z=1层)   
    -5.0, -5.0, -5.0,   # y=-1, x=-1,0,1
    -5.0, -5.0, -5.0,   # y=0,  x=-1,0,1
    -5.0, -5.0, -5.0    # y=1,  x=-1,0,1
]


4.5 permute(1,0,2) 变换
python
volume = volume.permute(1, 0, 2)  # [z,y,x] → [y,z,x]
结果（按 [y, z, x] 顺序）：


y=-1 (下层):
z=-1: [-5, -5, -5]
z=0:  [-5, -5, -5]
z=1:  [-5, -5, -5]

y=0 (中层):
z=-1: [-5, -5, -5]
z=0:  [-5, +3.5, -5]  ← 中心点现在在 (y=0, z=0, x=1)
z=1:  [-5, -5, -5]

y=1 (上层):
z=-1: [-5, -5, -5]
z=0:  [-5, -5, -5]
z=1:  [-5, -5, -5]

4.6 Marching Cubes 提取
marching_cubes(volume, 0) 会扫描所有小立方体，找到包含正负值的格子，在它们之间插值出表面。

在这个例子中，+1 点周围有 26 个 -1 点，会产生一个小立方体包围这个中心点。
    


回到代码实际用的
 np.stack([xv, yv, zv])：合并成 [3, 129, 129, 129]

.view(3, -1)：变成 [3, 129³] = [3, 2146689]

.transpose(0, 1)：变成 [2146689, 3]

[None]：增加 batch 维度 → [1, 2146689, 3]

最终形状：[1, 2146689, 3]（1个样本，214万个查询点，每个点3个坐标）

density = 128 表示把 [-1, 1] 的立方体分成 128 个格子

每个方向有 128 + 1 = 129 个顶点

总顶点数 = 129³ = 2,146,689

1.2 这是 Marching Cubes 的标准做法
Marching Cubes 算法需要在一个网格上采样 occupancy 值：

网格越密 → 分辨率越高 → 细节越多 → 计算量越大

网格越疏 → 分辨率越低 → 细节越少 → 计算量越小

二、不同的分辨率选择
density	网格点数 (density+1)³	特点
32	33³ = 35,937	极低分辨率，只能看到大致形状
64	65³ = 274,625	低分辨率，细节模糊
128	129³ = 2.1M	中等分辨率，原文默认值
256	257³ = 16.9M	高分辨率，细节清晰
512	513³ = 135M	极高分辨率，但计算量大
    '''
    total = 1000# 总共生成1000个形状

    iters = 100# 每次生成100个


    with torch.no_grad():
        for category_id in [18]:# 18 是椅子的类别ID
            print(category_id)
            for i in range(1000//iters):# 10次循环，每次100个
                sampled_array = model.sample(cond=torch.Tensor([category_id]*iters).long().to(device), batch_seeds=torch.arange(i*iters, (i+1)*iters).to(device)).float()
                #调用扩散模型采样
                '''
                cond：类别标签，形状 [100]，全是 18（椅子）

batch_seeds：随机种子，用于生成可重复的结果

model.sample 内部调用 edm_sampler，从完全随机噪声开始，逐步去噪生成 latent

输出：sampled_array 形状 [100, 512, 8]（100个样本，每个有512个latent，每个8维）

6.2 打印统计信息
                '''
                print(sampled_array.shape, sampled_array.max(), sampled_array.min(), sampled_array.mean(), sampled_array.std())
                '''torch.Size([100, 512, 8]) max=2.5 min=-2.1 mean=0.02 std=0.98'''
                chunk_size = args.chunk_size  # 每次处理的点数，可根据显存调整
                total_chunks = math.ceil(grid.shape[1] / chunk_size)
                num_samples = sampled_array.shape[0]
                for j in range(num_samples): # 遍历100个样本
                    # 1. 解码：latent → occupancy logits 不是"是否在表面"的布尔值，而是每个查询点的 occupancy logit（一个连续值）。
                    '''
                    每个值是一个实数（正数表示内部，负数表示外部，0 表示表面）

                    例如：[2.3, -1.5, 0.02, ...]
                    '''
                    all_logits = []
                    for chunk_idx, k in enumerate(range(0, grid.shape[1], chunk_size), start=1):
                        print(
                            f"[sample {j+1}/{num_samples}] chunk {chunk_idx}/{total_chunks} "
                            f"({k}:{min(k + chunk_size, grid.shape[1])})",
                            flush=True,
                        )
                        grid_chunk = grid[:, k:k+chunk_size, :]
                        logits_chunk = ae.decode(sampled_array[j:j+1], grid_chunk)
                        all_logits.append(logits_chunk.detach().squeeze(-1).cpu())

                    logits = torch.cat(all_logits, dim=1).view(density+1, density+1, density+1)
                    # 2. 重塑成 3D 体积，把 1D 序列重新排列成 3D 立方体
                    volume = logits.permute(1, 0, 2).numpy()
                    '''
                    第一步：.view(density+1, density+1, density+1)
                    设 density=128，density+1=129：
                    logits.view(129, 129, 129)
                    原始数据是按顺序排列的：[点0, 点1, 点2, ..., 点2146688]
                    原始序列（共 129³ 个点）:
                    索引 0: (x=0, y=0, z=0)
                    索引 1: (x=1, y=0, z=0)
                    ...
                    索引 128: (x=128, y=0, z=0)
                    索引 129: (x=0, y=1, z=0)
                    索引 130: (x=1, y=1, z=0)
                    ...
                    索引 129×129-1: (x=128, y=128, z=0)
                    索引 129×129: (x=0, y=0, z=1)
                    ...
                    view(129, 129, 129) 把这些点按 (z, y, x) 顺序排列成一个 3D 数组。

                    permute(1, 0, 2)
                    作用：交换维度 0 和维度 1。

                    变换前	变换后
                    (dim0, dim1, dim2)	(dim1, dim0, dim2)
                    (z, y, x)	(y, z, x)

                    为什么需要交换？
                    Marching Cubes 期望的坐标顺序通常是 (x, y, z) 或 (y, z, x)。这里做 permute(1, 0, 2) 是为了匹配 mcubes 库的期望。

                    完整示例
假设 density=2（简化）：

python
# 原始点云（3x3x3=27个点）
points = [p000, p100, p200, p010, p110, p210, p020, p120, p220,
          p001, p101, p201, p011, p111, p211, p021, p121, p221,
          p002, p102, p202, p012, p112, p212, p022, p122, p222]

# view(3,3,3) 后，形状 [3,3,3]
# 含义：volume[z][y][x] = 对应点的值
volume[0] = [[p000, p100, p200],
             [p010, p110, p210],
             [p020, p120, p220]]
volume[1] = [[p001, p101, p201],
             [p011, p111, p211],
             [p021, p121, p221]]
volume[2] = [[p002, p102, p202],
             [p012, p112, p212],
             [p022, p122, p222]]

# permute(1,0,2) 后，形状 [3,3,3]
# 新数组 new[y][z][x] = volume[z][y][x]
new[0][0] = [p000, p100, p200]  # 原 volume[0][0]
new[0][1] = [p001, p101, p201]  # 原 volume[1][0]
new[0][2] = [p002, p102, p202]  # 原 volume[2][0]
new[1][0] = [p010, p110, p210]  # 原 volume[0][1]
                    '''
                    # 3. marching cubes 提取网格
                    verts, faces = extract_mesh(volume, 0)# 阈值=0

                    '''
        v7 (1,1,1) ────────────── v6 (1,1,0)
       /|                       /|
      / |                      / |
    v3 (0,1,1) ────────────── v2 (0,1,0)
     |  |                     |  |
     |  v5 (1,0,1) ──────────|─ v4 (1,0,0)
     | /                      | /
     |/                       |/
    v1 (0,0,1) ────────────── v0 (0,0,0) ← 正点 (+3.5)
    
    三角形面由 3 个交点组成：
    A (在 v0-v1 边上)
    B (在 v0-v2 边上)
    C (在 v0-v4 边上)
    
    这个三角形是物体表面的一小块。
                    
    v0 和 v1：正和负 → 有交点

v0 和 v2：正和负 → 有交点

v0 和 v4：正和负 → 有交点

其他边都是负和负，没有交点

对于 v0 (+3.5) 和 v1 (-5.0) 之间的边：

text
v0 位置 = (y=0, z=0, x=0)
v1 位置 = (y=0, z=0, x=1)

插值因子 t = (0 - value_v0) / (value_v1 - value_v0)
          = (0 - 3.5) / (-5.0 - 3.5)
          = (-3.5) / (-8.5)
          = 0.4118

交点位置 = v0 + t × (v1 - v0)
         = (0,0,0) + 0.4118 × (0,0,1)
         = (0, 0, 0.4118)
同样计算 v0-v2 边和 v0-v4 边

交点 A: v0-v1 边 (0, 0, 0.4118)
交点 B: v0-v2 边 (0, 0.4118, 0)
交点 C: v0-v4 边 (0.4118, 0, 0)

这三个点构成一个小三角形，包围 v0 这个角点。

Marching Cubes 会扫描所有 8 个小立方体：

包含中心点的小立方体：产生 1 个三角形

其他 7 个小立方体：所有顶点都是负，不产生三角形
                    
                    '''
                    # 4. 坐标变换（从 [0,1]³ 变回 [-1,1]³）
                    verts *= gap
                    verts -= 1
                    # 5. 保存为 .obj 文件
                    m = trimesh.Trimesh(verts, faces)
                    m.export('class_cond_obj/{}/{:02d}-{:05d}.obj'.format(args.dm, category_id, i*iters+j))