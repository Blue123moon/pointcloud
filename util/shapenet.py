
import os
import glob
import random

import yaml 

import torch
from torch.utils import data

import numpy as np

from PIL import Image

import h5py

category_ids = { # 类别ID映射表，模型只能处理数字，不能处理字符串，所以有映射
    '02691156': 0,
    '02747177': 1,
    '02773838': 2,
    '02801938': 3,
    '02808440': 4,
    '02818832': 5,
    '02828884': 6,
    '02843684': 7,
    '02871439': 8,
    '02876657': 9, 
    '02880940': 10,
    '02924116': 11,
    '02933112': 12,
    '02942699': 13,
    '02946921': 14,
    '02954340': 15,
    '02958343': 16,
    '02992529': 17,
    '03001627': 18,
    '03046257': 19,
    '03085013': 20,
    '03207941': 21,
    '03211117': 22,
    '03261776': 23,
    '03325088': 24,
    '03337140': 25,
    '03467517': 26,
    '03513137': 27,
    '03593526': 28,
    '03624134': 29,
    '03636649': 30,
    '03642806': 31,
    '03691459': 32,
    '03710193': 33,
    '03759954': 34,
    '03761084': 35,
    '03790512': 36,
    '03797390': 37,
    '03928116': 38,
    '03938244': 39,
    '03948459': 40,
    '03991062': 41,
    '04004475': 42,
    '04074963': 43,
    '04090263': 44,
    '04099429': 45,
    '04225987': 46,
    '04256520': 47,
    '04330267': 48,
    '04379243': 49,
    '04401088': 50,
    '04460130': 51,
    '04468005': 52,
    '04530566': 53,
    '04554684': 54,
}

class ShapeNet(data.Dataset):
    def __init__(self, dataset_folder, split, categories=None, transform=None, sampling=True, num_samples=4096, return_surface=True, surface_sampling=True, pc_size=2048, replica=16):
        # 初始化
        self.pc_size = pc_size#表面点云的点数
        self.lst_dir = os.path.join(dataset_folder, "ShapeNetV2_point")  # .lst 文件位置
        self.h5_path = os.path.join(dataset_folder, "train_5pec.h5")      # H5 文件位置
        self.transform = transform#数据增强函数
        self.num_samples = num_samples#每种查询点采样数量（实际用1024）
        self.sampling = sampling#是否随机采样查询点
        self.split = split#train'/'val'/'test'

        self.dataset_folder = dataset_folder
        #dataset_folder=data_path=/ibex/scratch/projects/c2168/diffusion-shapes/datasets=/home/zhanb0b/data/
        '''
        dataset_folder/
        ├── ShapeNetV2_point/          # 预处理好的 occupancy 数据
        │   ├── 02691156/              # 类别文件夹
        │   │   ├── train.lst          # 训练集文件名列表
        │   │   ├── val.lst            # 验证集文件名列表
        │   │   ├── test.lst           # 测试集文件名列表
        │   │   ├── 1a0bc9ab... .npz   # 每个形状的 occupancy 数据
        │   │   └── ...
        │   └── ...
        └── ShapeNetV2_watertight/     # 水密网格（用于表面点云）
            ├── 02691156/
            │   └── 4_pointcloud/      # 表面点云
            │       └── 1a0bc9ab... .npz
            └── ...


        deepseek认为
        # 在 sdf_gen 仓库里运行预处理脚本
python preprocess/preprocess.py \
    --shape_dir /path/to/raw/ShapeNet/ \
    --split_dir ./shapenet_split/ \
    --output_dir /home/zhanb0b/data/ShapeNetV2_point/

    所以
    ShapeNetV2_point/
├── 02691156/              # 飞机类别
│   ├── train.lst          # 从 shapenet_split 复制过来的
│   ├── val.lst
│   ├── test.lst
│   ├── 1a0bc9ab... .npz   # 每个模型的 occupancy 数据
│   ├── 2b3c4d5e... .npz
│   └── ...
├── 02747177/              # 下一个类别
│   ├── train.lst
│   ├── ...
│   └── *.npz
└── ...


        '''
        self.return_surface = return_surface#是否返回表面点云
        self.surface_sampling = surface_sampling#是否对表面点云采样

        self.dataset_folder = dataset_folder
        self.point_folder = os.path.join(self.dataset_folder, 'ShapeNetV2_point')#存的是带标签的查询点（告诉你哪些点是内部、哪些是外部
        self.mesh_folder = os.path.join(self.dataset_folder, 'ShapeNetV2_watertight')#存的是纯表面点（只给坐标，不给标签），这是输入给编码器的
        #如果没有指定类别，就自动获取所有类别
        if categories is None:
            categories = os.listdir(self.point_folder)#列出 ShapeNetV2_point/ 下的所有文件和文件夹
            '''
            os.listdir(self.point_folder)

        列出 ShapeNetV2_point/ 下的所有文件和文件夹

        输出例子：['02691156', '02747177',]
            '''
            categories = [c for c in categories if os.path.isdir(os.path.join(self.point_folder, c)) and c.startswith('0')]
            '''
            过滤条件 os.path.isdir(...)

只保留文件夹，排除文件（比如 README.txt）

            过滤条件 c.startswith('0')

ShapeNet 的类别 ID 都是以 0 开头的 8 位数字母数字字符串（比如 02691156），所以这个条件可以排除掉非类别文件夹（比如 .DS_Store 或其他隐藏文件）

            categories.sort()

按字母顺序排序，保证每次运行顺序一致
            
            '''
        categories.sort()#遍历所有类别文件夹

        print(categories)

        self.models = []
        for c_idx, c in enumerate(categories):## 外层循环：遍历每个类别
            subpath = os.path.join(self.point_folder, c)
            assert os.path.isdir(subpath)
            #对每个类别，先确认该类别文件夹存在

            split_file = os.path.join(subpath, split + '.lst')
            with open(split_file, 'r') as f:
                lines = f.read().split('\n')
                models_c = [line.strip() for line in lines if line.strip()]## 读取该类别下所有模型的文件名
                '''
                split 是什么？

调用时传入的，比如 split='train'

那么 split_file 就是 .../02691156/train.lst

.lst 文件里有什么？

1a0bc9ab3fe4c5d6e7f8g9h0i1j2k3l4.npz
2b3c4d5e6f7g8h9i0j1k2l3m4n5o6p7.npz
3c4d5e6f7g8h9i0j1k2l3m4n5o6p7q8r9.npz
...
每一行是一个文件名，末尾有 .npz。

f.read().split('\n') 的作用：

把整个文件读成一个字符串

按换行符 \n 切分成列表

结果：['1a0bc9ab... .npz', '2b3c4d5e... .npz', ...]

.lst 文件的作用
.lst 文件就是数据集的索引，它告诉程序：

哪些模型属于训练集

哪些属于验证集

哪些属于测试集

典型的划分：

train.lst：80% 的模型

val.lst：10% 的模型

test.lst：10% 的模型
                '''
            # 内层循环：遍历该类别下的每个模型
            self.models += [
                {'category': c, 'model': m.replace('.npz', '')}
                for m in models_c
            ]
            '''
            
            这行代码做了几件事：

for m in models_c：遍历每一行文件名

if m：过滤掉空行（文件末尾可能有空行）

m.replace('.npz', '')：去掉 .npz 后缀

输入：'1a0bc9ab... .npz'

输出：'1a0bc9ab... '

{'category': c, 'model': ...}：创建一个字典，记录类别和模型名

self.models += [...]：把当前类别的所有模型追加到总列表

最终 self.models 的样子：

python
[
    {'category': '02691156', 'model': '1a0bc9ab3fe4c5d6e7f8g9h0i1j2k3l4'},
    {'category': '02691156', 'model': '2b3c4d5e6f7g8h9i0j1k2l3m4n5o6p7'},
    {'category': '02691156', 'model': '3c4d5e6f7g8h9i0j1k2l3m4n5o6p7q8r9'},
    {'category': '02747177', 'model': '4d5e6f7g8h9i0j1k2l3m4n5o6p7q8r9s0t1'},
    ...
]
这个列表就是整个数据集的所有模型，每个元素包含：

category：类别 ID（如 '02691156' 表示飞机）

model：模型唯一标识符（去掉 .npz 的文件名）


为什么文件名要去掉 .npz？
因为后面加载数据时，需要同时访问两个文件夹：

ShapeNetV2_point/02691156/1a0bc9ab... .npz ← occupancy 数据

ShapeNetV2_watertight/02691156/4_pointcloud/1a0bc9ab... .npz ← 表面点云

如果保留 .npz，拼路径时还要处理，不如统一存不带后缀的基础名。
            '''

        self.replica = replica
    # 获取一个样本
    def __getitem__(self, idx):
        '''
        category = '02691156'

model = '1a0bc9ab3fe4c5d6e7f8g9h0i1j2k3l4'

point_path = '.../ShapeNetV2_point/02691156/1a0bc9ab3fe4c5d6e7f8g9h0i1j2k3l4.npz'

pc_path = '.../ShapeNetV2_watertight/02691156/4_pointcloud/1a0bc9ab3fe4c5d6e7f8g9h0i1j2k3l4.npz'
        '''
        idx = idx % len(self.models)#因为训练集长度被 replica 扩大了，所以要对 len(self.models) 取模，映射回真实的模型索引
        '''
        .1 正常情况下
假设：

训练集有 1000 个模型

每个 epoch 跑完这 1000 个模型

问题：每个 epoch 里，每个模型只被看到一次，采样的查询点也是固定的（vol_points 和 near_points 的随机采样是固定的）。

1.2 加了 replica 后
设置 replica = 16：

训练集长度 = 1000 × 16 = 16000

每个 epoch 会跑 16000 次 __getitem__

关键：虽然长度是 16000，但实际只有 1000 个不同的模型。那么怎么分配这 16000 次调用呢？

2.2 映射表
传入的 idx	idx % 1000	对应的真实模型索引
0	0	第 0 个模型
1	1	第 1 个模型
...	...	...
999	999	第 999 个模型
1000	0	又回到第 0 个模型
1001	1	又回到第 1 个模型
...	...	...
1999	999	又回到第 999 个模型
2000	0	再次回到第 0 个模型
...	...	...
规律：每 1000 个索引，就完整循环一次所有模型。replica=16 意味着每个模型被重复看到 16 次。
效果：每个模型在一个 epoch 里被看到 16 次，每次看到的是不同的随机采样。模型相当于用 16 倍的数据量训练，学到了更丰富的点云分布
        '''

        #获取类别和模型名
        category = self.models[idx]['category']
        model = self.models[idx]['model']
        
         # 兜底检查：如果 model 是空字符串，打印警告并跳到下一个
        if not model or not model.strip():
            print(f"Warning: Empty model name at index {idx}, skipping...")
            return self.__getitem__((idx + 1) % len(self.models))
            
         # 去掉 .npz 后缀，得到纯模型名
        model_name = model.replace('.npz', '')

        # 打开 H5 文件（一次性读取所有数据）
        with h5py.File(self.h5_path, 'r') as h5f:
            model_group = h5f[category][model_name]
            vol_points = model_group['vol_points'][:]
            vol_label = model_group['vol_label'][:]
            near_points = model_group['near_points'][:]
            near_label = model_group['near_label'][:]
            surface_points = model_group['surface_points'][:]

    

        if self.return_surface:
                # 从 H5 读取的表面点云已归一化，不需要 scale
            surface = surface_points.astype(np.float32)
            if self.surface_sampling:
                ind = np.random.default_rng().choice(surface.shape[0], self.pc_size, replace=False)
                surface = surface[ind]
            surface = torch.from_numpy(surface).float()
        #表面点云来自水密网格，每个形状有大量表面点（比如 10 万个）。训练时随机选 2048 个。
        if self.sampling:
            ## 从空间点里随机选 num_samples 个（默认4096，但实际传1024）
            ind = np.random.default_rng().choice(vol_points.shape[0], self.num_samples, replace=False)
            vol_points = vol_points[ind]
            vol_label = vol_label[ind]
            # 从表面附近点里随机选 num_samples 个
            ind = np.random.default_rng().choice(near_points.shape[0], self.num_samples, replace=False)
            near_points = near_points[ind]
            near_label = near_label[ind]
        #num_samples 在 build_shape_surface_occupancy_dataset 里被设为 1024，所以这里各选 1024 个。
        

        #转换为 Tensor
        vol_points = torch.from_numpy(vol_points).float()
        vol_label = torch.from_numpy(vol_label).float()


    #合并查询点（训练集 vs 验证集）
        if self.split == 'train':
            near_points = torch.from_numpy(near_points).float()
            near_label = torch.from_numpy(near_label).float()

            # 训练集：空间点 + 表面附近点 → 2048 个点
            points = torch.cat([vol_points, near_points], dim=0)
            labels = torch.cat([vol_label, near_label], dim=0)
        else:
            # # 验证/测试集：只用空间点
            points = vol_points   # [1024, 3]
            labels = vol_label

        if self.transform:#如果指定了 transform（训练集用 AxisScaling），就对表面点云和查询点做随机缩放和抖动
            surface, points = self.transform(surface, points)

        if self.return_surface:
            return points, labels, surface, category_ids[category]
            
        else:
            return points, labels, category_ids[category]
    '''
        points：查询点 [2048, 3]

        labels：occupancy 标签 [2048]

        surface：表面点云 [2048, 3]（编码器输入）

        category_ids[category]：类别标签（整数 0-54
    '''
    # 数据集长度
    def __len__(self):
        if self.split != 'train':
            return len(self.models)
        else:
            return len(self.models) * self.replica
    '''
    输入：
- 表面点云 surface [2048, 3]  → 送进编码器
- 查询点 points [2048, 3]     → 送进解码器
- 标签 labels [2048]          → 计算损失
- 类别 category               → 用于条件生成

查询点的构成：
- 前 1024 个：空间点 (vol_points)  → 远处监督
- 后 1024 个：表面附近点 (near_points) → 精细监督
        '''
        
    '''
    输入：
- 表面点云 surface [2048, 3]  → 送进编码器
- 查询点 points [2048, 3]     → 送进解码器
- 标签 labels [2048]          → 计算损失
- 类别 category               → 用于条件生成

查询点的构成：
- 前 1024 个：空间点 (vol_points)  → 远处监督
- 后 1024 个：表面附近点 (near_points) → 精细监督
    '''