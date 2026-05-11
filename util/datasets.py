import torch

from .shapenet import ShapeNet

class AxisScaling(object):
    #定义一个数据增强类 AxisScaling
    def __init__(self, interval=(0.75, 1.25), jitter=True):
        assert isinstance(interval, tuple)
        self.interval = interval
        self.jitter = jitter
        '''
        interval=(0.75, 1.25)：缩放范围。每个轴可以缩放到原来的 0.75 倍到 1.25 倍之间

jitter=True：是否加噪声抖动
        '''
        
    def __call__(self, surface, point):
        scaling = torch.rand(1, 3) * 0.5 + 0.75#torch.rand(1, 3)：生成 1×3 的随机数，范围 [0, 1)* 0.5：变成 [0, 0.5)+ 0.75：变成 [0.75, 1.25)
    #结果：得到一个 1×3 的缩放因子，比如 [1.1, 0.8, 0.95]，分别对应 x、y、z 轴的缩放比例。
        surface = surface * scaling#surface：表面点云（2048 个点），形状 [2048, 3]
        point = point * scaling#point：查询点（2048 个点），形状 [2048, 3]
        #效果：物体被随机拉长、压扁、放大、缩小。
        scale = (1 / torch.abs(surface).max().item()) * 0.999999#需要重新缩放回 [-1, 1]
        '''
        torch.abs(surface).max().item()：找出所有表面点中，离原点最远的距离

比如最远距离是 1.5，那么缩放因子就是 1/1.5 ≈ 0.6667
乘上这个因子后，最远点变成 1.0

* 0.999999：留一点余量，防止正好在边界上
        '''
        surface *= scale
        point *= scale

        if self.jitter:
            surface += 0.005 * torch.randn_like(surface)#生成和 surface 同样形状的高斯噪声（均值为 0，标准差为 1）
            surface.clamp_(min=-1, max=1)#把超出 [-1, 1] 的点拉回来

        return surface, point


def build_shape_surface_occupancy_dataset(split, args):
    #提供一个函数 build_shape_surface_occupancy_dataset 来创建数据集
    if split == 'train':
        # transform = #transforms.Compose([
        transform = AxisScaling((0.75, 1.25), True)#transform	AxisScaling	用数据增强（随机缩放 + 抖动）
        # ])
        return ShapeNet(args.data_path, split=split, transform=transform, sampling=True, num_samples=1024, return_surface=True, surface_sampling=True, pc_size=args.point_cloud_size)
        #sampling	True	是否随机采样查询点  num_samples	1024	每种类型的查询点采样数量（空间点和表面附近点各 1024，共 2048）
        '''
        return_surface	True	是否返回表面点云（编码器输入）
        surface_sampling	True	是否对表面点云进行采样（从几万个点里随机选 2048 个）
        pc_size	args.point_cloud_size	表面点云的大小（默认 2048）
        '''
    elif split == 'val':
        # return ShapeNet(args.data_path, split=split, transform=None, sampling=True, num_samples=1024, return_surface=True, surface_sampling=True, pc_size=args.point_cloud_size)
        return ShapeNet(args.data_path, split=split, transform=None, sampling=False, return_surface=True, surface_sampling=True, pc_size=args.point_cloud_size)
        # 验证集不用数据增强 验证集不随机采样（用固定的点）
    else:#eval.py有用到test
        return ShapeNet(args.data_path, split=split, transform=None, sampling=False, return_surface=True, surface_sampling=True, pc_size=args.point_cloud_size)

if __name__ == '__main__':
    #是用来测试数据集是否能正常工作的。
    # m = ShapeNet('/home/zhanb0b/data/', 'train', transform=AxisScaling(), sampling=True, num_samples=1024, return_surface=True, surface_sampling=True)
    m = ShapeNet('/home/zhanb0b/data/', 'train', transform=AxisScaling(), sampling=True, num_samples=1024, return_surface=True, surface_sampling=True)
    p, l, s, c = m[0]
    '''
    p：查询点 (points)，形状 [2048, 3]

l：标签 (labels)，形状 [2048]，每个值 0 或 1

s：表面点云 (surface)，形状 [2048, 3]

c：类别 (category)，一个整数（比如 18 表示椅子）
    '''
    print(p.shape, l.shape, s.shape, c)
    print(p.max(dim=0)[0], p.min(dim=0)[0])
    '''
    打印查询点的范围
    '''
    print(p[l==1].max(axis=0)[0], p[l==1].min(axis=0)[0])
    '''
    打印内部点（标签=1）的范围
    '''
    print(s.max(axis=0)[0], s.min(axis=0)[0])
    '''
    验证表面点也在 [-1, 1] 范围内
    '''


    '''
    在 3DShape2VecSet 中，一共有三种不同类型的点，每种点的作用不同。

类型 1：表面点云 (Surface Points) —— 编码器的输入
文件中的变量名：surface

来源：从 3D 模型的表面均匀采样

数量：每个形状原始有大量表面点（比如 10 万个），训练时随机选 2048 个

形状：[2048, 3]

作用：这是编码器的输入。模型看到这 2048 个点，就要学会理解整个物体的形状

可以理解为：给你 2048 个贴在物体表面的点，你要猜出整个物体长什么样。

类型 2：空间点 (Volume Points) —— 用于 occupancy 监督
文件中的变量名：vol_points

来源：在整个 3D 空间 [-1, 1]³ 里均匀随机采样

数量：原始数据里有 25 万个，训练时随机选 1024 个

标签：vol_label，标记每个点在物体内部 (1) 还是外部 (0)

作用：让模型学会判断空间里任意一点是在物体内还是外

可以理解为：老师在 3D 空间里随便指一些点，问学生“这个点是实心还是空心”，学生要能答对。

类型 3：表面附近点 (Near-surface Points) —— 精细监督
文件中的变量名：near_points

来源：在物体表面附近采样（通过对表面点加小扰动得到）

数量：原始数据里有 12.5 万个，训练时随机选 1024 个

标签：near_label，同样标记内部/外部

作用：让模型在物体边界附近学得更精细，因为表面附近的 occupancy 变化最剧烈

可以理解为：老师在物体表面附近密集提问，让学生把物体的“轮廓”学清楚。


。

3. 为什么是 2048？
表面点云：2048 个点作为编码器输入

查询点：1024 空间点 + 1024 表面附近点 = 2048 个点用于损失

这个数字是经验值，平衡了计算效率和重建质量。

六、和 VGGT 点云的关系
你现在想加入的 VGGT 点云（40 万点）是第四种点，它和现有三种点的关系：

点类型	来源	数量	作用
表面点云	从 3D 模型采样	2048	编码器输入
空间点	空间均匀采样	1024	occupancy 监督（远处）
表面附近点	表面加扰动	1024	occupancy 监督（近处）
VGGT 点云（新）	从 2D 照片提取	40 万	蒸馏监督
VGGT 点云不是用来训练的输入，而是用来计算额外的蒸馏损失，让模型学到真实世界的几何先验。

七、一句话总结
[2048, 3] 里的 3 是 x, y, z 坐标

项目里有三种点：

表面点云 (2048个) → 编码器输入
空间点 (1024个) → 远处 occupancy 监督
表面附近点 (1024个) → 近处 occupancy 监督
你想加的 VGGT 点云是第四种，作为蒸馏监督


    
    '''