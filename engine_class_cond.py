# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import sys
from typing import Iterable

import torch
import torch.nn.functional as F

import util.misc as misc
import util.lr_sched as lr_sched


def train_one_epoch(model: torch.nn.Module, ae: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    '''
    train_one_epoch(
            model, ae预训练的自编码器（冻结的）=kl_d512_m512_l8, criterion损失函数（EDMLoss 实例）, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad,
            log_writer=log_writer,
            args=args
        )
    '''
    model.train(True)
    '''
    扩散模型kl_d512_m512_l8_d24_edm
    def kl_d512_m512_l8_d24_edm():
    model = EDMPrecond(n_latents=512, channels=8, depth=24)


    '''
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (points, labels, surface, categories) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        '''
        每个 batch 包含：

    points：查询点 [B, 2048, 3]（这里没用）

    labels：occupancy 标签 [B, 2048]（这里没用）

    surface：表面点云 [B, 2048, 3]（编码器的输入）

    categories：类别标签 [B]（用于条件生成）
        '''
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        surface = surface.to(device, non_blocking=True)
        categories = categories.to(device, non_blocking=True)


        with torch.cuda.amp.autocast(enabled=False):
            with torch.no_grad():

                _, x = ae.encode(surface)
            '''
            ae.encode(surface) 返回 (kl, x)

x 是 latent 向量，形状 [B, 512, latent_dim]

with torch.no_grad() 确保自编码器不计算梯度（权重冻结）
            '''
            loss = criterion(model, x, categories)
            # 2. 计算损失 ← 这里调用 EDMLoss
            # model 是 EDMPrecond 实例
            # EDMloss类的call函数 这里调用 EDMPrecond.forward！
            #D_yn = net(y + n, sigma, labels)  # net就是model 调用 forward
            '''
            model=kl_d512_m512_l8_d24_edm
            categories在data_loader=data_loader_train里
            在 main_class_cond.py 中创建 DataLoader
            dataset_train = build_shape_surface_occupancy_dataset('train', args=args)
data_loader_train = torch.utils.data.DataLoader(
    dataset_train, sampler=sampler_train,
    batch_size=args.batch_size,
    ...     
)           
            在 datasets.py 中 build_shape_surface_occupancy_dataset
def build_shape_surface_occupancy_dataset(split, args):
    if split == 'train':
        transform = AxisScaling((0.75, 1.25), True)
        return ShapeNet(args.data_path, split=split, transform=transform, 
                        sampling=True, num_samples=1024, 
                        return_surface=True, surface_sampling=True, 
                        pc_size=args.point_cloud_size)
            在 shapenet.py 中的 __getitem__
def __getitem__(self, idx):
    # ... 加载数据 ...
    
    # 最后返回
    if self.return_surface:
        return points, labels, surface, category_ids[category]  # ← 第四个返回值！
    else:
        return points, labels, category_ids[category]
            
            category_ids 是什么？
在 shapenet.py 开头定义：

python
category_ids = {
    '02691156': 0,   # 飞机
    '02747177': 1,
    '02773838': 2,
    ...
    '03001627': 18,  # 椅子
    ...
    '04554684': 54,
}

            调用 EDMLoss的call函数，def __call__(self, net, inputs, labels=None, augment_pipe=None):
            criterion(model, x, categories)
            内部会：

随机采样噪声水平 sigma

对 x 加噪

调用 model 去噪

计算加权 MSE 损失

例子
二、输入数据
2.1 从自编码器得到的 latent x
python
x = torch.tensor([
    # 形状0（椅子）的2个latent
    [[0.5, 0.2, -0.3, 0.1],   # latent 0
     [0.8, -0.1, 0.4, -0.2]],  # latent 1
    
    # 形状1（桌子）的2个latent
    [[-0.2, 0.6, 0.3, -0.5],  # latent 0
     [0.1, -0.4, 0.7, 0.2]]    # latent 1
])
# x.shape = [2, 2, 4]
2.2 类别标签 labels
python
categories = torch.tensor([18, 42])  # 18=椅子, 42=桌子
三、EDMLoss 内部计算
3.1 生成随机噪声水平 sigma
python
rnd_normal = torch.randn([2, 1, 1])
# 假设生成：
# [[[-0.5]],   # 样本0
#  [[1.2]]]    # 样本1

P_mean = -1.2
P_std = 1.2

# 样本0: -0.5 × 1.2 + (-1.2) = -0.6 - 1.2 = -1.8
# 样本1: 1.2 × 1.2 + (-1.2) = 1.44 - 1.2 = 0.24

sigma = (rnd_normal * P_std + P_mean).exp()
# 样本0: exp(-1.8) = 0.165
# 样本1: exp(0.24) = 1.27

sigma = torch.tensor([[[0.165]], [[1.27]]])
# sigma.shape = [2, 1, 1]
含义：

样本0的噪声水平 σ=0.165（小噪声）

样本1的噪声水平 σ=1.27（大噪声）

3.2 计算损失权重
python
sigma_data = 1

# 样本0: weight = (0.165² + 1) / (0.165 × 1)² = (0.027 + 1) / (0.165)² = 1.027 / 0.0272 = 37.8
# 样本1: weight = (1.27² + 1) / (1.27 × 1)² = (1.613 + 1) / (1.27)² = 2.613 / 1.613 = 1.62

weight = torch.tensor([[[37.8]], [[1.62]]])
3.3 设置 y = inputs（无数据增强）
python
y = x  # y.shape = [2, 2, 4]
3.4 生成噪声并添加
python
# 生成标准正态噪声
noise = torch.randn_like(y)
# 假设生成：
# 样本0:
# [[0.2, -0.1, 0.3, 0.05],
#  [-0.2, 0.1, -0.3, 0.15]]
# 
# 样本1:
# [[-0.1, 0.2, -0.05, 0.1],
#  [0.15, -0.2, 0.25, -0.1]]

n = noise * sigma  # 乘以 sigma
# 样本0: σ=0.165 → n = 0.165 × noise
# 样本1: σ=1.27 → n = 1.27 × noise
样本0加噪（小噪声）：

python
# 噪声
n0 = torch.tensor([
    [0.2*0.165, -0.1*0.165, 0.3*0.165, 0.05*0.165],
    [-0.2*0.165, 0.1*0.165, -0.3*0.165, 0.15*0.165]
]) = [
    [0.033, -0.0165, 0.0495, 0.00825],
    [-0.033, 0.0165, -0.0495, 0.02475]
]

# 加噪后的数据
y + n = [
    [0.5+0.033, 0.2-0.0165, -0.3+0.0495, 0.1+0.00825] = [0.533, 0.1835, -0.2505, 0.10825],
    [0.8-0.033, -0.1+0.0165, 0.4-0.0495, -0.2+0.02475] = [0.767, -0.0835, 0.3505, -0.17525]
]
样本1加噪（大噪声）：

python
n1 = [
    [-0.1*1.27, 0.2*1.27, -0.05*1.27, 0.1*1.27] = [-0.127, 0.254, -0.0635, 0.127],
    [0.15*1.27, -0.2*1.27, 0.25*1.27, -0.1*1.27] = [0.1905, -0.254, 0.3175, -0.127]
]

y + n = [
    [-0.2-0.127, 0.6+0.254, 0.3-0.0635, -0.5+0.127] = [-0.327, 0.854, 0.2365, -0.373],
    [0.1+0.1905, -0.4-0.254, 0.7+0.3175, 0.2-0.127] = [0.2905, -0.654, 1.0175, 0.073]
]
3.5 扩散模型去噪
python
D_yn = net(y + n, sigma, categories)
假设扩散模型输出的去噪结果：

python
# 样本0预测（应该接近原始 x0）
D_yn0 = [
    [0.51, 0.19, -0.29, 0.11],
    [0.79, -0.09, 0.41, -0.19]
]

# 样本1预测（应该接近原始 x1）
D_yn1 = [
    [-0.19, 0.61, 0.31, -0.48],
    [0.12, -0.39, 0.72, 0.21]
]
3.6 计算损失
样本0的损失（σ=0.165，小噪声）：

python
# 预测和原始的差异
diff0 = D_yn0 - y0
# latent0: [0.51-0.5, 0.19-0.2, -0.29-(-0.3), 0.11-0.1] = [0.01, -0.01, 0.01, 0.01]
# latent1: [0.79-0.8, -0.09-(-0.1), 0.41-0.4, -0.19-(-0.2)] = [-0.01, 0.01, 0.01, 0.01]

# 平方误差
sq0 = diff0 ** 2 = [
    [0.0001, 0.0001, 0.0001, 0.0001],
    [0.0001, 0.0001, 0.0001, 0.0001]
]

# 平均平方误差（每个样本内平均）
mse0 = (0.0001*8)/8 = 0.0001

# 加权
loss0 = weight0 × mse0 = 37.8 × 0.0001 = 0.00378
样本1的损失（σ=1.27，大噪声）：

python
diff1 = D_yn1 - y1 = 假设误差稍大
sq1 = diff1 ** 2 = 假设平均 0.05
mse1 = 0.05
loss1 = 1.62 × 0.05 = 0.081
3.7 最终损失
python
total_loss = (loss0 + loss1) / 2 = (0.00378 + 0.081) / 2 = 0.04239
            '''
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        '''
        检查损失值是否为有效数字（不是 NaN 或 Inf）

如果损失无效，立即终止训练
        '''

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        #梯度累积和反向传播


        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
'''
和 engine_ae.py 的对比
方面	engine_ae.py	                        engine_class_cond.py
记录的指标	loss, loss_vol, loss_near, iou, lr	loss, lr
是否计算 IoU	是	否（扩散模型不直接输出 occupancy）
评估时的指标	loss, iou	loss
需要 ae	        否	                            是（需要编码 latent
'''

@torch.no_grad()
def evaluate(data_loader, model, ae, criterion, device):


    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()

    for points, labels, surface, categories in metric_logger.log_every(data_loader, 50, header):

        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        surface = surface.to(device, non_blocking=True)
        categories = categories.to(device, non_blocking=True)#对比ae多出来的
        # compute output

        with torch.cuda.amp.autocast(enabled=False):
            with torch.no_grad():

                _, x = ae.encode(surface)

            loss = criterion(model, x, categories)#扩散模型的损失
            
        batch_size = surface.shape[0]
        
        metric_logger.update(loss=loss.item())

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* loss {losses.global_avg:.3f}'
          .format(losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
