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

# 训练一个 epoch
def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    '''
    model：要训练的模型（自编码器）

criterion：损失函数（BCEWithLogitsLoss）

data_loader：训练数据加载器

optimizer：优化器

device：训练设备（cuda/cpu）

epoch：当前 epoch 数

loss_scaler：混合精度训练的梯度缩放器

max_norm：梯度裁剪的最大范数

log_writer：TensorBoard 日志写入器

args：训练参数
    '''
    model.train(True)#设置模型为训练模式
    metric_logger = misc.MetricLogger(delimiter="  ")#记录训练指标的工具
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter#梯度累积步数

    optimizer.zero_grad()

    kl_weight = 1e-3

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (points, labels, surface, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        #从 data_loader 中获取一个 batch 的数据：
        '''
        points：查询点 [B, 2048, 3]

labels：occupancy 标签 [B, 2048]

surface：表面点云 [B, 2048, 3]

_：类别标签（这里没用）

metric_logger.log_every 会自动打印进度
        '''
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)
        #每 accum_iter 步调整一次学习率，使用余弦退火 + warmup。


        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)#non_blocking=True 可以异步传输，提高效率。

        with torch.cuda.amp.autocast(enabled=False):#注意：autocast(enabled=False) 表示没有使用混合精度。可能作者发现混合精度不稳定
            outputs = model(surface, points, epoch=epoch)
            if 'kl' in outputs:
                loss_kl = outputs['kl']
                loss_kl = torch.sum(loss_kl) / loss_kl.shape[0]
            else:
                loss_kl = None

            outputs = outputs['logits']
            '''
            [
 [0.2, -0.5, 0.8, -0.1, ...],  # 第0个形状的1024个logits
 [0.3, -0.2, -0.7, 0.9, ...]   # 第1个形状的1024个logits
            ]

            model(surface, points) 返回：

对于 KLAutoEncoder：{'logits': o, 'kl': kl}

对于 AutoEncoder：{'logits': o}

loss_kl 的处理：

loss_kl.shape 可能是 [B]（每个样本的 KL 损失）

torch.sum(loss_kl) / loss_kl.shape[0] 取平均，得到标量
            '''

            loss_vol = criterion(outputs[:, :1024], labels[:, :1024])
            loss_near = criterion(outputs[:, 1024:], labels[:, 1024:])
            '''
            criterion = torch.nn.BCEWithLogitsLoss()
            这是二分类交叉熵损失，但比普通的 BCELoss 多了一个步骤：

            内部先对输入做 Sigmoid 激活

            然后计算 Binary Cross Entropy
            '''
            
            if loss_kl is not None:
                loss = loss_vol + 0.1 * loss_near + kl_weight * loss_kl
            else:
                loss = loss_vol + 0.1 * loss_near
            '''
            outputs[:, :1024]：前 1024 个是空间点的预测

outputs[:, 1024:]：后 1024 个是表面附近点的预测

loss_vol：空间点的 occupancy 损失

loss_near：表面附近点的 occupancy 损失（权重 0.1）

loss_kl：KL 损失（如果有，权重 1e-3）
            '''
        loss_value = loss.item()

        threshold = 0

        pred = torch.zeros_like(outputs[:, :1024])#torch.zeros_like 创建一个和 outputs[:, :1024] 形状相同、全0的张量
        pred[outputs[:, :1024]>=threshold] = 1#对于 outputs[:, :1024] 中所有 ≥0 的位置，把 pred 对应位置设为1

        accuracy = (pred==labels[:, :1024]).float().sum(dim=1) / labels[:, :1024].shape[1]#labels：真实的 occupancy（0 或 1）
        '''
        (pred == labels[:, :1024])
比较预测和真实值是否相等，返回布尔张量，相等为 True，不等为 False。
.float() 将布尔值转换为浮点数，True 变为 1.0，False 变为 0.0。
.sum(dim=1) 对每个样本的 1024 个点求和，得到预测正确的点数。
labels[:, :1024].shape[1] 是 1024，表示每个样本的点数。
所以 accuracy 是每个样本的预测正确率。
        '''
        accuracy = accuracy.mean()
        '''
        对 batch 取平均：得到 一个 batch 的平均准确率。
        '''
        intersection = (pred * labels[:, :1024]).sum(dim=1)#intersection：预测为 1 且真实也为 1 的点数
        '''
        pred * labels[:, :1024]：对应位置相乘

只有两者都是1时，结果才是1

相当于逻辑 AND
        '''
        union = (pred + labels[:, :1024]).gt(0).sum(dim=1) + 1e-5#union：预测为 1 或真实为 1 的点数
        '''
        pred + labels[:, :1024]
对应位置相加，结果可能是0、1、2：

0：两者都是0

1：一个为1，一个为0

2：两者都是1

greater than 0，把 >0 的位置设为 True（即至少有一个为1）

text
相加结果: [2, 0, 2, 0, ...]
gt(0)后: [True, False, True, False, ...]

.sum(dim=1)
对每个样本求和，得到预测为1或真实为1的总位置数
        '''
        
        iou = intersection * 1.0 / union#IoU = intersection / union
        iou = iou.mean()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)
            '''
            loss 可能变成 NaN（Not a Number）或 Inf（无穷大）
            检查 loss 是否有效
            '''

        loss /= accum_iter#每 accum_iter 步才更新一次参数，把 loss 缩小，使得累积的梯度相当于平均
        '''
        假设 accum_iter = 4

我们要累积 4 个 mini-batch 的梯度再更新一次参数

如果不缩小 loss，累积的梯度会是原来的 4 倍

除以 accum_iter 后，累积的梯度相当于平均梯度
        '''
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)# update_grad 参数控制是否真正更新参数
        
        '''梯度缩放器
        update_grad=(data_iter_step + 1) % accum_iter == 0：关键！ 控制是否真正更新参数
        当 (data_iter_step + 1) % accum_iter == 0 时，表示累积了 accum_iter 次梯度

这时才真正更新参数

        '''

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        '''
        
        参数更新后，清空梯度，准备下一轮累积

这个判断和上面的 update_grad 同步，确保每 accum_iter 步更新一次参数
        '''
        torch.cuda.synchronize()
        '''
        同步 GPU
        '''
        metric_logger.update(loss=loss_value)

        metric_logger.update(loss_vol=loss_vol.item())
        
        metric_logger.update(loss_near=loss_near.item())
        '''
        loss、loss_vol、loss_near 都是标量张量（0 维）

.item() 把它们转换成 Python 浮点

        '''
        #记录当前 step 的各项指标
        if loss_kl is not None:
            metric_logger.update(loss_kl=loss_kl.item())

        metric_logger.update(iou=iou.item())
        '''
        记录每次更新的值

        维护滑动平均

        最终可以输出平均值
        '''
        min_lr = 10.# 初始设一个很大的数
        max_lr = 0.# 初始设一个很小的数
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])# 找出最小的学习率
            max_lr = max(max_lr, group["lr"])# 找出最大的学习率
        '''
        为什么有多个学习率？
在优化器中，参数可以分成不同的组（param_groups），每组可以有不同的学习率。

常见的分组情况：

主干网络层：学习率 1e-4

新初始化的层：学习率 1e-3（需要更快学习）

偏置项：学习率 2e-4
        
        '''
        metric_logger.update(lr=max_lr)
        '''
        为什么只记录 max_lr？
        通常最大的学习率是主网络的学习率
        用它代表整个模型的训练进度
        '''

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        '''
        
        all_reduce_mean：在分布式训练中，把所有进程的 loss 平均'''
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            log_writer is not None：只在主进程记录
(data_iter_step + 1) % accum_iter == 0：只在更新参数时记录（不是每个 iteration 都记
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)
            '''
            一、先理解问题：为什么 step 不能直接比较？
1.1 两个不同的实验设置
实验 A：

batch_size = 64

数据集大小 = 64000 张图

每个 epoch 的步数 = 64000 / 64 = 1000 步

实验 B：

batch_size = 128

数据集大小 = 64000 张图

每个 epoch 的步数 = 64000 / 128 = 500 步

1.2 如果用 step 作为 x 轴
训练到第 1 个 epoch 结束时：

实验 A：step = 1000

实验 B：step = 500

问题：同样的训练进度（都完成了 1 个 epoch），但 x 轴数值不同！

二、epoch_1000x 如何解决？
2.1 公式回顾
python
epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
2.2 用例子计算
实验 A（每个 epoch 1000 步）：

第 1 个 epoch，第 500 步：

data_iter_step / len = 500/1000 = 0.5

+ epoch = 0.5 + 0 = 0.5

* 1000 = 500 → epoch_1000x = 500

第 1 个 epoch，第 1000 步（epoch 结束）：

1000/1000 = 1.0

+ 0 = 1.0

* 1000 = 1000

第 2 个 epoch，第 500 步：

500/1000 = 0.5

+ 1 = 1.5

* 1000 = 1500

实验 B（每个 epoch 500 步）：

第 1 个 epoch，第 250 步：

250/500 = 0.5

+ 0 = 0.5

* 1000 = 500

第 1 个 epoch，第 500 步（epoch 结束）：

500/500 = 1.0

+ 0 = 1.0

* 1000 = 1000

第 2 个 epoch，第 250 步：

250/500 = 0.5

+ 1 = 1.5

* 1000 = 1500
            '''

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    '''
    同步所有进程的统计
    为什么需要同步？
在分布式训练中：

有多个 GPU 同时训练（比如 4 个）

每个 GPU 有自己的 metric_logger，记录了它处理的那部分数据

我们需要把所有 GPU 的统计信息合并，得到全局统计

2.4 用例子理解
假设有 4 个 GPU，每个 GPU 处理了 16 个样本（batch_size=16）：

同步前：

text
GPU0: count=16, total_loss=3.2  (平均 loss=0.2)
GPU1: count=16, total_loss=4.8  (平均 loss=0.3)
GPU2: count=16, total_loss=4.0  (平均 loss=0.25)
GPU3: count=16, total_loss=5.6  (平均 loss=0.35)
同步过程：

dist.all_reduce(t) 把所有 GPU 的 [count, total] 相加

全局 count = 16+16+16+16 = 64

全局 total = 3.2+4.8+4.0+5.6 = 17.6

同步后（所有 GPU 都一样）：

text
count=64, total=17.6
global_avg = 17.6 / 64 = 0.275  ← 真正的全局平均 loss
    '''
    print("Averaged stats:", metric_logger)
    '''
    Averaged stats: loss: 0.275 (0.283)  iou: 0.842 (0.851)  lr: 0.0001
    前面的值是中位数（median）

括号里的值是全局平均（global_avg）
    '''



    '''
    二、从内到外逐层分解
2.1 第一层：metric_logger.meters.items()
python
metric_logger.meters.items()
metric_logger.meters 是什么？
在 MetricLogger 类中：

python
class MetricLogger:
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)  # 字典：名称 → SmoothedValue
self.meters 是一个字典，键是指标名（如 'loss'、'iou'），值是 SmoothedValue 对象。

.items() 的作用：
返回字典的键值对，用于迭代。

例子：
metric_logger.meters = {
    'loss': SmoothedValue(...),
    'iou': SmoothedValue(...),
    'lr': SmoothedValue(...)
}

metric_logger.meters.items() 返回：
[('loss', SmoothedValue对象), ('iou', SmoothedValue对象), ('lr', SmoothedValue对象)]

2.2 第二层：for k, meter in ...
for k, meter in metric_logger.meters.items()
这是一个循环，遍历所有指标：

k：指标名（字符串），如 'loss'

meter：对应的 SmoothedValue 对象

2.3 第三层：meter.global_avg
meter.global_avg
global_avg 是什么？
在 SmoothedValue 类中：

python
class SmoothedValue:
    def __init__(self):
        self.total = 0.0  # 所有值的总和
        self.count = 0     # 总次数
    
    def update(self, value, n=1):
        self.count += n
        self.total += value * n
    
    @property
    def global_avg(self):
        return self.total / self.count  # 全局平均
global_avg 是一个属性（用 @property 装饰），调用时会计算并返回 total / count。

例子：
假设 loss 记录了 100 次，总和是 25.0：

meter.total = 25.0
meter.count = 100
meter.global_avg = 25.0 / 100 = 0.25

2.4 第四层：{k: meter.global_avg for ...}
{k: meter.global_avg for k, meter in metric_logger.meters.items()}
这是字典推导式，对每个指标：

键 k：指标名

值 meter.global_avg：该指标的全局平均值

生成的新字典包含所有指标及其平均值
    '''
    # ========== 新增：打印 k 分布统计 ==========
    if hasattr(model, 'get_k_stats') and model.training:
        stats = model.get_k_stats()
        if stats is not None:
            print(f"\n[Epoch {epoch}] Nested Dropout k statistics:")
            print(f"  Mean: {stats['mean']:.1f}, Std: {stats['std']:.1f}")
            print(f"  Min: {stats['min']}, Max: {stats['max']}")
            # 只打印出现次数最多的前5个 k 值
            dist = stats['distribution']
            sorted_k = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"  Top 5 k values: {dict(sorted_k)}")
        model.reset_k_stats()
    # =========================================
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    
#返回整个 epoch 的平均指标

# 验证集评估
@torch.no_grad()#@torch.no_grad() 表示不计算梯度，节省内存和计算。
def evaluate(data_loader, model, device):
    criterion = torch.nn.BCEWithLogitsLoss()#损失函数

    metric_logger = misc.MetricLogger(delimiter="  ")#记录验证指标
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    '''

设置模型为评估模式
    '''

    

    for points, labels, surface, _ in metric_logger.log_every(data_loader, 50, header):
        #points：查询点 [B, 1024, 3]，labels：occupancy 标签 [B, 1024]，surface：表面点云 [B, 1024, 3]，_：类别标签（这里没用）
        '''log_every 的作用
每 50 个 batch 打印一次进度，方便监控'''
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)
        #和训练类似，但验证集可能只用空间点（points 是 1024 个点）

        

        # compute output
        with torch.cuda.amp.autocast(enabled=False):#没有 autocast：验证时通常不用混合精度
                #不计算梯度：整个前向在 torch.no_grad() 下
            outputs = model(surface, points)
            if 'kl' in outputs:
                loss_kl = outputs['kl']
                loss_kl = torch.sum(loss_kl) / loss_kl.shape[0]
            else:
                loss_kl = None

            outputs = outputs['logits']

            loss = criterion(outputs, labels)
        #和训练基本相同，但不计算梯度
        threshold = 0

        pred = torch.zeros_like(outputs)
        pred[outputs>=threshold] = 1

        accuracy = (pred==labels).float().sum(dim=1) / labels.shape[1]
        accuracy = accuracy.mean()
        intersection = (pred * labels).sum(dim=1)
        union = (pred + labels).gt(0).sum(dim=1)
        iou = intersection * 1.0 / union + 1e-5
        iou = iou.mean()
        #验证集上对所有点（1024 个）计算 IoU
        batch_size = points.shape[0]
        metric_logger.update(loss=loss.item())
        '''
        loss.item() 是一个标量

默认 n=1，表示这个 loss 值代表 1 个 batch 的平均 loss
        '''
        metric_logger.meters['iou'].update(iou.item(), n=batch_size)
        '''
        iou.item() 是一个标量

n=batch_size，表示这个 iou 值代表了 batch_size 个样本的平均 IoU
        '''

        if loss_kl is not None:
            metric_logger.update(loss_kl=loss_kl.item())
        #注意 iou 是用 update 加 n=batch_size 的方式，因为 IoU 是每个样本的，要正确平均。

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* iou {iou.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(iou=metric_logger.iou, losses=metric_logger.loss))

    '''
    {
    'loss': 0.182,
    'iou': 0.851,
    'loss_kl': 0.023  # 如果有的话
}
    '''
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
#返回平均 IoU 和 loss