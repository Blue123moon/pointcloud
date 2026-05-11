import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

torch.set_num_threads(8)

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_shape_surface_occupancy_dataset
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_ae

from engine_ae import train_one_epoch, evaluate

def get_args_parser():
     # ... 参数定义 ...
    parser = argparse.ArgumentParser('Autoencoder', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')#每块 GPU 上的批次大小
    parser.add_argument('--epochs', default=800, type=int)#训练轮数
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')
    #梯度累积步数。如果显存不够，可以设 >1，这样每 accum_iter 步才更新一次参数，等效于 batch_size 扩大 accum_iter 倍
    #有效 batch_size = batch_size × accum_iter × GPU数量
    '''
    如果你的 GPU 显存放不下 64 张图，只能放 16 张，但你又想达到 batch_size=64 的效果，就可以用梯度累积。

设置 accum_iter=4：

读第 1 个 mini-batch（16 张图），计算 loss，反向传播得到梯度 → 但不更新参数，只累积梯度

读第 2 个 mini-batch（16 张图），计算 loss，反向传播得到梯度 → 累加到之前的梯度上

读第 3 个 mini-batch（16 张图），同样累加梯度

读第 4 个 mini-batch（16 张图），累加梯度

现在累积了 4×16=64 张图的梯度，用这个累积的梯度更新一次参数

清空梯度，重复这个过程。这样就达到了 batch_size=64 的训练效果，但每次只需要处理 16 张图，适合显存有限的情况。
例子：

单 GPU batch_size = 16

accum_iter = 4

GPU 数量 = 4

有效 batch_size = 16 × 4 × 4 = 256

相当于你用 4 块 GPU，每块每次只看 16 张图，但累积 4 步后，你相当于一次看了 256 张图的效果
    '''


    # Model parameters
    parser.add_argument('--model', default='ae_blob64', type=str, metavar='MODEL',
                        help='Name of model to train')
    #--model：选择用哪个模型架构。在 models_ae.py 里定义，比如 kl_d512_m512_l32、kl_d512_m512_l16 等

    parser.add_argument('--point_cloud_size', default=2048, type=int,
                        help='input size')
    #--point_cloud_size：输入点云的大小，默认 2048 个点

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    #--clip_grad：梯度裁剪阈值，防止梯度爆炸
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    #--point_cloud_size：输入点云的大小，默认 2048 个点
    parser.add_argument('--blr', type=float, default=1e-4, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    #如果没指定，用 --blr 根据公式自动计算：lr = blr × 有效batch_size / 256，让学习率随 batch size 线性缩放，保持训练动力学一致。
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')
    #--min_lr：学习率衰减的最小值
    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR')

    # k-aware supervision: weight+smoothing + GT voxel-resolution schedule
    parser.add_argument('--k_aware_supervision', action='store_true',
                        help='Enable k-aware supervision in training')
    #启用分级监督（默认开启）
    parser.add_argument('--no_k_aware_supervision', action='store_false', dest='k_aware_supervision')
    parser.set_defaults(k_aware_supervision=True)
    #禁用分级监督，使用原始训练方式
    parser.add_argument('--k_coarse_max', type=int, default=64,
                        help='k <= this threshold uses coarse supervision')
    parser.add_argument('--k_medium_max', type=int, default=256,
                        help='coarse < k <= this threshold uses medium supervision')
    #根据 k 值大小，分成三个等级。
    parser.add_argument('--near_w_coarse', type=float, default=0.02,
                        help='Near-surface loss weight for coarse k')
    parser.add_argument('--near_w_medium', type=float, default=0.05,
                        help='Near-surface loss weight for medium k')
    parser.add_argument('--near_w_fine', type=float, default=0.10,
                        help='Near-surface loss weight for fine k')
    #表面点损失权重
    parser.add_argument('--vol_smooth_coarse', type=float, default=0.15,
                        help='Volume label smoothing for coarse k')
    parser.add_argument('--vol_smooth_medium', type=float, default=0.05,
                        help='Volume label smoothing for medium k')
    parser.add_argument('--vol_smooth_fine', type=float, default=0.0,
                        help='Volume label smoothing for fine k')
    #对空间点的 GT 标签进行平滑。
    parser.add_argument('--near_smooth_coarse', type=float, default=0.25,
                        help='Near label smoothing for coarse k')
    parser.add_argument('--near_smooth_medium', type=float, default=0.10,
                        help='Near label smoothing for medium k')
    parser.add_argument('--near_smooth_fine', type=float, default=0.0,
                        help='Near label smoothing for fine k')
    #表面点标签平滑
    parser.add_argument('--k_res_coarse', type=int, default=8,
                        help='GT voxel resolution for coarse k supervision')
    parser.add_argument('--k_res_medium', type=int, default=16,
                        help='GT voxel resolution for medium k supervision')
    parser.add_argument('--k_res_fine', type=int, default=32,
                        help='GT voxel resolution for fine k supervision')
    #GT 分辨率（降采样）
    
    #--warmup_epochs：前 40 轮学习率从 0 线性增加到目标值
    '''
    训练刚开始时，模型权重是随机初始化的，非常“脆弱”。如果一开始就用很大的学习率，模型可能会“跑偏”甚至“爆炸”。

预热怎么做
设置 warmup_epochs=40：

前 40 个 epoch：

第 1 个 epoch：学习率 = 目标学习率 × (1/40)

第 2 个 epoch：学习率 = 目标学习率 × (2/40)

...

第 40 个 epoch：学习率 = 目标学习率 × (40/40) = 目标学习率
前 40 轮：线性上升（预热）

40 轮后：余弦下降（慢慢减小）
    '''


    # Dataset parameters
    parser.add_argument('--data_path', default='/ibex/scratch/projects/c2168/diffusion-shapes/datasets', type=str,
                        help='dataset path')
    #--data_path：预处理好的数据存放路径
    parser.add_argument('--output_dir', default='./output/',
                        help='path where to save, empty for no saving')
    #--output_dir：模型保存路径
    parser.add_argument('--log_dir', default='./output/',
                        help='path where to tensorboard log')
    #--log_dir：TensorBoard 日志路径
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
   
    parser.add_argument('--seed', default=0, type=int)
     #--seed：随机种子，保证可重复性
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    #--resume：从之前的 checkpoint 继续训练

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    #--eval：只评估不训练
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=60, type=int)
    #--num_workers：数据加载线程数
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    #--pin_mem：是否锁页内存（加快 CPU→GPU 传输）
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=False)

    # distributed training parameters这些参数用于多 GPU 分布式训练
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    return parser

def main(args):
    misc.init_distributed_mode(args)#这个函数来自 util/misc.py
    '''
    负责：

读取环境变量（RANK, WORLD_SIZE, LOCAL_RANK）

初始化分布式进程组

设置当前 GPU
    '''

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))
    #打印配置信息

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()#保证不同进程有不同的随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True#让 cuDNN 自动寻找最优算法，加速训练
    '''
    cudnn.benchmark = True
PyTorch 会先跑几个 warmup batch，测试各种算法的速度

找出当前硬件上最快的算法

之后的所有操作都用这个最快算法

设置 False 时
每次都用一个默认算法（不一定最快）。

举个栗子
你要做 100 万次 3×3 卷积：

benchmark=False：每次都用算法 A（耗时 0.1ms）

benchmark=True：前 10 次测试找到算法 B（耗时 0.05ms），后面 999,990 次都用算法 B

总时间：

False：1,000,000 × 0.1ms = 100 秒

True：10 × 0.1ms + 999,990 × 0.05ms ≈ 50 秒

几乎快一倍！

注意事项
只在输入尺寸固定不变时有效。如果你的图像尺寸每次都不一样，需要每次都重新找最快算法，反而变慢

在这个项目里，输入点云大小固定 2048，查询点数量固定 2048，所以适合用
    '''

    dataset_train = build_shape_surface_occupancy_dataset('train', args=args)#
    dataset_val = build_shape_surface_occupancy_dataset('val', args=args)
    #加载数据集，返回 PyTorch Dataset 对象

    if True:  # args.distributed:设置数据采样器（分布式训练用）
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        #分布式训练时，每个进程只处理一部分数据，用 DistributedSampler 保证数据不重复。shuffle=True 可以在每轮打乱数据，减少监控偏差。
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    #初始化 TensorBoard，只在主进程（rank=0）创建日志写入器
    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None
    '''
    什么是主进程？
在分布式训练中，你有多个 GPU 同时训练：

rank 0：主进程

rank 1：从进程

rank 2：从进程

rank 3：从进程

为什么只让 rank 0 写日志？
python
if global_rank == 0 and args.log_dir is not None and not args.eval:
    log_writer = SummaryWriter(log_dir=args.log_dir)
else:
    log_writer = None
如果所有进程都写同一个日志文件：

文件冲突：多个进程同时写一个文件，可能损坏

重复记录：同样的数据被记录 4 次

性能浪费：没必要

怎么同步？
虽然只有 rank 0 写日志，但 rank 0 知道所有进程的信息：

每个进程计算自己的 loss

通过 dist.all_reduce 把所有进程的 loss 加起来

rank 0 拿到总和，除以进程数得到平均 loss

rank 0 把这个平均 loss 写入 TensorBoard

这样既避免了冲突，又记录了全局信息
    '''
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        prefetch_factor=2,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        # batch_size=args.batch_size,
        batch_size=1,
        # num_workers=args.num_workers,
        num_workers=1,
        pin_memory=args.pin_mem,
        drop_last=False
    )
    #注意：验证集 batch_size=1，因为每个形状单独评估。
    
    model = models_ae.__dict__[args.model](N=args.point_cloud_size)#根据 --model 参数从 models_ae.py 里取出对应的模型类，传入 N=args.point_cloud_size 告诉模型输入点云大小
    '''--model kl_d512_m512_l8'''
    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    #这是 linear scaling rule：batch size 翻倍，学习率也翻倍
    '''
    当 batch size 翻倍时，学习率也应该翻倍

为什么？
直觉理解：

batch size 小：每次看很少的样本，梯度 noisy，需要小步走（小学习率）

batch size 大：每次看很多样本，梯度 estimate 更准，可以大步走（大学习率）

数学解释：

梯度是对整个数据集梯度的估计

batch size 越大，估计越准，方差越小

所以可以用更大的步长
除以 256 是一个经验基准
    '''
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    #包装分布式模型
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    # # build optimizer with layer-wise lr decay (lrd)
    # param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
    #     no_weight_decay_list=model_without_ddp.no_weight_decay(),
    #     layer_decay=args.layer_decay
    # )
    optimizer = torch.optim.AdamW(model_without_ddp.parameters(), lr=args.lr)
    loss_scaler = NativeScaler()
    '''
    使用 AdamW 优化器

NativeScaler 是自定义的混合精度训练辅助类（来自 misc.py）
    '''
    criterion = torch.nn.BCEWithLogitsLoss()
    #Binary Cross Entropy with Logits，用于 occupancy 预测。

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)
    #加载 checkpoint（如果指定）

    if args.eval:
        test_stats = evaluate(data_loader_val, model, device)
        print(f"iou of the network on the {len(dataset_val)} test images: {test_stats['iou']:.3f}")
        exit(0)
    #评估模式（如果只评估）


    #主训练循环
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_iou = 0.0
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        # 训练一个 epoch时，调用 DistributedSampler 的 set_epoch() 方法，确保每轮数据顺序不同（如果 shuffle=True），提高训练效果。
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad,
            log_writer=log_writer,
            args=args
        )
        '''
        初始化
    ↓
遍历每个 batch for data_iter_step, (points, labels, surface, _) in enumerate(data_loader):  每个 iteration 处理一个 batch 的数据：
    ↓
    更新学习率
    ↓
    数据移到 GPU
    ↓
    前向传播
    ↓
    计算损失
    ↓
    计算 IoU 指标
    ↓
    梯度累积和反向传播
    ↓
    记录指标
    ↓
    日志写入（每 accum_iter 步）
    ↓
结束遍历
    ↓
同步所有 GPU 的统计
    ↓
打印并返回平均指标
        '''
        # 每10轮或最后一轮保存模型
        if args.output_dir and (epoch % 10 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)
        #  有评估时（if 分支），每5轮或最后一轮评估模型在验证集上的性能，并记录日志
        if epoch % 5 == 0 or epoch + 1 == args.epochs:
            '''
            训练5轮，就用当前模型在验证集上跑一次

            为什么需要定期评估？
2.1 监控过拟合（最重要！）
训练过程中，模型在训练集上的 loss 会一直下降，但在验证集上的 loss 可能先下降后上升——这就是过拟合。

例子：

text
epoch 0: 训练 loss=1.0, 验证 loss=1.0
epoch 5: 训练 loss=0.3, 验证 loss=0.4  ← 还在进步
epoch 10: 训练 loss=0.1, 验证 loss=0.3 ← 验证 loss 开始上升
epoch 15: 训练 loss=0.05, 验证 loss=0.5 ← 明显过拟合
epoch 20: 训练 loss=0.02, 验证 loss=0.8 ← 严重过拟合
如果只在最后评估：

你只会看到 epoch 20 的验证 loss=0.8

你不知道其实 epoch 10 的模型更好（验证 loss=0.3）

2.2 选择最佳模型
通过定期评估，你可以：

python
if test_stats['iou'] > best_iou:
    best_iou = test_stats['iou']
    torch.save(model.state_dict(), 'best_model.pth')
这样最后你保存的是验证集上表现最好的模型，而不是最后一个 epoch 的模型。
            '''
            test_stats = evaluate(data_loader_val, model, device)#evaluate 函数在验证集上运行模型，计算 loss 和 IoU
            print(f"iou of the network on the {len(dataset_val)} test images: {test_stats['iou']:.3f}")
            #打印当前 IoU
            max_iou = max(max_iou, test_stats["iou"])
            #记录到目前为止看到的最好 IoU
            print(f'Max iou: {max_iou:.2f}%')

            if log_writer is not None:
                log_writer.add_scalar('perf/test_iou', test_stats['iou'], epoch)#perf/test_iou：验证集 IoU 曲线，x 轴是 epoch
                log_writer.add_scalar('perf/test_loss', test_stats['loss'], epoch)#perf/test_loss：验证集 loss 曲线

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},# 训练指标加 train_ 前缀
                            **{f'test_{k}': v for k, v in test_stats.items()},# 验证指标加 test_ 前缀
                            #** 的作用：解包字典，把多个字典合并成一个。
                            'epoch': epoch,
                            'n_parameters': n_parameters}
            '''
            假设：

            python
            train_stats = {'loss': 0.275, 'iou': 0.842}
            test_stats = {'loss': 0.182, 'iou': 0.851}
            构建结果：

            python
            {
                'train_loss': 0.275,
                'train_iou': 0.842,
                'test_loss': 0.182,
                'test_iou': 0.851,
                'epoch': 10,
                'n_parameters': 12345678
            }
            '''
        else:# 没有评估时（else 分支）
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                            'epoch': epoch,
                            'n_parameters': n_parameters}
            '''
            'n_parameters': n_parameters
记录模型大小，方便不同模型比较
            '''
        # 写入日志文件
        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)