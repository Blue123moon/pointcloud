import h5py
import random
import os
import math

# ========== 配置 ==========
h5_path = "/home/huangkaihao/pointcloud2026.3.19/train_5pec.h5"
output_dir = "/home/huangkaihao/pointcloud2026.3.19/3DShape2VecSet/ShapeNetV2_point/"

# 划分比例
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# 固定随机种子，保证可复现
random.seed(42)

# ========== 创建输出目录 ==========
os.makedirs(output_dir, exist_ok=True)

# 划分策略
# 大类别：训练集 94%，验证集 2%，测试集 4%
# 小类别：保证每个集合至少有 min_samples 个样本
MIN_VAL = 1    # 验证集最少样本数
MIN_TEST = 1   # 测试集最少样本数


# ========== 打开 H5 文件并划分 ==========
with h5py.File(h5_path, 'r') as f:
    # 获取所有类别（只保留以 '0' 开头的 ShapeNet 类别）
    categories = [c for c in f.keys() if c.startswith('0')]
    categories.sort()
    
    print(f"找到 {len(categories)} 个类别")
    print("=" * 60)
    
    for category in categories:
        category_group = f[category]
        model_ids = list(category_group.keys())
        n = len(model_ids)
        
        # 随机打乱
        random.shuffle(model_ids)
        
        # 判断是否小类别
        if n >= 50:  # 大类别，按比例划分
            train_ratio = 0.8
            val_ratio = 0.1
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)
        elif n >= 10:  # 中等类别，保证每个集合至少有 MIN_VAL 个
            # 先预留 MIN_VAL 给验证集，MIN_VAL 给测试集
            train_end = n - MIN_VAL - MIN_TEST
            val_end = train_end + MIN_VAL
        else:  # 极小类别（<10），尽量保证训练集多，但测试集至少有1个
            if n >= 3:
                train_end = n - 2
                val_end = train_end + 1
            else:
                # 极少数（1-2个模型），全部用于训练
                train_end = n
                val_end = n
        # 剩下的都是测试集
        
        train_ids = model_ids[:train_end]
        val_ids = model_ids[train_end:val_end]
        test_ids = model_ids[val_end:]
        
        # 打印统计
        print(f"\n类别: {category}")
        print(f"  总模型数: {n}")
        print(f"  训练集: {len(train_ids)} ({len(train_ids)/n*100:.1f}%)")
        print(f"  验证集: {len(val_ids)} ({len(val_ids)/n*100:.1f}%)")
        print(f"  测试集: {len(test_ids)} ({len(test_ids)/n*100:.1f}%)")
        
        # 创建类别目录
        cat_dir = os.path.join(output_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        
        # 写入 train.lst
        with open(os.path.join(cat_dir, 'train.lst'), 'w') as lst_file:
            for mid in train_ids:
                lst_file.write(f"{mid}.npz\n")
        
        # 写入 val.lst
        with open(os.path.join(cat_dir, 'val.lst'), 'w') as lst_file:
            for mid in val_ids:
                lst_file.write(f"{mid}.npz\n")
        
        # 写入 test.lst
        with open(os.path.join(cat_dir, 'test.lst'), 'w') as lst_file:
            for mid in test_ids:
                lst_file.write(f"{mid}.npz\n")
    
    print("\n" + "=" * 60)
    print("划分完成！")
    print(f"输出目录: {output_dir}")