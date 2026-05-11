from tqdm import tqdm
from pathlib import Path
import util.misc as misc
from util.shapenet import ShapeNet, category_ids
import models_ae
import mcubes
import trimesh
from scipy.spatial import cKDTree as KDTree
import numpy as np
import torch
import argparse
import os
from datetime import datetime
from skimage import measure

def extract_mesh(volume, level=0.0):
    """Extract mesh from volume using either PyMCubes or scikit-image."""
    if hasattr(mcubes, 'marching_cubes'):
        return mcubes.marching_cubes(volume, level)
    verts, faces, _, _ = measure.marching_cubes(volume, level=level)
    return verts, faces

def compute_iou(logits, labels):
    """计算 IoU - logits 和 labels 都是 1D 张量"""
    pred = (logits >= 0).float()
    intersection = (pred * labels).sum()
    union = (pred + labels).clamp(0, 1).sum()
    return (intersection / (union + 1e-5)).item()

def compute_chamfer_and_fscore(pred_mesh, gt_points, threshold=0.02):
    """计算 Chamfer Distance 和 F-score"""
    pred_points = pred_mesh.sample(100000)
    
    # 确保是 numpy 数组
    if torch.is_tensor(gt_points):
        gt_points = gt_points.cpu().numpy()
    
    tree1 = KDTree(pred_points)
    dist1, _ = tree1.query(gt_points)
    chamfer1 = np.mean(dist1)
    
    tree2 = KDTree(gt_points)
    dist2, _ = tree2.query(pred_points)
    chamfer2 = np.mean(dist2)
    
    cd = chamfer1 + chamfer2
    
    recall = float(sum(d < threshold for d in dist2)) / len(dist2)
    precision = float(sum(d < threshold for d in dist1)) / len(dist1)
    fscore = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0
    
    return cd, fscore

def write_log(output_dir, content):
    """追加写入 log.txt"""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, 'log.txt')
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(content + '\n')
        f.flush()

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='kl_d512_m512_l8', type=str)
parser.add_argument('--pth', required=True, type=str)
parser.add_argument('--device', default='cuda', help='device')
parser.add_argument('--seed', default=0, type=int)
parser.add_argument('--data_path', type=str, required=True)
parser.add_argument('--chunk_size', type=int, default=30000, help='Chunk size for decoding')
parser.add_argument('--k_values', type=str, default='1,2,4,8,16,32,64,128,256,512',
                    help='Comma-separated list of k values to test')
parser.add_argument('--output_dir', type=str, default='output/eval_nested', help='Directory for log.txt')
args = parser.parse_args()

def main():
    print(args)
    
    # 写入开始标记
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_log(args.output_dir, f"\n{'='*60}")
    write_log(args.output_dir, f"Nested Dropout Evaluation started at {timestamp}")
    write_log(args.output_dir, f"Checkpoint: {args.pth}")
    write_log(args.output_dir, f"Model: {args.model}")
    write_log(args.output_dir, f"K values: {args.k_values}")
    write_log(args.output_dir, f"{'='*60}")
    
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 解析 k 值
    k_values = [int(k) for k in args.k_values.split(',')]
    print(f"Testing k values: {k_values}")
    write_log(args.output_dir, f"Testing k values: {k_values}")
    
    device = torch.device(args.device)
    
    # 加载模型
    model = models_ae.__dict__[args.model]()
    model.eval()
    model.load_state_dict(torch.load(args.pth, map_location='cpu')['model'], strict=True)
    model.to(device)
    
    # 准备网格
    density = 128
    gap = 2. / density
    x = np.linspace(-1, 1, density+1)
    y = np.linspace(-1, 1, density+1)
    z = np.linspace(-1, 1, density+1)
    xv, yv, zv = np.meshgrid(x, y, z)
    grid = torch.from_numpy(np.stack([xv, yv, zv]).astype(np.float32))
    grid = grid.view(3, -1).transpose(0, 1)[None].to(device)
    
    # 存储每个类别的结果
    all_results = {}
    
    with torch.no_grad():
        for category, _ in list(category_ids.items()):
            print(f"\n=== Processing category: {category} ===")
            write_log(args.output_dir, f"\n--- Category: {category} ---")
            
            dataset_test = ShapeNet(args.data_path, split='test', 
                                   categories=[category], transform=None, 
                                   sampling=False, return_surface=True, 
                                   surface_sampling=True, pc_size=2048)
            
            if len(dataset_test) == 0:
                print(f"  Skipping {category}: no test samples")
                write_log(args.output_dir, f"  Skipping {category}: no test samples")
                continue
            
            data_loader_test = torch.utils.data.DataLoader(
                dataset_test, batch_size=1, num_workers=4, drop_last=False)
            
            category_results = {k: {'iou': []} for k in k_values}
            cd_values = []
            fscore_values = []
            
            for batch in tqdm(data_loader_test, desc=f"Testing {category}"):
                points, labels, surface, _ = batch
                surface = surface.to(device)
                labels = labels.to(device)
                points = points.to(device)
                
                # 编码
                _, z = model.encode(surface)
                
                for k in k_values:
                    z_masked = z.clone()
                    if k < 512:
                        z_masked[:, k:, :] = 0
                    
                    # 解码
                    logits = model.decode(z_masked, points)
                    
                    # 关键修复：调整形状 [1, N, 1] -> [N]
                    if logits.dim() == 3:
                        logits_1d = logits[0, :, 0]  # [1, 1024, 1] -> [1024]
                    else:
                        logits_1d = logits[0]
                    
                    iou = compute_iou(logits_1d, labels[0])
                    category_results[k]['iou'].append(iou)
                
                # 只用 k=512 的网格计算 CD/F-score（节省时间）
                if 512 in k_values:
                    # 分块解码 grid
                    all_logits = []
                    for chunk_start in range(0, grid.shape[1], args.chunk_size):
                        grid_chunk = grid[:, chunk_start:chunk_start+args.chunk_size, :]
                        logits_chunk = model.decode(z, grid_chunk)
                        all_logits.append(logits_chunk.detach())
                    logits_full = torch.cat(all_logits, dim=1)
                    
                    volume = logits_full.view(density+1, density+1, density+1).permute(1, 0, 2).cpu().numpy()
                    verts, faces = extract_mesh(volume, level=0)
                    verts = verts * gap - 1
                    mesh = trimesh.Trimesh(verts, faces)
                    cd, fscore = compute_chamfer_and_fscore(mesh, surface[0].cpu().numpy())
                    cd_values.append(cd)
                    fscore_values.append(fscore)
            
            # 打印该类别结果
            print(f"\nCategory {category} results:")
            write_log(args.output_dir, f"Category {category} results:")
            for k in k_values:
                avg_iou = np.mean(category_results[k]['iou'])
                print(f"  k={k:3d}: IoU={avg_iou:.4f}")
                write_log(args.output_dir, f"  k={k:3d}: IoU={avg_iou:.4f}")
            
            if len(cd_values) > 0:
                avg_cd = np.mean(cd_values)
                avg_fscore = np.mean(fscore_values)
                print(f"  k=512: CD={avg_cd:.4f}, F-score={avg_fscore:.4f}")
                write_log(args.output_dir, f"  k=512: CD={avg_cd:.4f}, F-score={avg_fscore:.4f}")
            
            all_results[category] = category_results
    
    # 打印总结
    print("\n" + "="*60)
    print("SUMMARY - All Categories")
    print("="*60)
    write_log(args.output_dir, "\n" + "="*60)
    write_log(args.output_dir, "SUMMARY - All Categories")
    write_log(args.output_dir, "="*60)
    
    for k in k_values:
        all_ious = []
        for cat in category_ids.keys():
            if cat in all_results:
                all_ious.extend(all_results[cat][k]['iou'])
        mean_iou = np.mean(all_ious) if all_ious else 0
        print(f"k={k:3d}: Mean IoU={mean_iou:.4f}")
        write_log(args.output_dir, f"k={k:3d}: Mean IoU={mean_iou:.4f}")
    
    # 写入完成标记
    write_log(args.output_dir, f"\nEvaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    write_log(args.output_dir, f"Checkpoint: {args.pth}")

if __name__ == '__main__':
    main()