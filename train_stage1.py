"""
Stage 1: huấn luyện MLP a trên feature của frozen image encoder để phân loại
normal / abnormal (BCE + Supervised Contrastive), sau đó tính normal centroid và
abnormal centroid trên toàn bộ tập training.

Làm ở hai mức:
  - mức ảnh:   feature CLS (input của các MLP b_i)             -> centroid_normal / centroid_abnormal
  - mức patch: patch token của từng tầng output (nhãn từ mask) -> patch_centroids (K, 2, C)

Checkpoint lưu ra: mlp_a, centroid_normal, centroid_abnormal, config,
                   patch_mlp_a, patch_centroids, patch_layers.
"""
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import json
from datetime import datetime

import torch
import torchvision.transforms as transforms
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from tools import setup_seed, Logger
from dataset import get_data
from method.custom_clip import create_model_and_transforms
from method.prior import PriorMLP, SupConLoss, compute_centroids, patch_labels_from_mask

setup_seed(111)


def build_frozen_clip(args, device):
    """Frozen CLIP + preprocess giống hệt AdaCLIP_Trainer."""
    clip, _, preprocess = create_model_and_transforms(args.model, args.image_size, pretrained='openai')
    clip = clip.to(device).eval()
    for p in clip.parameters():
        p.requires_grad_(False)

    preprocess.transforms[0] = transforms.Resize(size=(args.image_size, args.image_size),
                                                 interpolation=transforms.InterpolationMode.BICUBIC,
                                                 max_size=None)
    preprocess.transforms[1] = transforms.CenterCrop(size=(args.image_size, args.image_size))
    target_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor()
    ])
    return clip, preprocess, target_transform


@torch.no_grad()
def extract_features(clip, dataset_name, preprocess, target_transform, out_layers, args, device, training):
    """Feature CLS của frozen encoder (đúng feature đang đưa vào các MLP b_i). Có cache ra đĩa."""
    cache_dir = os.path.join(args.save_path, 'features')
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f'{dataset_name}-{args.model}-{args.image_size}.pt')
    if os.path.exists(cache_path) and not args.no_cache:
        cache = torch.load(cache_path)
        return cache['features'], cache['labels']

    _, data, _ = get_data(dataset_type_list=dataset_name, transform=preprocess,
                          target_transform=target_transform, training=training)
    loader = torch.utils.data.DataLoader(data, batch_size=args.feat_batch_size, shuffle=False,
                                         num_workers=args.num_workers)
    features, labels = [], []
    for items in tqdm(loader, desc=f'Extracting {dataset_name}'):
        with torch.amp.autocast('cuda'):
            cls_feature, _ = clip.visual(items['img'].to(device), out_layers=out_layers)
        features.append(cls_feature.float().cpu())
        labels.append((items['anomaly'] > 0.5).long())

    features, labels = torch.cat(features), torch.cat(labels)
    torch.save({'features': features, 'labels': labels}, cache_path)
    return features, labels


@torch.no_grad()
def extract_patch_features(clip, dataset_name, preprocess, target_transform, out_layers, args, device, training):
    """Lấy mẫu patch token của frozen encoder ở các tầng output, nhãn patch lấy từ mask. Có cache.

    Mỗi ảnh lấy tối đa patches_per_image patch: một nửa từ vùng bất thường (nếu có), một nửa từ
    vùng bình thường. Trả về features (N, K, C) float16 và labels (N,).
    """
    cache_dir = os.path.join(args.save_path, 'features')
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir, f'{dataset_name}-{args.model}-{args.image_size}-patch{args.patches_per_image}'
                   f'-r{args.patch_abnormal_ratio}.pt')
    if os.path.exists(cache_path) and not args.no_cache:
        cache = torch.load(cache_path)
        return cache['features'], cache['labels']

    _, data, _ = get_data(dataset_type_list=dataset_name, transform=preprocess,
                          target_transform=target_transform, training=training)
    loader = torch.utils.data.DataLoader(data, batch_size=args.feat_batch_size, shuffle=False,
                                         num_workers=args.num_workers)
    half = args.patches_per_image // 2
    features, labels = [], []
    for items in tqdm(loader, desc=f'Extracting patches {dataset_name}'):
        with torch.amp.autocast('cuda'):
            _, patch_tokens = clip.visual(items['img'].to(device), out_layers=out_layers)
        tokens = torch.stack([t[:, 1:] for t in patch_tokens], dim=2)        # (B, L, K, C), bỏ CLS
        mask = (items['img_mask'].squeeze(1) > 0.5).to(device)
        patch_labels = patch_labels_from_mask(mask, int(tokens.shape[1] ** 0.5), args.patch_abnormal_ratio)

        for b in range(len(tokens)):
            picked = []
            for c in (1, 0):
                idx = torch.nonzero(patch_labels[b] == c).flatten()
                picked.append(idx[torch.randperm(len(idx), device=device)[:half]])
            picked = torch.cat(picked)
            features.append(tokens[b, picked].half().cpu())
            labels.append(patch_labels[b, picked].cpu())

    features, labels = torch.cat(features), torch.cat(labels)
    torch.save({'features': features, 'labels': labels}, cache_path)
    return features, labels


@torch.no_grad()
def evaluate(mlp_a, features, labels, centroids, device):
    """AUROC theo logit của classifier và theo khoảng cách cosine tới 2 centroid."""
    mlp_a.eval()
    z, logit = mlp_a(features.to(device))
    z = F.normalize(z, dim=-1)
    c = F.normalize(torch.stack(centroids).to(device), dim=-1)
    centroid_score = z @ c[1] - z @ c[0]

    y = labels.numpy()
    acc = ((logit > 0).long().cpu() == labels).float().mean().item()
    return acc, roc_auc_score(y, logit.cpu().numpy()), roc_auc_score(y, centroid_score.cpu().numpy())


def fit_prior(tag, train_x, train_y, test_x, test_y, epochs, batch_size, args, device, logger):
    """Huấn luyện một MLP a (BCE + SupCon) trên feature đã cache. Trả về (mlp_a, centroid_n, centroid_a)."""
    n_abnormal = int(train_y.sum())
    n_normal = len(train_y) - n_abnormal
    logger.info(f'[{tag}] Train: {n_normal} normal, {n_abnormal} abnormal | '
                f'Test ({args.testing_data}): {int((test_y == 0).sum())} normal, {int(test_y.sum())} abnormal')

    mlp_a = PriorMLP(dim=train_x.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout,
                     residual=args.residual).to(device)
    optimizer = torch.optim.AdamW(mlp_a.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_normal / max(n_abnormal, 1), device=device))
    supcon = SupConLoss(temperature=args.supcon_temperature)

    train_x, train_y = train_x.to(device), train_y.to(device)
    for epoch in range(epochs):
        mlp_a.train()
        perm = torch.randperm(len(train_x), device=device)
        sums = {'bce': 0.0, 'supcon': 0.0}
        n_batches = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            x, y = train_x[idx], train_y[idx]

            z, logit = mlp_a(x)
            loss_bce = bce(logit, y.float())
            loss_con = supcon(z, y)
            loss = loss_bce + args.supcon_weight * loss_con

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sums['bce'] += loss_bce.item()
            sums['supcon'] += loss_con.item()
            n_batches += 1
        scheduler.step()

        if (epoch + 1) % args.print_freq == 0 or epoch == epochs - 1:
            centroids = compute_centroids(mlp_a, train_x, train_y.cpu())
            tr = evaluate(mlp_a, train_x, train_y.cpu(), centroids, device)
            te = evaluate(mlp_a, test_x, test_y, centroids, device)
            logger.info(
                '[{}] epoch [{}/{}] bce:{:.4f} supcon:{:.4f} | train acc:{:.4f} auroc:{:.4f} centroid-auroc:{:.4f} | '
                'test acc:{:.4f} auroc:{:.4f} centroid-auroc:{:.4f}'.format(
                    tag, epoch + 1, epochs, sums['bce'] / n_batches, sums['supcon'] / n_batches, *tr, *te))

    # Centroid trên toàn bộ tập training, trong không gian của MLP a
    centroid_normal, centroid_abnormal = compute_centroids(mlp_a, train_x, train_y.cpu())
    cos = F.cosine_similarity(centroid_normal, centroid_abnormal, dim=0).item()
    logger.info(f'[{tag}] cos(normal centroid, abnormal centroid) = {cos:.4f}')
    return mlp_a, centroid_normal, centroid_abnormal


def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_root = os.path.join(args.save_path, 'models')
    log_root = os.path.join(args.save_path, 'logs')
    os.makedirs(model_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    logger = Logger(os.path.join(log_root, f'stage1-{datetime.now().strftime("%Y%m%d-%H%M%S")}.txt'))
    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')

    with open(os.path.join('./model_configs', f'{args.model}.json'), 'r') as f:
        model_configs = json.load(f)
    n_layers = model_configs['vision_cfg']['layers']
    out_layers = [n_layers // 4 * i for i in range(1, 5)]

    # Features của frozen image encoder
    clip, preprocess, target_transform = build_frozen_clip(args, device)

    def gather(extract, names, training):
        parts = [extract(clip, name, preprocess, target_transform, out_layers, args, device, training)
                 for name in names]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    train_x, train_y = gather(extract_features, args.training_data, True)
    test_x, test_y = gather(extract_features, [args.testing_data], False)
    if args.patch_level:
        train_px, train_py = gather(extract_patch_features, args.training_data, True)
        test_px, test_py = gather(extract_patch_features, [args.testing_data], False)
    del clip
    torch.cuda.empty_cache()

    # Mức ảnh: MLP a trên feature CLS
    mlp_a, centroid_normal, centroid_abnormal = fit_prior(
        'image', train_x, train_y, test_x, test_y, args.epoch, args.batch_size, args, device, logger)
    ckpt = {
        'mlp_a': mlp_a.state_dict(),
        'centroid_normal': centroid_normal,
        'centroid_abnormal': centroid_abnormal,
        'config': dict(dim=train_x.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout,
                       residual=args.residual),
    }

    # Mức patch: một MLP a cho patch token của từng tầng output
    if args.patch_level:
        patch_mlps, patch_centroids = [], []
        for k, layer in enumerate(out_layers):
            mlp, c_normal, c_abnormal = fit_prior(
                f'patch-layer{layer}', train_px[:, k].float(), train_py, test_px[:, k].float(), test_py,
                args.patch_epoch, args.patch_batch_size, args, device, logger)
            patch_mlps.append(mlp.state_dict())
            patch_centroids.append(torch.stack([c_normal, c_abnormal]))
        ckpt.update(patch_mlp_a=patch_mlps, patch_centroids=torch.stack(patch_centroids),
                    patch_layers=out_layers)

    ckpt_path = args.prior_ckpt or os.path.join(
        model_root, f'prior-{"-".join(args.training_data)}-{args.model}.pth')
    torch.save(ckpt, ckpt_path)
    logger.info(f'Saved MLP a + centroids to {ckpt_path}')


def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("Stage 1: prior MLP", add_help=True)

    parser.add_argument("--training_data", type=str, default=["mvtec", "colondb"], nargs='+')
    parser.add_argument("--testing_data", type=str, default="visa")
    parser.add_argument("--save_path", type=str, default='./workspaces/two_stage')
    parser.add_argument("--prior_ckpt", type=str, default='',
                        help="Where to save MLP a + centroids (default: <save_path>/models/prior-<data>-<model>.pth)")
    parser.add_argument("--model", type=str, default="ViT-L-14-336",
                        choices=["ViT-B-16", "ViT-B-32", "ViT-L-14", "ViT-L-14-336"])
    parser.add_argument("--image_size", type=int, default=518)

    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size on cached features")
    parser.add_argument("--feat_batch_size", type=int, default=16, help="Batch size for the frozen encoder")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--print_freq", type=int, default=5)
    parser.add_argument("--no_cache", action='store_true', help="Re-extract features even if a cache exists")

    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--residual", type=str2bool, default=True,
                        help="MLP a output = x + mlp(x), keeps centroids close to the CLIP feature space")
    parser.add_argument("--supcon_weight", type=float, default=1.0)
    parser.add_argument("--supcon_temperature", type=float, default=0.1)

    # Mức patch (cho nhánh segmentation ở stage 2)
    parser.add_argument("--patch_level", type=str2bool, default=True,
                        help="Also learn patch-level MLP a + patch centroids for every output layer")
    parser.add_argument("--patches_per_image", type=int, default=32,
                        help="Patches sampled per image (half abnormal, half normal)")
    parser.add_argument("--patch_abnormal_ratio", type=float, default=0.25,
                        help="A patch is abnormal if more than this fraction of its pixels is anomalous")
    parser.add_argument("--patch_epoch", type=int, default=20)
    parser.add_argument("--patch_batch_size", type=int, default=1024)

    train(parser.parse_args())
