"""
Huấn luyện 2 stage (chọn bằng --stage):
  Stage 1: MLP a trên feature của frozen image encoder (Focal + SupCon) -> centroid mức ảnh và mức patch.
  Stage 2: AdaCLIP + centroid loss, state prompt, centroid mức patch (TwoStageTrainer).
"""
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import hashlib
import json
from datetime import datetime

import torch
import torchvision.transforms as transforms
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

# Importing from local modules
from tools import write2csv, setup_paths, setup_seed, log_metrics, Logger
from dataset import get_data, PairAugment, dataset_dict, filter_class_names
from loss import SupConLoss, BinaryFocalLossWithLogits
from method.custom_clip import create_model_and_transforms
from method.evidence_prompt import BlockInputRecorder, EvidencePrompt, frozen_evidence
from method.prior import PriorMLP, compute_centroids, patch_labels_from_mask
from method.trainer_two_stage import TwoStageTrainer
from config import (ANOMALY_CONFIG, add_anomaly_arguments, add_evidence_arguments, add_fusion_arguments,
                    apply_fusion_arguments)

setup_seed(111)


# ==============================================================================================
# Stage 1: MLP a + centroid
# ==============================================================================================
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


def class_tag(dataset_name, include=None, exclude=None):
    """Hậu tố tên cache khi chỉ dùng một phần các lớp (A1 cross-fitting); rỗng khi dùng đủ lớp."""
    full = list(dataset_dict[dataset_name][0])
    kept = filter_class_names(full, include, exclude)
    if kept == full:
        return ''
    return '-c' + hashlib.md5(','.join(kept).encode()).hexdigest()[:8]


@torch.no_grad()
def extract_features(clip, dataset_name, preprocess, target_transform, out_layers, args, device, training,
                     include=None, exclude=None):
    """Feature CLS của frozen encoder (đúng feature đang đưa vào các MLP b_i). Có cache ra đĩa."""
    cache_dir = os.path.join(args.save_path, 'features')
    os.makedirs(cache_dir, exist_ok=True)
    tag = class_tag(dataset_name, include, exclude)
    cache_path = os.path.join(cache_dir, f'{dataset_name}-{args.model}-{args.image_size}{tag}.pt')
    if os.path.exists(cache_path) and not args.no_cache:
        cache = torch.load(cache_path)
        return cache['features'], cache['labels']

    _, data, _ = get_data(dataset_type_list=dataset_name, transform=preprocess,
                          target_transform=target_transform, training=training,
                          include_classes=include, exclude_classes=exclude)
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
def extract_patch_features(clip, dataset_name, preprocess, target_transform, out_layers, args, device, training,
                           include=None, exclude=None):
    """Lấy mẫu patch token của frozen encoder ở các tầng output, nhãn patch lấy từ mask. Có cache.

    Mỗi ảnh lấy tối đa patches_per_image patch: một nửa từ vùng bất thường (nếu có), một nửa từ
    vùng bình thường. Trả về features (N, K, C) float16 và labels (N,).
    """
    cache_dir = os.path.join(args.save_path, 'features')
    os.makedirs(cache_dir, exist_ok=True)
    tag = class_tag(dataset_name, include, exclude)
    cache_path = os.path.join(
        cache_dir, f'{dataset_name}-{args.model}-{args.image_size}-patch{args.patches_per_image}'
                   f'-r{args.patch_abnormal_ratio}{tag}.pt')
    if os.path.exists(cache_path) and not args.no_cache:
        cache = torch.load(cache_path)
        return cache['features'], cache['labels']

    _, data, _ = get_data(dataset_type_list=dataset_name, transform=preprocess,
                          target_transform=target_transform, training=training,
                          include_classes=include, exclude_classes=exclude)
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
    """Huấn luyện một MLP a (Focal + SupCon) trên feature đã cache. Trả về (mlp_a, centroid_n, centroid_a)."""
    n_abnormal = int(train_y.sum())
    n_normal = len(train_y) - n_abnormal
    logger.info(f'[{tag}] Train: {n_normal} normal, {n_abnormal} abnormal | '
                f'Test ({args.testing_data}): {int((test_y == 0).sum())} normal, {int(test_y.sum())} abnormal')

    mlp_a = PriorMLP(dim=train_x.shape[1], hidden_dim=args.prior_hidden_dim, dropout=args.prior_dropout,
                     residual=args.prior_residual).to(device)
    optimizer = torch.optim.AdamW(mlp_a.parameters(), lr=args.prior_learning_rate, weight_decay=args.prior_weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    focal = BinaryFocalLossWithLogits(pos_weight=n_normal / max(n_abnormal, 1), gamma=args.focal_gamma)
    supcon = SupConLoss(temperature=args.supcon_temperature)

    train_x, train_y = train_x.to(device), train_y.to(device)
    for epoch in range(epochs):
        mlp_a.train()
        perm = torch.randperm(len(train_x), device=device)
        sums = {'focal': 0.0, 'supcon': 0.0}
        n_batches = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            x, y = train_x[idx], train_y[idx]

            z, logit = mlp_a(x)
            loss_focal = focal(logit, y)
            loss_con = supcon(z, y)
            loss = loss_focal + args.supcon_weight * loss_con

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sums['focal'] += loss_focal.item()
            sums['supcon'] += loss_con.item()
            n_batches += 1
        scheduler.step()

        if (epoch + 1) % args.prior_print_freq == 0 or epoch == epochs - 1:
            centroids = compute_centroids(mlp_a, train_x, train_y.cpu())
            tr = evaluate(mlp_a, train_x, train_y.cpu(), centroids, device)
            te = evaluate(mlp_a, test_x, test_y, centroids, device)
            logger.info(
                '[{}] epoch [{}/{}] focal:{:.4f} supcon:{:.4f} | train acc:{:.4f} auroc:{:.4f} centroid-auroc:{:.4f} | '
                'test acc:{:.4f} auroc:{:.4f} centroid-auroc:{:.4f}'.format(
                    tag, epoch + 1, epochs, sums['focal'] / n_batches, sums['supcon'] / n_batches, *tr, *te))

    # Centroid trên toàn bộ tập training, trong không gian của MLP a
    centroid_normal, centroid_abnormal = compute_centroids(mlp_a, train_x, train_y.cpu())
    cos = F.cosine_similarity(centroid_normal, centroid_abnormal, dim=0).item()
    logger.info(f'[{tag}] cos(normal centroid, abnormal centroid) = {cos:.4f}')
    return mlp_a, centroid_normal, centroid_abnormal


def train_prior(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_root = os.path.join(args.save_path, 'models')
    log_root = os.path.join(args.save_path, 'logs')
    os.makedirs(model_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    logger = Logger(args.log_path)
    logger.info('============================= Stage 1 ====================================')
    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')

    with open(os.path.join('./model_configs', f'{args.model}.json'), 'r') as f:
        model_configs = json.load(f)
    n_layers = model_configs['vision_cfg']['layers']
    out_layers = [n_layers // 4 * i for i in range(1, 5)]

    # Features của frozen image encoder
    clip, preprocess, target_transform = build_frozen_clip(args, device)

    def gather(extract, names, training, include=None, exclude=None):
        parts = [extract(clip, name, preprocess, target_transform, out_layers, args, device, training,
                         include=include, exclude=exclude)
                 for name in names]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    # A1 cross-fitting: --exclude_classes bỏ lớp khỏi dữ liệu train, --test_include_classes chọn lớp để test
    train_x, train_y = gather(extract_features, args.training_data, True, exclude=args.exclude_classes)
    test_x, test_y = gather(extract_features, [args.testing_data], False, include=args.test_include_classes)
    if args.patch_level:
        train_px, train_py = gather(extract_patch_features, args.training_data, True, exclude=args.exclude_classes)
        test_px, test_py = gather(extract_patch_features, [args.testing_data], False,
                                  include=args.test_include_classes)
    del clip
    torch.cuda.empty_cache()

    # Mức ảnh: MLP a trên feature CLS
    mlp_a, centroid_normal, centroid_abnormal = fit_prior(
        'image', train_x, train_y, test_x, test_y, args.prior_epoch, args.prior_batch_size, args, device, logger)
    ckpt = {
        'mlp_a': mlp_a.state_dict(),
        'centroid_normal': centroid_normal,
        'centroid_abnormal': centroid_abnormal,
        'config': dict(dim=train_x.shape[1], hidden_dim=args.prior_hidden_dim, dropout=args.prior_dropout,
                       residual=args.prior_residual),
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

    ckpt_path = args.prior_ckpt
    torch.save(ckpt, ckpt_path)
    logger.info(f'Saved MLP a + centroids to {ckpt_path}')


# ==============================================================================================
# Prompt đọc bằng chứng đóng băng (không dùng gì của stage 1)
# ==============================================================================================
def build_augment(args):
    if not args.train_aug:
        return None
    return PairAugment(hflip_p=args.aug_hflip, vflip_p=args.aug_vflip, rot90_p=args.aug_rot90,
                       jitter_p=args.aug_jitter, saturation=args.aug_saturation, hue=args.aug_hue,
                       gray_p=args.aug_gray, blur_p=args.aug_blur, p=args.aug_p)


def train_evidence_prompt(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(os.path.dirname(os.path.abspath(args.evidence_ckpt)), exist_ok=True)
    logger = Logger(args.log_path)
    logger.info('============================= Evidence prompt ====================================')
    for key, value in sorted(vars(args).items()):
        if key.startswith('evidence_') or key == 'training_data':
            logger.info(f'{key} = {value}')

    clip, preprocess, target_transform = build_frozen_clip(args, device)
    recorder = BlockInputRecorder(clip.visual)
    _, data, _ = get_data(dataset_type_list=args.training_data, transform=preprocess,
                          target_transform=target_transform, training=True, augment=build_augment(args),
                          exclude_classes=args.exclude_classes)
    loader = DataLoader(data, batch_size=args.feat_batch_size, shuffle=False, num_workers=args.num_workers)

    # Bằng chứng đóng băng của toàn bộ ảnh train, để trên RAM (VisA: khoảng 4.5 GB, fp16)
    g_all, u_all, labels, cls_names = [], None, [], []
    with torch.no_grad():
        for items in tqdm(loader, desc='Extracting frozen evidence'):
            with torch.amp.autocast('cuda'):
                cls_feature, _ = clip.visual(items['img'].to(device), out_layers=[])
            g, u = frozen_evidence(clip.visual, recorder.inputs, cls_feature)
            if u_all is None:
                u_all = torch.empty(len(data), *u.shape[1:], dtype=torch.float16)
            u_all[len(cls_names):len(cls_names) + len(u)] = u.half().cpu()
            g_all.append(g.cpu())
            labels.append((items['anomaly'] > 0.5).long())
            cls_names += items['cls_name']

    prompt = EvidencePrompt(clip, topk=args.evidence_topk).to(device)
    prompt.fit(torch.cat(g_all), u_all, torch.cat(labels), cls_names, steps=args.evidence_steps,
               lr=args.evidence_lr, pairs=args.evidence_pairs, anchor_weight=args.evidence_anchor_weight,
               logger=logger)
    prompt.save(args.evidence_ckpt)
    logger.info(f'Saved evidence prompt to {args.evidence_ckpt}')


# ==============================================================================================
# Stage 2: AdaCLIP + centroid
# ==============================================================================================
def train(args):
    # Configurations
    epochs = args.epoch
    learning_rate = args.learning_rate
    batch_size = args.batch_size
    image_size = args.image_size
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    save_fig = args.save_fig

    # Set up paths
    model_name, image_dir, csv_path, log_path, ckp_path, tensorboard_logger = setup_paths(args)
    # Logger
    logger = Logger(args.log_path)
    logger.info('============================= Stage 2 ====================================')

    # Print basic information
    if args.description:
        logger.info('Description: {:}'.format(args.description))

    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')

    logger.info('Model name: {:}'.format(model_name))

    config_path = os.path.join('./model_configs', f'{args.model}.json')

    # Prepare model
    with open(config_path, 'r') as f:
        model_configs = json.load(f)

    # Set up the feature hierarchy
    n_layers = model_configs['vision_cfg']['layers']
    substage = n_layers // 4
    features_list = args.selected_layers or [substage, substage * 2, substage * 3, substage * 4]

    model = TwoStageTrainer(
        backbone=args.model,
        feat_list=features_list,
        input_dim=model_configs['vision_cfg']['width'],
        output_dim=model_configs['embed_dim'],
        learning_rate=learning_rate,
        device=device,
        image_size=image_size,
        prompting_depth=args.prompting_depth,
        prompting_length=args.prompting_length,
        prompting_branch=args.prompting_branch,
        prompting_type=args.prompting_type,
        use_hsf=args.use_hsf,
        k_clusters=args.k_clusters,
        anomaly_config={name: getattr(args, name) for name in ANOMALY_CONFIG},
        prior_ckpt=args.prior_ckpt,
        centroid_loss_weight=args.centroid_loss_weight,
        centroid_temperature=args.centroid_temperature,
        detach_centroid=args.detach_centroid,
        state_prompt=args.state_prompt,
        state_prompt_scale=args.state_prompt_scale,
        patch_loss_weight=args.patch_loss_weight,
        patch_temperature=args.patch_temperature,
        proto_map_weight=args.proto_map_weight,
        patch_abnormal_ratio=args.patch_abnormal_ratio,
        text_reg_weight=args.text_reg_weight,
        image_reg_weight=args.image_reg_weight,
        rep_loss_weight=args.rep_loss_weight,
        aug_image_losses=args.aug_image_losses,
        patch_fuse=args.patch_fuse,
        evidence_ckpt=args.evidence_ckpt,
        evidence_weight=args.evidence_weight,
    ).to(device)
    # Trộn điểm mức ảnh khi test (validation mỗi epoch và --eval_only); pixel-level không đổi
    apply_fusion_arguments(model, args)

    # B2: augmentation chỉ cho dữ liệu train của stage 2 (stage 1 trích feature một lần và cache lại)
    augment = build_augment(args)
    if augment is not None:
        logger.info('Train augmentation: {}'.format(augment))

    train_data_cls_names, train_data, train_data_root = get_data(
        dataset_type_list=args.training_data,
        transform=model.preprocess,
        target_transform=model.transform,
        training=True,
        augment=augment,
        exclude_classes=args.exclude_classes)

    test_data_cls_names, test_data, test_data_root = get_data(
        dataset_type_list=args.testing_data,
        transform=model.preprocess,
        target_transform=model.transform,
        training=False,
        include_classes=args.test_include_classes)

    logger.info('Data Root: training, {:}; testing, {:}'.format(train_data_root, test_data_root))

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=args.test_batch_size, shuffle=False)

    if args.ckt_path:
        model.load(args.ckt_path)
        logger.info('Loaded checkpoint: {:}'.format(args.ckt_path))

    if args.eval_only:
        metric_dict = model.evaluation(test_dataloader, test_data_cls_names, save_fig, image_dir)
        log_metrics(metric_dict, logger, tensorboard_logger, 0)
        return

    # Typically, we use MVTec or VisA as the validation set. The best model from this validation
    # process is then used for zero-shot anomaly detection on novel categories.
    best_f1 = -1e1

    for epoch in range(epochs):
        loss = model.train_epoch(train_dataloader)

        # Logs
        if (epoch + 1) % args.print_freq == 0:
            stats = ', '.join('{}:{:.4f}'.format(k, v) for k, v in model.last_stats.items())
            logger.info('epoch [{}/{}], loss:{:.4f}, {}'.format(epoch + 1, epochs, loss, stats))
            tensorboard_logger.add_scalar('loss', loss, epoch)
            for k, v in model.last_stats.items():
                tensorboard_logger.add_scalar(k, v, epoch)

        # Validation
        if (epoch + 1) % args.valid_freq == 0 or (epoch == epochs - 1):
            if epoch == epochs - 1:
                save_fig_flag = save_fig
            else:
                save_fig_flag = False

            logger.info('=============================Testing ====================================')
            metric_dict = model.evaluation(
                test_dataloader,
                test_data_cls_names,
                save_fig_flag,
                image_dir,
            )

            log_metrics(
                metric_dict,
                logger,
                tensorboard_logger,
                epoch
            )

            f1_px = metric_dict['Average']['f1_px']

            # Save best
            if f1_px > best_f1:
                for k in metric_dict.keys():
                    write2csv(metric_dict[k], test_data_cls_names, k, csv_path)

                ckp_path_best = ckp_path + '_best.pth'
                model.save(ckp_path_best)
                best_f1 = f1_px



def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")

if __name__ == '__main__':
    parser = argparse.ArgumentParser("AdaCLIP", add_help=True)

    # Paths and configurations
    parser.add_argument("--training_data", type=str, default=["mvtec", "colondb"], nargs='+',
                        help="Datasets for training (default: ['mvtec', 'colondb'])")
    parser.add_argument("--testing_data", type=str, default="visa", help="Dataset for testing (default: 'visa')")

    parser.add_argument("--save_path", type=str, default='./workspaces',
                        help="Directory to save results (default: './workspaces')")

    parser.add_argument("--model", type=str, default="ViT-L-14-336",
                        choices=["ViT-B-16", "ViT-B-32", "ViT-L-14", "ViT-L-14-336"],
                        help="The CLIP model to be used (default: 'ViT-L-14-336')")

    parser.add_argument("--save_fig", type=str2bool, default=False,
                        help="Save figures for visualizations (default: False)")
    parser.add_argument("--ckt_path", type=str, default='', help="Path to the pre-trained model (default: '')")

    # Hyper-parameters
    parser.add_argument("--description", type=str, default="",
                        help="Free-text description of this run, written to the log (default: '')")
    parser.add_argument("--exp_indx", type=int, default=0, help="Index of the experiment (default: 0)")
    parser.add_argument("--epoch", type=int, default=5, help="Number of epochs (default: 5)")
    parser.add_argument("--learning_rate", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--batch_size", type=int, default=48, help="Batch size (default: 1)")
    parser.add_argument("--test_batch_size", type=int, default=48, help="Batch size (default: 1)")

    parser.add_argument("--image_size", type=int, default=518, help="Size of the input images (default: 518)")
    parser.add_argument("--print_freq", type=int, default=1, help="Frequency of print statements (default: 1)")
    parser.add_argument("--valid_freq", type=int, default=1, help="Frequency of validation (default: 1)")

    # Prompting parameters
    parser.add_argument("--prompting_depth", type=int, default=4, help="Depth of prompting (default: 4)")
    parser.add_argument("--prompting_length", type=int, default=2, help="Length of prompting (default: 5)")
    parser.add_argument("--prompting_type", type=str, default='SD', choices=['', 'S', 'D', 'SD'],
                        help="Type of prompting. 'S' for Static, 'D' for Dynamic, 'SD' for both (default: 'SD')")
    parser.add_argument("--prompting_branch", type=str, default='VL', choices=['', 'V', 'L', 'VL'],
                        help="Branch of prompting. 'V' for Visual, 'L' for Language, 'VL' for both (default: 'VL')")

    parser.add_argument("--use_hsf", type=str2bool, default=True,
                        help="Use HSF for aggregation. If False, original class embedding is used (default: True)")
    parser.add_argument("--k_clusters", type=int, default=20, help="Number of clusters (default: 20)")

    # Stage selection
    parser.add_argument("--stage", type=str, default='all', choices=['all', '1', 'prompt', '2'],
                        help="'1': only train MLP a + centroids, 'prompt': only train the evidence prompt, "
                             "'2': only train AdaCLIP with an existing --prior_ckpt (and --evidence_ckpt if set), "
                             "'all': everything (default: 'all')")

    # Stage 1: MLP a (prior) trên feature đã cache của frozen image encoder
    parser.add_argument("--prior_epoch", type=int, default=5)
    parser.add_argument("--prior_learning_rate", type=float, default=1e-3)
    parser.add_argument("--prior_weight_decay", type=float, default=0.01)
    parser.add_argument("--prior_batch_size", type=int, default=256, help="Batch size on cached features")
    parser.add_argument("--prior_print_freq", type=int, default=5)
    parser.add_argument("--prior_hidden_dim", type=int, default=512)
    parser.add_argument("--prior_dropout", type=float, default=0.1)
    parser.add_argument("--prior_residual", type=str2bool, default=True,
                        help="MLP a output = x + mlp(x), keeps centroids close to the CLIP feature space")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Gamma of the stage-1 focal loss; 0 = class-weighted BCE (default: 2.0)")
    parser.add_argument("--supcon_weight", type=float, default=1.0)
    parser.add_argument("--supcon_temperature", type=float, default=0.1)
    parser.add_argument("--feat_batch_size", type=int, default=16, help="Batch size for the frozen encoder")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_cache", action='store_true', help="Re-extract features even if a cache exists")

    # Stage 1: mức patch (cho nhánh segmentation ở stage 2)
    parser.add_argument("--patch_level", type=str2bool, default=True,
                        help="Also learn patch-level MLP a + patch centroids for every output layer")
    parser.add_argument("--patches_per_image", type=int, default=32,
                        help="Patches sampled per image (half abnormal, half normal)")
    parser.add_argument("--patch_epoch", type=int, default=5)
    parser.add_argument("--patch_batch_size", type=int, default=1024)

    # Stage 2: centroid loss
    parser.add_argument("--prior_ckpt", type=str, default='',
                        help="MLP a + centroids: written by stage 1, read by stage 2 "
                             "(default: <save_path>/models/prior-<training_data>-<model>.pth)")
    parser.add_argument("--centroid_loss_weight", type=float, default=1.0,
                        help="Weight of the prompt-centroid loss (default: 1.0)")
    parser.add_argument("--centroid_temperature", type=float, default=0.07,
                        help="Temperature of the prompt-centroid loss (default: 0.07)")
    parser.add_argument("--detach_centroid", type=str2bool, default=False,
                        help="Stop gradient through the centroid prompts ~p_i (default: False)")

    # Stage 2: state prompt (câu normal / abnormal nhận prompt riêng lấy từ centroid)
    parser.add_argument("--state_prompt", type=str2bool, default=True,
                        help="Give the normal / abnormal sentences centroid-specific prompts (default: True)")
    parser.add_argument("--state_prompt_scale", type=float, default=1.0,
                        help="Scale of the centroid offset added to the prompts (default: 1.0)")

    # Stage 2: centroid mức patch cho nhánh segmentation
    parser.add_argument("--patch_loss_weight", type=float, default=1.0,
                        help="Weight of the patch-centroid loss on the seg branch (default: 1.0)")
    parser.add_argument("--patch_temperature", type=float, default=0.07,
                        help="Temperature of the patch-centroid logits (default: 0.07)")
    parser.add_argument("--proto_map_weight", type=float, default=0.5,
                        help="Weight of the patch-centroid map in the test-time anomaly map (default: 0.5)")
    parser.add_argument("--patch_abnormal_ratio", type=float, default=0.25,
                        help="A patch is abnormal if more than this fraction of its pixels is anomalous "
                             "(default: 0.25)")
    parser.add_argument("--eval_only", type=str2bool, default=False,
                        help="Load --ckt_path and only evaluate on the testing data (default: False)")

    # Stage 2 - B1: loss nhất quán với CLIP gốc (0 = tắt)
    parser.add_argument("--text_reg_weight", type=float, default=1.0,
                        help="Weight of 1 - cos(prompted text feature, frozen CLIP text feature) (default: 0)")
    parser.add_argument("--image_reg_weight", type=float, default=0.0,
                        help="Weight of 1 - cos(prompted image feature, frozen CLIP CLS feature) (default: 0)")
    # Stage 2 - L_ce^r (MMRL): output của visual prompt ở block cuối phân loại bằng text feature có prompt
    parser.add_argument("--rep_loss_weight", type=float, default=0.0,
                        help="Weight of L_ce^r: focal loss of softmax(100 * f_r . w), f_r = proj(mean(ln_post(R^v_L))); "
                             "MMRL alpha=0.7 -> 0.43 relative to cls_loss (default: 0 = off)")

    # Stage 2 - B2: augmentation khi train (hình học trên ảnh + mask, quang học chỉ trên ảnh)
    parser.add_argument("--train_aug", type=str2bool, default=True,
                        help="Enable train-time augmentation in stage 2 (default: False)")
    parser.add_argument("--aug_hflip", type=float, default=0.5)
    parser.add_argument("--aug_vflip", type=float, default=0.5)
    parser.add_argument("--aug_rot90", type=float, default=0.5)
    parser.add_argument("--aug_jitter", type=float, default=0.8)
    parser.add_argument("--aug_gray", type=float, default=0.1)
    parser.add_argument("--aug_blur", type=float, default=0.2)
    parser.add_argument("--aug_saturation", type=float, default=0.0)
    parser.add_argument("--aug_hue", type=float, default=0.0)
    parser.add_argument("--aug_p", type=float, default=1.0,
                        help="Probability that a training sample is augmented (default: 1.0)")
    parser.add_argument("--aug_image_losses", type=str2bool, default=True,
                        help="If False, augmented samples only contribute to the pixel-level losses; "
                             "image-level losses (cls, centroid, B1) use clean samples only (default: True)")
    parser.add_argument("--patch_fuse", type=str2bool, default=True,
                        help="False: bỏ patch_token_layer + fuse, điểm ảnh chỉ từ CLS. Lúc test phải dùng cùng giá trị")

    # A1 cross-fitting trên các lớp của dữ liệu train (xem tools/crossfit_visa.sh)
    parser.add_argument("--exclude_classes", type=str, nargs='+', default=None,
                        help="Bỏ các lớp này khỏi dữ liệu train ở cả stage 1 và stage 2")
    parser.add_argument("--test_include_classes", type=str, nargs='+', default=None,
                        help="Chỉ đánh giá trên các lớp này của --testing_data")

    add_fusion_arguments(parser, str2bool)
    add_evidence_arguments(parser, training=True)
    add_anomaly_arguments(parser, str2bool)
    args = parser.parse_args()

    import method.fushion as fushion
    fushion.CLEAN_CLASS_NAMES = args.clean_class_names

    # Train: một file log chung cho cả hai stage. Chỉ test (--eval_only): file riêng trong logs/testing/
    log_dir = os.path.join(args.save_path, 'logs')
    log_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.eval_only:
        log_dir = os.path.join(log_dir, 'testing')
        log_name = f'{args.testing_data}_{log_name}'
    os.makedirs(log_dir, exist_ok=True)
    args.log_path = os.path.join(log_dir, f'{log_name}.txt')

    if not args.prior_ckpt:
        args.prior_ckpt = os.path.join(args.save_path, 'models',
                                       f'prior-{"-".join(args.training_data)}-{args.model}.pth')

    if args.stage in ('all', '1') and not args.eval_only:
        train_prior(args)

    if args.stage == 'prompt' and not args.evidence_ckpt:
        parser.error('--stage prompt cần --evidence_ckpt <file để ghi prompt>')
    if args.evidence_ckpt and args.stage in ('all', '1', 'prompt') and not args.eval_only:
        setup_seed(111)
        train_evidence_prompt(args)

    if args.stage in ('all', '2'):
        # Mỗi stage bắt đầu từ cùng một trạng thái ngẫu nhiên như khi chạy thành hai tiến trình riêng.
        setup_seed(111)
        train(args)
