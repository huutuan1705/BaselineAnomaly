import csv
from datetime import datetime
from pathlib import Path

import cv2
import torchvision.transforms as transforms
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from loss import FocalLoss, BinaryDiceLoss
from tools import visualization, calculate_metric, calculate_average_metric
from .adaclip import *
from .custom_clip import create_model_and_transforms


class AdaCLIP_Trainer(nn.Module):
    def __init__(
            self,
            # clip-related
            backbone, feat_list, input_dim, output_dim,

            # learning-related
            learning_rate, device, image_size,

            # model settings
            prompting_depth=3, prompting_length=2,
            prompting_branch='VL', prompting_type='SD',
            use_hsf=True, k_clusters=20,
            anomaly_config=None,
    ):

        super(AdaCLIP_Trainer, self).__init__()

        self.device = device
        self.feat_list = feat_list
        self.image_size = image_size
        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type

        self.loss_focal = FocalLoss()
        self.loss_dice = BinaryDiceLoss()

        ########### different model choices
        freeze_clip, _, self.preprocess = create_model_and_transforms(backbone, image_size,
                                                                      pretrained='openai')
        freeze_clip  = freeze_clip.to(device)
        freeze_clip.eval()

        self.clip_model = Baseline(freeze_clip=freeze_clip,
                                  text_channel=output_dim,
                                  visual_channel=input_dim,
                                 prompting_length=prompting_length,
                                  prompting_depth=prompting_depth,
                                  prompting_branch=prompting_branch,
                                  prompting_type=prompting_type,
                                  use_hsf=use_hsf,
                                  k_clusters=k_clusters,
                                  output_layers=feat_list,
                                  device=device,
                                  image_size=image_size).to(device)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor()
        ])

        self.preprocess.transforms[0] = transforms.Resize(size=(image_size, image_size),
                                                          interpolation=transforms.InterpolationMode.BICUBIC,
                                                          max_size=None)

        self.preprocess.transforms[1] = transforms.CenterCrop(size=(image_size, image_size))

        # update parameters
        self.learnable_paramter_list = [
            'text_prompter',
            'visual_prompter',
            'patch_token_layer',
            'seg_patch_token_layer',
            'cls_token_layer',
            'image_mapping',
            'fuse',
        ]

        self.params_to_update = []
        for name, param in self.clip_model.named_parameters():
            should_update = any(update_name in name for update_name in self.learnable_paramter_list)
            param.requires_grad_(should_update)
            if should_update:
                self.params_to_update.append(param)

        # build the optimizer
        # seg_ids = {id(p) for n, p in self.clip_model.named_parameters() if 'seg_patch_token_layer' in n}
        self.optimizer = torch.optim.AdamW(
            self.params_to_update,
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )

    def save(self, path):
        self.save_dict = {}
        for param, value in self.state_dict().items():
            for update_name in self.learnable_paramter_list:
                if update_name in param:
                    # print(f'{param}: {update_name}')
                    self.save_dict[param] = value
                    break

        torch.save(self.save_dict, path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device), strict=False)

    def train_one_batch(self, items):
        image = items['img'].to(self.device)
        cls_name = items['cls_name']

        # pixel level
        seg_maps, aux_maps, anomaly_score = self.clip_model(image, cls_name, aggregation=False)

        # if not isinstance(anomaly_map, list):
        #     anomaly_map = [anomaly_map]

        # losses
        gt = items['img_mask'].to(self.device)
        gt = gt.squeeze(1)

        gt[gt > 0.5] = 1
        gt[gt <= 0.5] = 0

        is_anomaly = items['anomaly'].to(self.device)
        is_anomaly[is_anomaly > 0.5] = 1
        is_anomaly[is_anomaly <= 0.5] = 0
        loss = 0

        # classification loss
        classification_loss = self.loss_focal(anomaly_score, is_anomaly.unsqueeze(1))
        loss += classification_loss

        # seg loss
        seg_l = lambda maps: sum(self.loss_focal(am, gt) + self.loss_dice(am[:, 1], gt)
                         + self.loss_dice(am[:, 0], 1 - gt) for am in maps)
        loss += seg_l(seg_maps) #+ seg_l(aux_maps)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def train_epoch(self, loader):
        self.clip_model.train()
        self.clip_model.freeze_clip.eval()
        loss_list = []
        for _, items in enumerate(tqdm(loader)):
            loss = self.train_one_batch(items)
            loss_list.append(loss.item())

        return np.mean(loss_list)

    # Trộn điểm mức ảnh với thống kê của anomaly map (chỉ đổi điểm ảnh, map giữ nguyên).
    #   score_fusion = 'none': điểm ảnh = điểm CLS (hành vi cũ)
    #   score_fusion = 'mean': điểm ảnh = alpha * CLS + (1 - alpha) * stat(map)
    #   fusion_stat  = 'max' hoặc 'topk' (trung bình topk_ratio pixel cao nhất của map đã làm mượt)
    score_fusion = 'none'
    fusion_alpha = 0.5
    fusion_stat = 'topk'
    topk_ratio = 0.01
    dump_scores = ''  # đường dẫn .npz để lưu điểm CLS + thống kê map, dùng cho tools/score_fusion_sweep.py
    SWEEP_TOPK = (0.0005, 0.001, 0.005, 0.01, 0.02, 0.05)  # các topk_ratio lưu vào .npz để quét

    # A1 (method/image_scoring.py). Mặc định tắt -> evaluation() đi đường cũ.
    fusion_model = None      # LearnedFusion (score_fusion = 'learned')
    dump_features = ''       # đường dẫn .npz lưu đặc trưng mức ảnh
    map_sigma = 4.0

    def uses_image_evidence(self):
        return self.score_fusion == 'learned' or bool(self.dump_features)

    @staticmethod
    def map_stats(anomaly_map, topk_ratio):
        flat = anomaly_map.ravel()
        k = max(1, int(round(flat.size * topk_ratio)))
        return float(flat.max()), float(np.partition(flat, -k)[-k:].mean())

    def fuse_score(self, cls_score, map_max, map_topk):
        if self.score_fusion == 'none':
            return cls_score
        stat = map_max if self.fusion_stat == 'max' else map_topk
        a = self.fusion_alpha
        return a * cls_score + (1 - a) * stat

    @torch.no_grad()
    def evaluation(self, dataloader, obj_list, save_fig, save_fig_dir=None):
        if self.uses_image_evidence():
            from .image_scoring import evaluate_with_evidence
            return evaluate_with_evidence(self, dataloader, obj_list, save_fig, save_fig_dir)

        self.clip_model.eval()
        # self.clip_model.dropout.train()  # enable dropout for evaluation

        results = {}
        results['cls_names'] = []
        results['imgs_gts'] = []
        results['anomaly_scores'] = []
        results['imgs_masks'] = []
        results['anomaly_maps'] = []
        results['imgs'] = []
        results['names'] = []
        results['cls_scores'] = []
        results['map_max'] = []
        results['map_topk'] = []
        results['map_topk_multi'] = []
        score_rows = []
        run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

        with torch.no_grad(), torch.cuda.amp.autocast():
            image_indx = 0
            for indx, items in enumerate(tqdm(dataloader)):
                if save_fig:
                    path = items['img_path']
                    for _path in path:
                        vis_image = cv2.resize(cv2.imread(_path), (self.image_size, self.image_size))
                        results['imgs'].append(vis_image)
                    cls_name = items['cls_name']
                    for _cls_name in cls_name:
                        image_indx += 1
                        results['names'].append('{:}-{:03d}'.format(_cls_name, image_indx))

                image = items['img'].to(self.device)
                cls_name = items['cls_name']
                results['cls_names'].extend(cls_name)
                gt_mask = items['img_mask']
                gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

                for _gt_mask in gt_mask:
                    results['imgs_masks'].append(_gt_mask.squeeze(0).numpy().astype(np.uint8))  # px

                # pixel level
                anomaly_map, anomaly_score = self.clip_model(image, cls_name, aggregation=True)

                anomaly_map = anomaly_map.cpu().numpy()
                anomaly_score = anomaly_score.cpu().numpy()

                for _anomaly_map, _anomaly_score in zip(anomaly_map, anomaly_score):
                    _anomaly_map = gaussian_filter(_anomaly_map, sigma=4)
                    results['anomaly_maps'].append(_anomaly_map)
                    _max, _topk = self.map_stats(_anomaly_map, self.topk_ratio)
                    results['cls_scores'].append(float(_anomaly_score))
                    results['map_max'].append(_max)
                    results['map_topk'].append(_topk)
                    results['anomaly_scores'].append(self.fuse_score(float(_anomaly_score), _max, _topk))
                    if self.dump_scores:
                        desc = np.sort(_anomaly_map.ravel())[::-1]
                        results['map_topk_multi'].append(
                            [desc[:max(1, int(round(desc.size * r)))].mean() for r in self.SWEEP_TOPK])

                is_anomaly = np.array(items['anomaly'])
                for _is_anomaly in is_anomaly:
                    results['imgs_gts'].append(_is_anomaly)

        if self.dump_scores:
            Path(self.dump_scores).parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.dump_scores,
                     cls_names=np.array(results['cls_names']),
                     gts=np.array(results['imgs_gts'], dtype=np.int64),
                     cls_scores=np.array(results['cls_scores']),
                     map_max=np.array(results['map_max']),
                     map_topk_multi=np.array(results['map_topk_multi']),
                     sweep_topk=np.array(self.SWEEP_TOPK))

        # visualization
        if save_fig:
            print('saving fig.....')
            visualization.plot_sample_cv2(
                results['names'],
                results['imgs'],
                {'AdaCLIP': results['anomaly_maps']},
                results['imgs_masks'],
                save_fig_dir
            )

        metric_dict = dict()
        for obj in obj_list:
            metric_dict[obj] = dict()

        for obj in obj_list:
            metric = calculate_metric(results, obj)
            obj_full_name = f'{obj}'
            metric_dict[obj_full_name] = metric

        metric_dict['Average'] = calculate_average_metric(metric_dict)

        return metric_dict