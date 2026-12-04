from collections import defaultdict

import numpy as np
import torch

from loss import prompt_centroid_loss, patch_centroid_loss
from .prior import (StatePromptGenerator, make_state_text_encoder,
                    patch_labels_from_mask, patch_prototype_logits, patch_prototype_map)
from .trainer import AdaCLIP_Trainer


class TwoStageTrainer(AdaCLIP_Trainer):
    """Trainer stage 2. Giữ nguyên logic của AdaCLIP_Trainer và thêm 3 thứ lấy từ stage 1:

    1. Centroid loss mức ảnh: kéo prompt p_i về ~p_i cùng nhãn, đẩy ra ~p_i khác nhãn.
    2. State prompt (mục 2): câu normal / abnormal nhận prompt riêng lấy từ centroid, nên centroid
       tác động trực tiếp lên anomaly score.
    3. Centroid mức patch (mục 3): loss kéo / đẩy trên output của seg_patch_token_layer, và lúc
       test trộn bản đồ patch-vs-centroid vào bản đồ anomaly.

    Mọi thứ được gắn vào Baseline bằng cách thay module / forward hook, không sửa code cũ.
    Checkpoint lưu thêm các centroid (khoá `prior_*`); phải load bằng TwoStageTrainer
    (train.py --stage 2 --eval_only True) thì state prompt và bản đồ prototype mới được áp dụng.
    """

    def __init__(self, *args, prior_ckpt,
                 centroid_loss_weight=1.0, centroid_temperature=0.07, detach_centroid=False,
                 state_prompt=True, state_prompt_scale=1.0,
                 patch_loss_weight=1.0, patch_temperature=0.07, proto_map_weight=0.5,
                 patch_abnormal_ratio=0.25, **kwargs):
        super().__init__(*args, **kwargs)

        if not self.clip_model.enable_text_prompt:
            raise ValueError("Centroid loss cần text prompt: prompting_branch phải chứa 'L'.")

        prior = torch.load(prior_ckpt, map_location='cpu')

        # ---- mức ảnh ----
        centroids = torch.stack([prior['centroid_normal'], prior['centroid_abnormal']]).float()
        text_prompter = self.clip_model.text_prompter
        cond_dim = text_prompter.prompt_generator.generators[0][1].in_features
        if centroids.shape[1] != cond_dim:
            raise ValueError(f'Centroid có {centroids.shape[1]} chiều, MLP b_i nhận {cond_dim} chiều.')
        self.register_buffer('prior_centroids', centroids)

        self.centroid_loss_weight = centroid_loss_weight
        self.centroid_temperature = centroid_temperature
        self.detach_centroid = detach_centroid

        if state_prompt:
            generator = StatePromptGenerator(text_prompter.prompt_generator,
                                             lambda: self.prior_centroids, scale=state_prompt_scale)
            text_prompter.prompt_generator = generator
            self.clip_model.text_encoder = make_state_text_encoder(self.clip_model.text_encoder, generator)

        # ---- mức patch ----
        self.patch_loss_weight = patch_loss_weight
        self.patch_temperature = patch_temperature
        self.proto_map_weight = proto_map_weight
        self.patch_abnormal_ratio = patch_abnormal_ratio
        self.use_patch = patch_loss_weight > 0 or proto_map_weight > 0
        if self.use_patch:
            if 'patch_centroids' not in prior:
                raise ValueError(f'{prior_ckpt} không có centroid mức patch, hãy chạy lại train.py --stage 1.')
            if list(prior['patch_layers']) != list(self.feat_list):
                raise ValueError(f"Centroid patch của các tầng {prior['patch_layers']}, "
                                 f"mô hình dùng các tầng {self.feat_list}.")
            self.register_buffer('prior_patch_centroids', prior['patch_centroids'].float())

        # Hook lấy lại các tensor trung gian của Baseline.extract_feat (không tốn thêm forward):
        #   visual(...)                -> frozen_cls, input của các MLP b_i
        #   seg_patch_token_layer(...) -> seg_raw, output nhánh seg trước khi chuẩn hoá
        self._captured = {}
        self._centroid_pass = False
        self.clip_model.visual.register_forward_hook(self._capture_frozen_cls)
        if self.use_patch:
            self.clip_model.seg_patch_token_layer.register_forward_hook(self._capture_seg_raw)
            self.clip_model.register_forward_hook(self._blend_prototype_map)

        self._stats = defaultdict(list)
        self.last_stats = {}

    # ------------------------------------------------------------------ hooks
    def _capture_frozen_cls(self, module, inputs, output):
        self._captured['frozen_cls'] = output[0]

    def _capture_seg_raw(self, module, inputs, output):
        if not self._centroid_pass:
            self._captured['seg_raw'] = output

    def _patch_logits(self, seg_raw):
        self._centroid_pass = True
        try:
            return patch_prototype_logits(
                self.clip_model.seg_patch_token_layer, seg_raw, self.prior_patch_centroids,
                temperature=self.patch_temperature, detach_centroid=self.detach_centroid)
        finally:
            self._centroid_pass = False

    def _blend_prototype_map(self, module, inputs, output):
        """Lúc test (aggregation=True): trộn bản đồ patch-vs-centroid vào bản đồ anomaly."""
        if self.proto_map_weight <= 0 or len(output) != 2:
            return None
        anomaly_map, anomaly_score = output
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            proto_map = patch_prototype_map(self._patch_logits(self._captured.pop('seg_raw')), self.image_size)
            w = self.proto_map_weight
            anomaly_map = (1 - w) * anomaly_map.float() + w * proto_map
        return anomaly_map, anomaly_score

    # ------------------------------------------------------------------ save
    def save(self, path):
        super().save(path)
        self.save_dict.update({k: v for k, v in self.state_dict().items() if k.startswith('prior_')})
        torch.save(self.save_dict, path)

    # ------------------------------------------------------------------ train
    def train_one_batch(self, items):
        image = items['img'].to(self.device)
        cls_name = items['cls_name']

        # pixel level
        seg_maps, aux_maps, anomaly_score = self.clip_model(image, cls_name, aggregation=False)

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
        seg_loss = seg_l(seg_maps)
        loss += seg_loss

        stats = {'cls_loss': classification_loss, 'seg_loss': seg_loss}
        with torch.amp.autocast('cuda', enabled=False):
            # centroid loss mức ảnh: kéo p_i về ~p_i cùng nhãn, đẩy ra ~p_i khác nhãn
            frozen_cls = self._captured.pop('frozen_cls').detach().float()
            if self.centroid_loss_weight > 0:
                centroid_loss, centroid_acc = prompt_centroid_loss(
                    self.clip_model.text_prompter.prompt_generator,
                    frozen_cls,
                    self.prior_centroids,
                    is_anomaly,
                    temperature=self.centroid_temperature,
                    detach_centroid=self.detach_centroid,
                )
                loss += self.centroid_loss_weight * centroid_loss
                stats.update(centroid_loss=centroid_loss, centroid_acc=centroid_acc)

            # centroid loss mức patch: kéo output seg của patch về centroid patch cùng nhãn
            if self.patch_loss_weight > 0:
                seg_raw = self._captured.pop('seg_raw')
                grid = int(seg_raw[0].shape[1] ** 0.5)
                patch_labels = patch_labels_from_mask(gt, grid, self.patch_abnormal_ratio)
                patch_loss, patch_acc = patch_centroid_loss(self._patch_logits(seg_raw), patch_labels)
                loss += self.patch_loss_weight * patch_loss
                stats.update(patch_loss=patch_loss, patch_acc=patch_acc)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        for k, v in stats.items():
            self._stats[k].append(v.item())

        return loss

    def train_epoch(self, loader):
        self._stats = defaultdict(list)
        loss = super().train_epoch(loader)
        self.last_stats = {k: float(np.mean(v)) for k, v in self._stats.items()}
        return loss
