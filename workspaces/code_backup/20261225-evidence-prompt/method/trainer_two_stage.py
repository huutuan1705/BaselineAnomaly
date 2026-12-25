from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from loss import prompt_centroid_loss, patch_centroid_loss, feature_consistency_loss
from .evidence_prompt import BlockInputRecorder, EvidencePrompt, frozen_evidence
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
                 patch_abnormal_ratio=0.25,
                 text_reg_weight=0.0, image_reg_weight=0.0, rep_loss_weight=0.0,
                 aug_image_losses=True, patch_fuse=True,
                 evidence_ckpt='', evidence_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)

        # patch_fuse=False: điểm ảnh chỉ từ CLS. Hai module vẫn được tạo trong Baseline (giữ nguyên RNG lúc
        # khởi tạo và thứ tự shuffle) rồi mới gỡ; tham số cũ còn trong optimizer nhưng không có gradient.
        self.patch_fuse = patch_fuse
        if not patch_fuse:
            self.clip_model.patch_fuse = False
            self.clip_model.patch_token_layer = None
            self.clip_model.fuse = None

        # False: mẫu đã augment chỉ đóng góp vào loss mức pixel (seg + patch centroid); các loss mức ảnh
        # (cls, centroid, B1) chỉ tính trên mẫu sạch. Nhánh ảnh không học bất biến với lật / màu, và
        # không bị lệch phân phối so với centroid của stage 1 (tính trên feature sạch).
        self.aug_image_losses = aug_image_losses

        # B1: loss nhất quán giữa đặc trưng có prompt và đặc trưng CLIP gốc (0 = tắt)
        self.text_reg_weight = text_reg_weight
        self.image_reg_weight = image_reg_weight

        # L_ce^r (MMRL): CE giữa f_r (output visual prompt ở block cuối) và text feature có prompt (0 = tắt)
        self.rep_loss_weight = rep_loss_weight
        if rep_loss_weight > 0 and not self.clip_model.enable_visual_prompt:
            raise ValueError("rep_loss_weight > 0 cần visual prompt: prompting_branch phải chứa 'V'.")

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

        # ---- prompt đọc bằng chứng đóng băng: chỉ đổi điểm ảnh lúc test, không tham gia loss của stage 2 ----
        self.evidence_prompt = None
        self.evidence_weight = evidence_weight
        if evidence_ckpt:
            self.evidence_prompt = EvidencePrompt.load(evidence_ckpt, self.clip_model.freeze_clip, self.device)
            self._recorder = BlockInputRecorder(self.clip_model.visual)
            self.clip_model.register_forward_hook(self._blend_evidence_score)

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

    def _blend_evidence_score(self, module, inputs, output):
        """Lúc test (aggregation=True): trộn điểm của prompt bằng chứng vào điểm CLS; map giữ nguyên."""
        if len(output) != 2:
            return None
        anomaly_map, anomaly_score = output
        g, u = frozen_evidence(self.clip_model.visual, self._recorder.inputs, self._captured['frozen_cls'])
        evidence = self.evidence_prompt.predict(inputs[1], g, u)
        w = self.evidence_weight
        return anomaly_map, (1 - w) * anomaly_score.float() + w * evidence

    # ------------------------------------------------------------------ save
    def save(self, path):
        super().save(path)
        self.save_dict.update({k: v for k, v in self.state_dict().items() if k.startswith('prior_')})
        if not self.patch_fuse:
            self.save_dict['meta_patch_fuse'] = False
        torch.save(self.save_dict, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        trained = state.pop('meta_patch_fuse', True)
        if trained != self.patch_fuse:
            # load_state_dict(strict=False) sẽ im lặng bỏ qua phần lệch, nên dừng ở đây
            raise ValueError(f'{path} được train với --patch_fuse {trained}, nhưng đang chạy với '
                             f'--patch_fuse {self.patch_fuse}.')
        self.load_state_dict(state, strict=False)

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

        # Mẫu dùng cho các loss mức ảnh
        keep = torch.ones_like(is_anomaly, dtype=torch.bool)
        if not self.aug_image_losses and 'augmented' in items:
            keep = ~torch.as_tensor(items['augmented'], dtype=torch.bool, device=self.device)
        has_clean = bool(keep.any())

        # classification loss
        classification_loss = (self.loss_focal(anomaly_score[keep], is_anomaly[keep].unsqueeze(1))
                               if has_clean else anomaly_score.sum() * 0.0)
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
            if self.centroid_loss_weight > 0 and has_clean:
                centroid_loss, centroid_acc = prompt_centroid_loss(
                    self.clip_model.text_prompter.prompt_generator,
                    frozen_cls[keep],
                    self.prior_centroids,
                    is_anomaly[keep],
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

            # B1: kéo text feature (prompted) về text feature CLIP gốc, và image feature (visual prompt)
            # về CLS của CLIP gốc. Text feature chỉ dùng cho điểm mức ảnh (nhánh seg dùng text frozen),
            # nên B1 chủ yếu tác động lên tính tổng quát mức ảnh.
            reg = self.clip_model.__dict__.pop('reg_cache', None)
            if reg is not None and self.text_reg_weight > 0 and has_clean:
                text_reg = feature_consistency_loss(reg['text'][keep], reg['frozen_text'][keep], dim=1)
                loss += self.text_reg_weight * text_reg
                stats.update(text_reg=text_reg)
            if reg is not None and self.image_reg_weight > 0 and has_clean:
                image_reg = feature_consistency_loss(reg['image'][keep], reg['frozen_image'][keep], dim=-1)
                loss += self.image_reg_weight * image_reg
                stats.update(image_reg=image_reg)

            # L_ce^r (MMRL): f_r phân loại normal / abnormal bằng text feature có prompt. w không detach:
            # gradient đi vào cả visual prompt lẫn text prompt generator. Chỉ dùng lúc train.
            if reg is not None and self.rep_loss_weight > 0 and has_clean:
                f_r = F.normalize(reg['rep'][keep].float(), dim=-1, eps=1e-6)       # (B, D)
                logits = 100.0 * torch.einsum('bd,bdk->bk', f_r, reg['text'][keep].float())  # (B, 2)
                rep_prob = torch.softmax(logits, dim=1)
                rep_loss = self.loss_focal(rep_prob, is_anomaly[keep].unsqueeze(1))
                loss += self.rep_loss_weight * rep_loss
                rep_acc = ((rep_prob[:, 1] > 0.5).float() == is_anomaly[keep].float()).float().mean()
                stats.update(rep_loss=rep_loss, rep_acc=rep_acc)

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
