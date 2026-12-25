import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp

class FocalLoss(nn.Module):
    """
    copy from: https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
        Focal_Loss= -1*alpha*(1-pt)*log(pt)
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=0, smooth=1e-5, size_average=True):
        super(FocalLoss, self).__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError('smooth value should be in [0,1]')

    def forward(self, logit, target):
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)
        alpha = self.alpha

        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha

        else:
            raise TypeError('Not support alpha type')

        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()

        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)

        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        gamma = self.gamma

        alpha = alpha[idx]
        alpha = torch.squeeze(alpha)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        if self.size_average:
            loss = loss.mean()
        return loss


class BinaryDiceLoss(nn.Module):
    def __init__(self):
        super(BinaryDiceLoss, self).__init__()

    def forward(self, input, targets):
        # 获取每个批次的大小 N
        N = targets.size()[0]
        # 平滑变量
        smooth = 1
        # 将宽高 reshape 到同一纬度
        input_flat = input.view(N, -1)
        targets_flat = targets.view(N, -1)

        # 计算交集
        intersection = input_flat * targets_flat
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (input_flat.sum(1) + targets_flat.sum(1) + smooth)
        # 计算一个批次中平均每张图的损失
        loss = 1 - N_dice_eff.sum() / N
        return loss


# ----------------------------------------------------------------------------------------------
# Loss cho huấn luyện 2 stage
# ----------------------------------------------------------------------------------------------
class BinaryFocalLossWithLogits(nn.Module):
    """Focal loss nhị phân trên logit (Lin et al., 2017), dùng thay BCE ở stage 1.

    FL = -w_t * (1 - p_t)^gamma * log(p_t), w_t = pos_weight cho nhãn 1, 1 cho nhãn 0
    (cùng cách cân bằng lớp với BCEWithLogitsLoss(pos_weight)). (1 - p_t)^gamma giảm trọng số
    các mẫu đã phân loại dễ. gamma = 0 cho đúng BCEWithLogitsLoss(pos_weight).
    """

    def __init__(self, pos_weight=1.0, gamma=2.0):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma

    def forward(self, logit, target):
        target = target.float()
        ce = F.binary_cross_entropy_with_logits(logit, target, reduction='none')
        p_t = torch.exp(-ce)
        w_t = self.pos_weight * target + (1 - target)
        return (w_t * (1 - p_t) ** self.gamma * ce).mean()


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020), bản single-view.

    Với mỗi anchor, positive là mọi sample cùng nhãn trong batch, negative là các
    sample khác nhãn.
    """

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        z = F.normalize(features, dim=-1)
        sim = z @ z.t() / self.temperature

        self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(self_mask, float('-inf'))
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        pos_mask = (labels[:, None] == labels[None, :]) & ~self_mask
        n_pos = pos_mask.sum(dim=1)
        loss = -log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1) / n_pos.clamp(min=1)

        valid = n_pos > 0
        if not valid.any():
            return features.sum() * 0.0
        return loss[valid].mean()


def prompt_centroid_loss(prompt_generator, image_features, centroids, labels,
                         temperature=0.07, detach_centroid=False):
    """Loss kéo / đẩy prompt theo centroid, tính trên từng MLP b_i.

    prompt_generator: PromptGenerator hiện có (generators[i] chính là MLP b_i).
    image_features:   (B, D) feature frozen CLS, đúng input đang dùng để sinh p_i.
    centroids:        (2, D), hàng 0 = normal centroid, hàng 1 = abnormal centroid.
    labels:           (B,) 0 = normal, 1 = abnormal.

    Với mỗi i: p_i = b_i(image), ~p_i = b_i(centroid). Loss là cross-entropy trên
    [cos(p_i, ~p_i normal), cos(p_i, ~p_i abnormal)] / temperature, tức là kéo về
    centroid cùng nhãn và đẩy ra centroid khác nhãn trong cùng một số hạng.

    Trả về (loss, acc), acc = tỉ lệ prompt nằm gần centroid đúng nhãn hơn.
    """
    labels = labels.long()
    losses, accs = [], []
    for generator in prompt_generator.generators:
        prompt = F.normalize(generator(image_features), dim=-1)      # (B, L * C)
        centroid_prompt = generator(centroids)                       # (2, L * C)
        if detach_centroid:
            centroid_prompt = centroid_prompt.detach()
        centroid_prompt = F.normalize(centroid_prompt, dim=-1)

        logits = prompt @ centroid_prompt.t() / temperature          # (B, 2)
        losses.append(F.cross_entropy(logits, labels))
        accs.append((logits.argmax(dim=1) == labels).float().mean())

    return torch.stack(losses).mean(), torch.stack(accs).mean().detach()


def patch_centroid_loss(logits, patch_labels):
    """Kéo patch về centroid cùng nhãn, đẩy ra centroid khác nhãn (cross-entropy cân bằng 2 lớp).

    Trả về (loss, acc); acc là balanced accuracy của việc gán patch vào centroid gần hơn.
    """
    labels = patch_labels.flatten()
    losses, accs = [], []
    for layer_logits in logits:
        layer_logits = layer_logits.flatten(0, 1)
        ce = F.cross_entropy(layer_logits, labels.clamp(min=0), reduction='none')
        correct = (layer_logits.argmax(dim=1) == labels).float()
        per_class_loss, per_class_acc = [], []
        for c in (0, 1):
            m = labels == c
            if m.any():
                per_class_loss.append(ce[m].mean())
                per_class_acc.append(correct[m].mean())
        losses.append(torch.stack(per_class_loss).mean())
        accs.append(torch.stack(per_class_acc).mean())
    return torch.stack(losses).mean(), torch.stack(accs).mean().detach()


def feature_consistency_loss(prompted, frozen, dim=-1):
    """B1 (kiểu KgCoOp / PromptSRC): giữ đặc trưng có prompt gần với đặc trưng của CLIP gốc.

    Trả về 1 - cos(prompted, frozen), lấy trung bình trên mọi phần tử còn lại.
    `frozen` không nhận gradient. Ví dụ:
        text:  (B, D, 2) prompted vs frozen, dim=1  (cos riêng cho câu normal và câu abnormal)
        image: (B, D)    prompted vs frozen, dim=-1
    """
    prompted = F.normalize(prompted.float(), dim=dim, eps=1e-6)
    frozen = F.normalize(frozen.detach().float(), dim=dim, eps=1e-6)
    return (1.0 - (prompted * frozen).sum(dim=dim)).mean()
