"""
Các thành phần cho huấn luyện 2 stage (không phụ thuộc vào code train hiện tại).

Stage 1: PriorMLP ("MLP a") học trên feature của frozen image encoder; dùng cho cả feature CLS
         (mức ảnh) lẫn patch token.
Stage 2: - StatePromptGenerator: câu normal / abnormal nhận prompt riêng lấy từ centroid.
         - patch_prototype_logits / patch_prototype_map: centroid mức patch cho nhánh segmentation.
Các hàm loss (SupConLoss, prompt_centroid_loss, patch_centroid_loss) nằm trong loss.py.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .fushion import prompt_class_name


class PriorMLP(nn.Module):
    """MLP a: ánh xạ feature ảnh (frozen CLIP) sang không gian normal / abnormal.

    Output giữ nguyên số chiều với input để centroid có thể đưa thẳng vào các
    MLP b_i (PromptGenerator.generators) ở stage 2. Với residual=True, không gian
    của MLP a nằm gần không gian CLIP gốc, nên centroid không bị lệch phân phối
    quá xa so với input mà MLP b_i vẫn nhìn thấy khi train.
    """

    def __init__(self, dim=768, hidden_dim=512, dropout=0.1, residual=True):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.classifier = nn.Linear(dim, 1)

    def embed(self, x):
        z = self.net(x)
        return x + z if self.residual else z

    def forward(self, x):
        z = self.embed(x)
        logit = self.classifier(z).squeeze(-1)
        return z, logit


@torch.no_grad()
def compute_centroids(mlp_a, features, labels, batch_size=1024):
    """Trả về (centroid_normal, centroid_abnormal) trong không gian của MLP a."""
    mlp_a.eval()
    device = next(mlp_a.parameters()).device
    embeds = torch.cat([
        mlp_a.embed(features[i:i + batch_size].to(device)).cpu()
        for i in range(0, len(features), batch_size)
    ])
    return embeds[labels == 0].mean(dim=0), embeds[labels == 1].mean(dim=0)


# ----------------------------------------------------------------------------------------------
# Mục 2: prompt theo trạng thái, lấy từ centroid
# ----------------------------------------------------------------------------------------------
class StatePromptGenerator(nn.Module):
    """Thay cho PromptGenerator: câu normal và câu abnormal nhận prompt khác nhau.

    Với mỗi MLP b_i:  p_i = b_i(ảnh),  ~p_i^n = b_i(normal centroid),  ~p_i^a = b_i(abnormal centroid)
        câu normal   nhận  p_i - scale/2 * (~p_i^a - ~p_i^n)
        câu abnormal nhận  p_i + scale/2 * (~p_i^a - ~p_i^n)
    Tương đương: ~p_i của trạng thái đó + phần dư theo ảnh (p_i - trung bình hai ~p_i).
    scale = 0 cho lại đúng hành vi cũ.

    Dùng lại chính ModuleList `generators` của PromptGenerator gốc nên tên tham số trong
    state_dict (…prompt_generator.generators.*) không đổi.
    """

    def __init__(self, prompt_generator, get_centroids, scale=1.0):
        super().__init__()
        self.generators = prompt_generator.generators
        self.length = prompt_generator.length
        self.channel = prompt_generator.channel
        self.depth = prompt_generator.depth
        self.get_centroids = get_centroids      # callable -> (2, D): hàng 0 normal, hàng 1 abnormal
        self.scale = scale
        self.state = None                       # 0 = câu normal, 1 = câu abnormal (StateTextEncoder đặt)

    def forward(self, img_features):
        batch_size = img_features.shape[0]
        if self.state is None or self.scale == 0:
            inputs, sign = img_features, 0.0
        else:
            inputs = torch.cat([img_features, self.get_centroids().to(img_features.dtype)], dim=0)
            sign = self.scale * (0.5 if self.state == 1 else -0.5)

        prompts = []
        for generator in self.generators:
            out = generator(inputs)
            prompt = out[:batch_size]
            if sign != 0.0:
                prompt = prompt + sign * (out[batch_size + 1] - out[batch_size])
            prompts.append(prompt.view(batch_size, self.length, self.channel))
        return prompts


def make_state_text_encoder(text_encoder, prompt_generator):
    """Bọc TextEncoder hiện có: báo cho StatePromptGenerator biết đang mã hoá câu của trạng thái nào."""
    base_cls = type(text_encoder)

    class StateTextEncoder(base_cls):
        def encode_text(self, model, text, device, image_features=None):
            # Giống TextEncoder.encode_text, chỉ thêm dòng đặt prompt_generator.state.
            text_features = []
            for i in range(len(self.prompt_state)):
                text = prompt_class_name(text)
                prompted_state = [state.format(text) for state in self.prompt_state[i]]
                prompted_sentence = []
                for s in prompted_state:
                    for template in self.prompt_templates:
                        prompted_sentence.append(template.format(s))
                prompted_sentence = self.tokenize(prompted_sentence, context_length=77).to(device)

                prompt_generator.state = i
                try:
                    class_embeddings = model.encode_text(prompted_sentence, image_features=image_features,
                                                         use_prompt=self.use_prompt)
                finally:
                    prompt_generator.state = None

                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding = class_embedding / class_embedding.norm()
                text_features.append(class_embedding)

            return torch.stack(text_features, dim=1)

    return StateTextEncoder(fixed=text_encoder.fixed, use_prompt=text_encoder.use_prompt)


# ----------------------------------------------------------------------------------------------
# Mục 3: centroid mức patch cho nhánh segmentation
# ----------------------------------------------------------------------------------------------
IGNORE_PATCH = -1


def patch_labels_from_mask(mask, grid, abnormal_ratio=0.25):
    """mask (B, H, W) nhị phân -> nhãn patch (B, grid * grid).

    1 nếu tỉ lệ pixel bất thường trong patch > abnormal_ratio, 0 nếu patch hoàn toàn bình thường,
    IGNORE_PATCH cho các patch lưng chừng.
    """
    frac = F.adaptive_avg_pool2d(mask.float().unsqueeze(1), (grid, grid)).flatten(1)
    labels = torch.full_like(frac, IGNORE_PATCH, dtype=torch.long)
    labels[frac == 0] = 0
    labels[frac > abnormal_ratio] = 1
    return labels


def patch_prototype_logits(seg_projector, seg_raw, patch_centroids, temperature=0.07, detach_centroid=False):
    """Logit patch-vs-centroid cho từng tầng.

    seg_projector:   seg_patch_token_layer hiện có (ánh xạ token tầng j -> không gian seg).
    seg_raw:         list K tensor (B, L, C_out), output của seg_projector cho ảnh.
    patch_centroids: (K, 2, C_in), centroid patch normal / abnormal trong không gian token tầng j.

    Centroid đi qua đúng seg_projector (như một ảnh 1x1 patch) để ra ~z_j normal / abnormal, rồi
    logit = cos(z, ~z) / temperature. Trả về list K tensor (B, L, 2).
    """
    # seg_projector bỏ token đầu (CLS) nên thêm một token giả ở vị trí 0.
    centroid_tokens = [torch.stack([torch.zeros_like(c), c], dim=1) for c in patch_centroids.float()]
    centroid_out = seg_projector(centroid_tokens)                    # K x (2, 1, C_out)

    logits = []
    for z, c in zip(seg_raw, centroid_out):
        c = c[:, 0]
        if detach_centroid:
            c = c.detach()
        z = F.normalize(z.float(), dim=-1, eps=1e-6)
        c = F.normalize(c, dim=-1, eps=1e-6)
        logits.append(z @ c.t() / temperature)
    return logits


def patch_prototype_map(logits, image_size):
    """Bản đồ anomaly từ logit patch-vs-centroid, cùng cách gộp tầng với Baseline.patch_text_maps."""
    maps = []
    for m in logits:
        B, L, _ = m.shape
        H = int(L ** 0.5)
        m = m.permute(0, 2, 1).reshape(B, 2, H, H)
        maps.append(F.interpolate(m, size=image_size, mode='bilinear', align_corners=True))
    m = torch.softmax(torch.stack(maps, dim=1).mean(dim=1), dim=1)
    return (m[:, 1] + 1 - m[:, 0]) / 2.0
