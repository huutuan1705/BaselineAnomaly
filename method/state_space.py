import torch
from torch import nn
from torch.nn import functional as F

# Tên chung chung để dựng không gian con bất thường từ text.
# Nên mở rộng danh sách này; không đưa tên class của tập test vào.
GENERIC_OBJECTS = [
    'object', 'product', 'part', 'surface', 'texture', 'material', 'component', 'device',
    'fabric', 'metal part', 'plastic part', 'wooden part', 'electronic part', 'container',
    'tool', 'food', 'fruit', 'tissue', 'organ', 'skin', 'board', 'machine part', 'package', 'item',
]


@torch.no_grad()
def build_text_anomaly_basis(model, names, device, rank):
    """Các hướng chung của (t_abnormal - t_normal) trên nhiều tên vật thể. Trả về (r, D), r <= len(names)."""
    t = model.frozen_text_encoder(model, names, device).float()   # (N, D, 2): [..., 0]=normal, [..., 1]=abnormal
    d = F.normalize(t[..., 1] - t[..., 0], dim=-1)                # (N, D)
    _, _, vh = torch.linalg.svd(d, full_matrices=False)           # không trừ mean: giữ cả hướng chung
    return vh[:rank]


class StateMapper(nn.Module):
    """Ánh xạ đặc trưng frozen CLIP sang không gian normal/abnormal (độc lập class)."""

    def __init__(self, visual_width, embed_dim, out_dim=64, hidden_dim=256,
                 layers=(-2, -1), topk=32, center=0.5, remove_class=True):
        super().__init__()
        self.layers, self.topk, self.center, self.remove_class = layers, topk, center, remove_class
        # Đưa patch token thô về không gian chung ảnh-text; khởi tạo bằng ln_post + proj của CLIP.
        self.ln = nn.ModuleList([nn.LayerNorm(visual_width) for _ in layers])
        self.to_joint = nn.ModuleList([nn.Linear(visual_width, embed_dim, bias=False) for _ in layers])
        # Phép chiếu tuyến tính (khởi tạo từ text) + nhánh residual bắt đầu từ 0.
        self.basis = nn.Linear(embed_dim, out_dim, bias=False)
        self.res = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))
        nn.init.orthogonal_(self.basis.weight)
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    @torch.no_grad()
    def init_from_clip(self, visual, text_basis=None):
        for ln, lin in zip(self.ln, self.to_joint):
            ln.load_state_dict({k: v.float() for k, v in visual.ln_post.state_dict().items()})
            lin.weight.copy_(visual.proj.t().float())
        if text_basis is not None:
            r = min(text_basis.shape[0], self.basis.out_features)
            self.basis.weight[:r].copy_(text_basis[:r].to(self.basis.weight))

    def embed(self, x):
        return self.basis(x) + self.res(x)

    def forward(self, cls_feat, tokens, text_pair=None):
        """
        cls_feat:  (B, D) CLS frozen, đã qua proj.
        tokens:    list các (B, 1 + L, W) token frozen ở các output layer.
        text_pair: (B, D, 2) text frozen [normal, abnormal] của class, có sẵn cả lúc test.
        Trả về img_emb (B, d) và patch_emb (B, L, d), đều đã chuẩn hoá.
        """
        cls_feat = F.normalize(cls_feat.float(), dim=-1)
        patches = torch.stack([
            F.normalize(lin(ln(tokens[i][:, 1:].float())), dim=-1)
            for i, ln, lin in zip(self.layers, self.ln, self.to_joint)
        ]).mean(0)                                                          # (B, L, D)

        if self.remove_class and text_pair is not None:
            u = F.normalize(text_pair.float().mean(-1), dim=-1)             # (B, D) hướng "vật thể"
            cls_feat = cls_feat - (cls_feat * u).sum(-1, keepdim=True) * u
            patches = patches - (patches @ u.unsqueeze(-1)) * u.unsqueeze(1)

        mean = patches.mean(dim=1, keepdim=True)
        patch_raw = self.embed(patches - self.center * mean)                # (B, L, d)

        # Mô tả mức ảnh: top-k patch lệch nhiều nhất so với trung bình của chính ảnh đó.
        dev = (patches - mean).detach().norm(dim=-1)                        # (B, L)
        k = min(self.topk, dev.shape[1])
        w = (dev >= dev.topk(k, dim=1).values[:, -1:]).float().unsqueeze(-1)
        top = (patch_raw * w).sum(1) / w.sum(1)
        img_emb = self.embed(cls_feat) + top

        return F.normalize(img_emb, dim=-1), F.normalize(patch_raw, dim=-1)


class StatePrototypes(nn.Module):
    """Vài center normal + K center abnormal, cập nhật EMA theo center gần nhất."""

    def __init__(self, dim, n_normal=1, n_abnormal=4, momentum=0.99):
        super().__init__()
        self.n_normal, self.momentum = n_normal, momentum
        self.register_buffer('protos', torch.zeros(n_normal + n_abnormal, dim))
        self.register_buffer('filled', torch.zeros(n_normal + n_abnormal, dtype=torch.bool))

    @property
    def ready(self):
        return bool(self.filled[:self.n_normal].any() and self.filled[self.n_normal:].any())

    @torch.no_grad()
    def update(self, emb, state):
        """emb: (N, d) đã chuẩn hoá, cùng một trạng thái (0 = normal, 1 = abnormal)."""
        sl = slice(0, self.n_normal) if state == 0 else slice(self.n_normal, len(self.protos))
        protos, filled = self.protos[sl], self.filled[sl]                   # view, sửa tại chỗ
        for e in emb.detach().float():
            if not bool(filled.all()):
                j = int((~filled).nonzero()[0])
                protos[j], filled[j] = e, True
            else:
                j = int((protos @ e).argmax())
                protos[j] = F.normalize(self.momentum * protos[j] + (1 - self.momentum) * e, dim=-1)

    def logits(self, emb, temperature=0.07):
        """emb (..., d) -> (..., 2) = [normal, abnormal], lấy max trên các center của mỗi trạng thái."""
        sim = (emb @ self.protos.clone().t()).masked_fill(~self.filled, -1.0)
        return torch.stack([sim[..., :self.n_normal].amax(-1),
                            sim[..., self.n_normal:].amax(-1)], dim=-1) / temperature


class CrossClassBank(nn.Module):
    """Hàng đợi embedding đã detach, để contrastive chạy được với batch_size = 1."""

    def __init__(self, dim, size=1024):
        super().__init__()
        self.size, self.ptr, self.count = size, 0, 0
        self.register_buffer('emb', torch.zeros(size, dim), persistent=False)
        self.register_buffer('state', torch.zeros(size, dtype=torch.long), persistent=False)
        self.register_buffer('cls', torch.zeros(size, dtype=torch.long), persistent=False)

    def get(self):
        # Trả về bản sao: push() ghi đè buffer tại chỗ trước khi loss.backward() chạy.
        return self.emb[:self.count].clone(), self.state[:self.count].clone(), self.cls[:self.count].clone()

    @torch.no_grad()
    def push(self, emb, state, cls):
        n = len(emb)
        idx = (self.ptr + torch.arange(n, device=emb.device)) % self.size
        self.emb[idx], self.state[idx], self.cls[idx] = emb.detach().float(), state, cls
        self.ptr, self.count = (self.ptr + n) % self.size, min(self.count + n, self.size)


def cross_class_contrastive(z, state, cls, bank_z, bank_state, bank_cls,
                            temperature=0.1, hard_weight=2.0):
    """
    Positive:      cùng trạng thái, KHÁC class.
    Negative:      khác trạng thái; nếu cùng class thì là hard negative (nhân hard_weight).
    Bỏ qua:        cùng trạng thái, cùng class (để loss không dựa vào thông tin class).
    """
    same_state = state[:, None] == bank_state[None]
    same_cls = cls[:, None] == bank_cls[None]
    pos, neg = same_state & ~same_cls, ~same_state

    valid = pos.any(1) & neg.any(1)
    if not bool(valid.any()):
        return z.sum() * 0.0
    z, pos, neg, same_cls = z[valid], pos[valid], neg[valid], same_cls[valid]

    sim = z @ bank_z.t() / temperature
    w = 1.0 + (hard_weight - 1.0) * (neg & same_cls).float()
    denom = torch.logsumexp((sim + w.log()).masked_fill(~(pos | neg), float('-inf')), dim=1, keepdim=True)
    log_prob = (sim - denom).masked_fill(~pos, 0.0)
    return (-log_prob.sum(1) / pos.sum(1)).mean()