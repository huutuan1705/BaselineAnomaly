"""
Prompt đọc bằng chứng đóng băng (nhánh mức ảnh thứ hai, độc lập với stage 1 và stage 2).

Prompt là token học được, chèn vào các block cuối của text encoder CLIP, dùng chung cho mọi ảnh. Nó chỉ chấm điểm
trên đặc trưng của CLIP gốc, không qua lớp nào được train:
    g: CLS                                  (B, D)
    u: patch token với value-value attention ở các block cuối của ViT        (B, L, D)
Với d = t_abnormal - t_normal:
    s = 100 * [ trung bình topk patch cao nhất của (u . d) + g . d ]
    p = sigmoid(alpha * s + beta)

Loss = rank (cặp ảnh lỗi / ảnh thường cùng lớp) + anchor (giữ text gần CLIP gốc) + calibration (chỉ học alpha, beta).
"""
import torch
from torch import nn
from torch.nn import functional as F

from .fushion import TextEncoder, prompt_class_name

N_BLOCKS = 5  # số block cuối: text nhận prompt, ViT dùng value-value attention


class BlockInputRecorder:
    """Giữ input của các block cuối trong lúc visual(...) (ViT gốc) chạy, để tính u mà không tốn thêm lượt ViT.

    encode_image gọi thẳng từng resblock (có visual prompt) chứ không qua visual(...), nên không bị ghi lẫn vào đây.
    """

    def __init__(self, visual):
        self.inputs = []
        self._active = False
        visual.register_forward_pre_hook(self._start)
        for block in visual.transformer.resblocks[-N_BLOCKS:]:
            block.register_forward_pre_hook(self._record, with_kwargs=True)
        visual.register_forward_hook(self._stop)

    def _start(self, module, args):
        self.inputs, self._active = [], True

    def _record(self, module, args, kwargs):
        if self._active:
            self.inputs.append(args[0] if args else kwargs['q_x'])

    def _stop(self, module, args, output):
        self._active = False


def value_attention(block, x):
    """Attention value-value của một block: patch chỉ gom thông tin từ các patch có nội dung giống nó. x: (B, 1 + L, C)."""
    attn = block.attn
    B, N, C = x.shape
    v = F.linear(block.ln_1(x), attn.in_proj_weight[2 * C:], attn.in_proj_bias[2 * C:])
    v = v.view(B, N, attn.num_heads, C // attn.num_heads).transpose(1, 2)
    q = F.normalize(v.float(), dim=-1).to(v.dtype)
    out = F.scaled_dot_product_attention(q, q, v, scale=16.0)     # softmax(16 * cos)
    return attn.out_proj(out.transpose(1, 2).reshape(B, N, C))


@torch.no_grad()
def frozen_evidence(visual, block_inputs, cls_feature):
    """-> g (B, D), u (B, L, D), đều đã chuẩn hoá. block_inputs: input (1 + L, B, C) của N_BLOCKS block cuối."""
    with torch.amp.autocast('cuda'):
        out = sum(value_attention(block, x.permute(1, 0, 2))
                  for block, x in zip(visual.transformer.resblocks[-N_BLOCKS:], block_inputs))
        u = visual.ln_post(out[:, 1:]) @ visual.proj
    return F.normalize(cls_feature.float(), dim=-1), F.normalize(u.float(), dim=-1)


class EvidencePrompt(nn.Module):
    def __init__(self, clip, length=2, topk=0.005):
        super().__init__()
        self.__dict__['clip'] = clip      # không đăng ký làm submodule: CLIP không thuộc nhánh này
        self.length = length
        self.topk = topk
        # Khởi tạo 0 để không tiêu thụ RNG (stage 2 giữ nguyên thứ tự ngẫu nhiên); fit() mới khởi tạo ngẫu nhiên
        width = clip.token_embedding.weight.shape[1]
        self.prompts = nn.Parameter(torch.zeros(N_BLOCKS, 2, length, width))   # [block, normal / abnormal]
        self.calib = nn.Parameter(torch.zeros(2))                              # alpha = exp(c0), beta = 10 * c1
        self.sentences = TextEncoder(fixed=True, use_prompt=False)             # chỉ lấy câu mẫu + tokenizer
        self._prefix_cache, self._direction_cache = {}, {}

    # ------------------------------------------------------------------ text
    @torch.no_grad()
    def _prefix(self, cls_name):
        """Các block text không có prompt là hằng số theo tên lớp, nên chỉ tính một lần."""
        if cls_name not in self._prefix_cache:
            clip, enc, device = self.clip, self.sentences, self.prompts.device
            name = prompt_class_name(cls_name)
            texts, state = [], []
            for k, phrases in enumerate(enc.prompt_state):
                for phrase in phrases:
                    texts += [t.format(phrase.format(name)) for t in enc.prompt_templates]
                    state += [k] * len(enc.prompt_templates)
            tokens = enc.tokenize(texts).to(device)
            dtype = clip.transformer.get_cast_dtype()
            with torch.amp.autocast('cuda'):
                x = clip.token_embedding(tokens).to(dtype) + clip.positional_embedding.to(dtype)
                x = x.permute(1, 0, 2)
                for block in clip.transformer.resblocks[:-N_BLOCKS]:
                    x, _ = block(q_x=x, attn_mask=clip.attn_mask)
            self._prefix_cache[cls_name] = (x, tokens.argmax(dim=-1), torch.tensor(state, device=device))
        return self._prefix_cache[cls_name]

    def encode_text(self, cls_name, prompted=True):
        """-> (D, 2): cột 0 = t_normal, cột 1 = t_abnormal. prompted=False cho text CLIP gốc."""
        clip = self.clip
        x, eot, state = self._prefix(cls_name)
        n, mask = 0, clip.attn_mask
        if prompted:
            n = self.length
            mask = x.new_full((x.shape[0] + n,) * 2, float('-inf')).triu_(1)
        with torch.amp.autocast('cuda'):
            for i, block in enumerate(clip.transformer.resblocks[-N_BLOCKS:]):
                if prompted:   # chèn sau SOT ở block đầu, các block sau thay token cũ
                    p = self.prompts[i][state].permute(1, 0, 2).to(x.dtype)
                    x = torch.cat([x[:1], p, x[1 if i == 0 else 1 + n:]], dim=0)
                x, _ = block(q_x=x, attn_mask=mask)
            x = clip.ln_final(x.permute(1, 0, 2))
            x = x[torch.arange(len(x), device=x.device), eot + n] @ clip.text_projection
        x = F.normalize(x.float(), dim=-1)
        return torch.stack([F.normalize(x[state == k].mean(dim=0), dim=-1) for k in (0, 1)], dim=1)

    # ------------------------------------------------------------------ điểm ảnh
    def score(self, g, u, d):
        """g (B, D), u (B, L, D), d (B, D) -> s (B,)"""
        k = max(1, round(u.shape[1] * self.topk))
        local = torch.einsum('bld,bd->bl', u.float(), d).topk(k, dim=1).values.mean(dim=1)
        return 100.0 * (local + (g * d).sum(dim=-1))

    def calibrate(self, s):
        return self.calib[0].exp() * s + 10.0 * self.calib[1]

    @torch.no_grad()
    def predict(self, cls_names, g, u):
        """Xác suất bất thường của từng ảnh. Text chỉ mã hoá một lần cho mỗi lớp."""
        for c in set(cls_names) - self._direction_cache.keys():
            t = self.encode_text(c)
            self._direction_cache[c] = t[:, 1] - t[:, 0]
        d = torch.stack([self._direction_cache[c] for c in cls_names])
        with torch.amp.autocast('cuda', enabled=False):
            return torch.sigmoid(self.calibrate(self.score(g, u, d)))

    # ------------------------------------------------------------------ train
    def fit(self, g, u, labels, cls_names, steps=160, lr=1e-3, pairs=24, anchor_weight=5.0, logger=None):
        """g (N, D), u (N, L, D) có thể nằm trên CPU; labels (N,) 0 / 1; cls_names: list N tên lớp."""
        device = self.prompts.device
        nn.init.normal_(self.prompts, std=0.02)
        nn.init.zeros_(self.calib)
        self._direction_cache.clear()

        # Chỉ dùng các lớp có đủ ảnh thường và ảnh lỗi (rank loss cần cả hai)
        index = {}
        for c in sorted(set(cls_names)):
            in_class = torch.tensor([name == c for name in cls_names])
            normal, abnormal = [torch.nonzero(in_class & (labels == y)).flatten() for y in (0, 1)]
            if len(normal) and len(abnormal):
                index[c] = (normal, abnormal)
        if not index:
            raise ValueError('Prompt bằng chứng cần ít nhất một lớp có cả ảnh thường và ảnh lỗi.')
        classes = list(index)
        frozen_text = {c: self.encode_text(c, prompted=False).detach() for c in classes}

        optimizer = torch.optim.AdamW([
            {'params': [self.prompts], 'lr': lr, 'weight_decay': 0.01},
            {'params': [self.calib], 'lr': 3e-2, 'weight_decay': 0.0},
        ])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        for step in range(steps):
            c = classes[torch.randint(len(classes), (1,)).item()]
            normal, abnormal = [idx[torch.randperm(len(idx))[:pairs]] for idx in index[c]]
            idx = torch.cat([normal, abnormal])
            y = labels[idx].float().to(device)

            t = self.encode_text(c)
            d = (t[:, 1] - t[:, 0]).expand(len(idx), -1)
            s = self.score(g[idx].to(device), u[idx].to(device), d)

            s_normal, s_abnormal = s[:len(normal)], s[len(normal):]
            rank = F.softplus(s_normal[None] - s_abnormal[:, None]).mean()
            anchor = (1.0 - (t * frozen_text[c]).sum(dim=0)).mean()
            ce = F.binary_cross_entropy_with_logits(self.calibrate(s.detach()), y, reduction='none')
            calibration = ((1.0 - torch.exp(-ce)) ** 2 * ce).mean()
            loss = rank + anchor_weight * anchor + calibration

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            if logger and ((step + 1) % 40 == 0 or step == steps - 1):
                logger.info('[evidence-prompt] step [{}/{}] rank:{:.4f} anchor:{:.4f} calibration:{:.4f} '
                            'alpha:{:.3f} beta:{:.3f}'.format(step + 1, steps, rank.item(), anchor.item(),
                                                              calibration.item(), self.calib[0].exp().item(),
                                                              10 * self.calib[1].item()))
        return self

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        torch.save({'prompts': self.prompts.detach().cpu(), 'calib': self.calib.detach().cpu(),
                    'length': self.length, 'topk': self.topk}, path)

    @classmethod
    def load(cls, path, clip, device):
        ckpt = torch.load(path, map_location='cpu')
        module = cls(clip, length=ckpt['length'], topk=ckpt['topk'])
        module.prompts.data.copy_(ckpt['prompts'])
        module.calib.data.copy_(ckpt['calib'])
        return module.to(device).eval().requires_grad_(False)
