import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .clip_model import CLIP
from method.fushion import ProjectLayer, TextEncoder, Global_Feature, PromptLayer, SegPatchProjector


class Baseline(nn.Module):
    def __init__(self, freeze_clip: CLIP, text_channel: int, visual_channel: int,
                 prompting_length: int, prompting_depth: int, prompting_branch: str, prompting_type: str,
                 use_hsf: bool, k_clusters: int,
                 output_layers: list, device: str, image_size: int):
        super(Baseline, self).__init__()
        self.freeze_clip = freeze_clip

        self.visual = self.freeze_clip.visual
        self.transformer = self.freeze_clip.transformer
        self.token_embedding = self.freeze_clip.token_embedding
        self.positional_embedding = self.freeze_clip.positional_embedding
        self.ln_final = self.freeze_clip.ln_final
        self.text_projection = self.freeze_clip.text_projection
        self.attn_mask = self.freeze_clip.attn_mask

        self.output_layers = output_layers

        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type
        self.prompting_depth = prompting_depth
        self.prompting_length = prompting_length
        self.use_hsf = use_hsf
        self.k_clusters = k_clusters

        if 'L' in self.prompting_branch:
            self.enable_text_prompt = True
        else:
            self.enable_text_prompt = False

        if 'V' in self.prompting_branch:
            self.enable_visual_prompt = True
        else:
            self.enable_visual_prompt = False

        self.seg_frozen_tokens = True

        self.text_encoder = TextEncoder(fixed=(not self.enable_text_prompt))
        self.text_prompter = PromptLayer(text_channel, prompting_length, prompting_depth, is_text=True,
                                         enabled=self.enable_text_prompt)
        self.visual_prompter = PromptLayer(visual_channel, prompting_length, prompting_depth, is_text=False,
                                           enabled=self.enable_visual_prompt)

        self.dropout = nn.Dropout(p=0.1)
        self.patch_token_layer = ProjectLayer(
            visual_channel,
            text_channel,
            len(output_layers), stack=False, is_array=True
        )

        self.cls_token_layer = ProjectLayer(
            text_channel,
            text_channel,
            1, stack=False, is_array=False
        )

        self.frozen_text_encoder = TextEncoder(fixed=True, use_prompt=False)   # cache, CLIP gốc
        # self.seg_patch_token_layer = ProjectLayer(visual_channel, text_channel,
        #                                         len(output_layers), stack=False, is_array=True)
        self.seg_patch_token_layer = SegPatchProjector(
            input_dim=visual_channel,
            output_dim=text_channel,
            num_replicas=len(output_layers),
            hidden_dim=256,
            conv_dim=128,
            use_spatial=True,
        )
        self.image_mapping = nn.Linear(text_channel, text_channel)
        self.fuse = Global_Feature(
            dim_i=text_channel,
            dim_out=text_channel,
            k=len(output_layers),
        )
        # False: điểm ảnh chỉ dùng CLS, bỏ patch_token_layer + fuse (TwoStageTrainer gỡ hai module này)
        self.patch_fuse = True
        self.image_size = image_size
        self.device = device

    def encode_image(self, image):

        x = image
        # to patches - whether to use dual patchnorm - https://arxiv.org/abs/2302.01327v1
        if self.visual.input_patchnorm:
            # einops - rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)')
            x = x.reshape(x.shape[0], x.shape[1],
                          self.visual.grid_size[0],
                          self.visual.patch_size[0],
                          self.visual.grid_size[1],
                          self.visual.patch_size[1])
            x = x.permute(0, 2, 4, 1, 3, 5)
            x = x.reshape(x.shape[0], self.visual.grid_size[0] * self.visual.grid_size[1], -1)
            x = self.visual.patchnorm_pre_ln(x)
            x = self.visual.conv1(x)
        else:
            x = self.visual.conv1(x)  # shape = [*, width, grid, grid]
            x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
            x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        # class embeddings and positional embeddings
        x = torch.cat(
            [self.visual.class_embedding.to(x.dtype) +
             torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]

        x = x + self.visual.positional_embedding.to(x.dtype)

        # a patch_dropout of 0. would mean it is disabled and this function would do nothing but return what was passed in
        x = self.visual.patch_dropout(x)
        x = self.visual.ln_pre(x)

        patch_embedding = x

        x = x.permute(1, 0, 2)  # NLD -> LND

        patch_tokens = []
        seg_tokens = []   # token cho nhánh seg, không đi qua visual prompt
        x_frozen = None
        first_prompt = (min(self.visual_prompter.rep_tokens_visual_layers)
                        if self.enable_visual_prompt and self.seg_frozen_tokens else None)

        for indx, resblock in enumerate(self.visual.transformer.resblocks):
            if indx == first_prompt:
                x_frozen = x.detach()  # trước block này chưa có prompt nào, x vẫn là CLIP gốc

            x, tokens, attn_tmp = self.visual_prompter(resblock, indx, x, k_x=None, v_x=None, attn_mask=None)

            if x_frozen is not None:
                with torch.no_grad():
                    x_frozen, _ = resblock(q_x=x_frozen, k_x=None, v_x=None, attn_mask=None)

            if (indx + 1) in self.output_layers:
                patch_tokens.append(tokens)
                seg_tokens.append(tokens.detach() if x_frozen is None else x_frozen)

        x = x.permute(1, 0, 2)  # LND -> NLD
        patch_tokens = [patch_tokens[t].permute(1, 0, 2) for t in range(len(patch_tokens))]  # LND -> NLD
        seg_tokens = [seg_tokens[t].permute(1, 0, 2) for t in range(len(seg_tokens))]  # LND -> NLD

        if self.visual.attn_pool is not None:
            x = self.visual.attn_pool(x)
            x = self.visual.ln_post(x)
            pooled, tokens = self.visual._global_pool(x)
        else:
            pooled, tokens = self.visual._global_pool(x)
            pooled = self.visual.ln_post(pooled)

        if self.visual.proj is not None:
            pooled = pooled @ self.visual.proj

        # L_ce^r (MMRL): f_r = proj(Mean(ln_post(R^v_L))), dùng lại ln_post + proj frozen của CLIP (0 tham số).
        # Chỉ tính khi train; lúc test f_r không được dùng (ZSAD = dataset mới, MMRL chỉ dùng f_c).
        rep = self.visual_prompter.__dict__.pop('rep_out', None)
        self.rep_feat = None
        if self.training and rep is not None:
            rep = self.visual.ln_post(rep.permute(1, 0, 2)).mean(dim=1)  # (B, width)
            self.rep_feat = rep @ self.visual.proj if self.visual.proj is not None else rep

        return pooled, patch_tokens, seg_tokens, patch_embedding

    def proj_visual_tokens(self, image_features, patch_tokens):

        # for patch tokens
        proj_patch_tokens = self.patch_token_layer(patch_tokens) if self.patch_fuse else []

        for layer in range(len(proj_patch_tokens)):
            #proj_patch_tokens[layer] /= proj_patch_tokens[layer].norm(dim=-1, keepdim=True)
            proj_patch_tokens[layer] = proj_patch_tokens[layer] / proj_patch_tokens[layer].norm(dim=-1, keepdim=True)

        # for cls tokens
        # proj_cls_tokens = self.cls_token_layer(image_features)[0]
        proj_cls_tokens = self.dropout(self.cls_token_layer(image_features)[0])

        proj_cls_tokens = proj_cls_tokens / proj_cls_tokens.norm(dim=-1, keepdim=True)

        return proj_cls_tokens, proj_patch_tokens

    def encode_text(self, text, image_features=None, use_prompt=True):
        cast_dtype = self.transformer.get_cast_dtype()

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND

        for indx, resblock in enumerate(self.transformer.resblocks):
            if use_prompt:
                x, _ = self.text_prompter(
                    resblock, indx, x, k_x=None, v_x=None,
                    attn_mask=self.attn_mask, image_features=image_features,
                )
            else:
                x, _ = resblock(q_x=x, k_x=None, v_x=None, attn_mask=self.attn_mask)

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]

        # take features from the eot embedding (eot_token is the highest number in each sequence)
        # x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        n_inserted = x.shape[1] - text.shape[1]
        eot_idx = text.argmax(dim=-1) + n_inserted
        x = x[torch.arange(x.shape[0]), eot_idx] @ self.text_projection
        return x

    def patch_text_maps(self, patch_token, text_feature, aggregation):
        with torch.amp.autocast("cuda", enabled=False):
            text_feature = text_feature.float()
            maps = []
            for t in patch_token:
                m = 100.0 * t.float() @ text_feature
                B, L, _ = m.shape; H = int(np.sqrt(L))
                m = m.permute(0, 2, 1).view(B, 2, H, H)
                maps.append(F.interpolate(m, size=self.image_size, mode='bilinear', align_corners=True))
            if aggregation:
                m = torch.softmax(torch.stack(maps, 1).mean(1), dim=1)
                return (m[:, 1:] + 1 - m[:, :1]) / 2.0
            return [torch.softmax(m, dim=1) for m in maps]
    
    def visual_text_similarity(self, image_feature, patch_token, text_feature, aggregation):
        if not self.patch_fuse:
            # Điểm ảnh chỉ từ CLS; aux map (không dùng trong loss lẫn lúc test) cũng bỏ
            cur_image_feature = self.image_mapping(image_feature)
            cur_image_feature = cur_image_feature / cur_image_feature.norm(dim=-1, keepdim=True)
            anomaly_score = torch.softmax((100.0 * cur_image_feature.unsqueeze(1) @ text_feature).squeeze(1), dim=1)
            return None, (anomaly_score[:, 1] if aggregation else anomaly_score)

        anomaly_maps = []

        for layer in range(len(patch_token)):
            anomaly_map = (100.0 * patch_token[layer] @ text_feature)
            anomaly_maps.append(anomaly_map)

        cur_image_feature = self.image_mapping(image_feature + self.fuse(patch_token))
        cur_image_feature = cur_image_feature / cur_image_feature.norm(dim=-1, keepdim=True)

        anomaly_score = (100.0 * cur_image_feature.unsqueeze(1) @ text_feature)
        anomaly_score = anomaly_score.squeeze(1)
        anomaly_score = torch.softmax(anomaly_score, dim=1)

        # NOTE: this bilinear interpolation is not unreproducible and may occasionally lead to unstable ZSAD performance.
        for i in range(len(anomaly_maps)):
            B, L, C = anomaly_maps[i].shape
            H = int(np.sqrt(L))
            anomaly_maps[i] = anomaly_maps[i].permute(0, 2, 1).view(B, 2, H, H)
            anomaly_maps[i] = F.interpolate(anomaly_maps[i], size=self.image_size, mode='bilinear', align_corners=True)

        if aggregation: # in the test stage, we firstly aggregate logits from all hierarchies and then do the softmax normalization
            anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)
            anomaly_map = torch.softmax(anomaly_map, dim=1)
            anomaly_map = (anomaly_map[:, 1:, :, :] + 1 - anomaly_map[:, 0:1, :, :]) / 2.0
            anomaly_score = anomaly_score[:, 1]
            return anomaly_map, anomaly_score
        else: # otherwise, we do the softmax normalization for individual hierarchies
            for i in range(len(anomaly_maps)):
                anomaly_maps[i] = torch.softmax(anomaly_maps[i], dim=1)
            return anomaly_maps, anomaly_score

    def extract_feat(self, image, cls_name):
        image_features, patch_tokens, seg_tokens, _ = self.encode_image(image)
        with torch.no_grad():
            seg_text = self.frozen_text_encoder(self, cls_name, self.device)
            frozen_cls, frozen_patch = self.visual(image, out_layers=self.output_layers)

        text_features = self.text_encoder(
            self, cls_name, self.device,
            image_features=frozen_cls if self.enable_text_prompt else None)

        proj_cls, proj_patch = self.proj_visual_tokens(image_features, patch_tokens)

        # B1: giữ lại đặc trưng có prompt và đặc trưng CLIP gốc tương ứng để trainer tính loss nhất quán
        # (không tốn thêm forward: seg_text và frozen_cls vốn đã được tính ở trên).
        if self.training:
            self.reg_cache = dict(text=text_features, frozen_text=seg_text,
                                  image=image_features, frozen_image=frozen_cls,
                                  rep=self.rep_feat)

        # Chặn gradient seg đi ngược vào visual_prompter (qua token layer 24)
        with torch.amp.autocast("cuda", enabled=False):
            seg_in = [t.float() for t in seg_tokens]
            seg_raw = self.seg_patch_token_layer(seg_in)

            seg_patch = [
                F.normalize(t, p=2, dim=-1, eps=1e-6)
                for t in seg_raw
            ]

        return proj_cls, proj_patch, text_features, seg_patch, seg_text
    @torch.amp.autocast("cuda")
    def forward(self, image, cls_name, aggregation=True):
        img_f, patch_f, text_f, seg_patch, seg_text = self.extract_feat(image, cls_name)
        aux_maps, anomaly_score = self.visual_text_similarity(img_f, patch_f, text_f, aggregation)  # giữ nguyên
        seg_maps = self.patch_text_maps(seg_patch, seg_text, aggregation)
        if aggregation:
            return seg_maps.squeeze(1), anomaly_score
        return seg_maps, aux_maps, anomaly_score