"""
Augmentation cho lúc train (B2), không thêm tham số học.

- Hình học (lật, xoay 90°): áp dụng đồng thời lên ảnh và mask.
- Quang học (color jitter, grayscale, blur): chỉ áp dụng lên ảnh.

Áp dụng trên ảnh PIL trước transform của CLIP (Resize, CenterCrop, Normalize).
"""
import random

from PIL import Image, ImageFilter
import torchvision.transforms as T

_T = getattr(Image, 'Transpose', Image)  # Pillow < 9.1 không có Image.Transpose
_FLIP_LR = _T.FLIP_LEFT_RIGHT
_FLIP_TB = _T.FLIP_TOP_BOTTOM
_ROTATIONS = (_T.ROTATE_90, _T.ROTATE_180, _T.ROTATE_270)


class PairAugment:
    def __init__(self, hflip_p=0.5, vflip_p=0.5, rot90_p=0.5,
                 jitter_p=0.8, jitter=0.3, saturation=0.3, hue=0.05,
                 gray_p=0.3, blur_p=0.2, blur_sigma=(0.1, 1.5), p=1.0):
        # p: xác suất một mẫu được augment (base_dataset quyết định, và đánh dấu items['augmented']).
        # Lưu ý: lật / xoay / màu có thể chính là một loại lỗi (MVTec metal_nut 'flip', 'color';
        # cable 'cable_swap'; pill / carpet / leather / wood 'color'), nên không phải lúc nào cũng giữ nhãn.
        self.p = p
        self.hflip_p = hflip_p
        self.vflip_p = vflip_p
        self.rot90_p = rot90_p
        self.jitter_p = jitter_p
        self.gray_p = gray_p
        self.blur_p = blur_p
        self.blur_sigma = blur_sigma
        self.color_jitter = T.ColorJitter(brightness=jitter, contrast=jitter, saturation=saturation, hue=hue)
        self._desc = dict(p=p, hflip=hflip_p, vflip=vflip_p, rot90=rot90_p, jitter=jitter_p,
                          saturation=saturation, hue=hue, gray=gray_p, blur=blur_p)

    @staticmethod
    def _both(img, mask, op):
        return img.transpose(op), (mask.transpose(op) if mask is not None else None)

    def __call__(self, img, mask):
        # ---- hình học: ảnh và mask cùng một phép biến đổi ----
        if random.random() < self.hflip_p:
            img, mask = self._both(img, mask, _FLIP_LR)
        if random.random() < self.vflip_p:
            img, mask = self._both(img, mask, _FLIP_TB)
        if random.random() < self.rot90_p:
            img, mask = self._both(img, mask, random.choice(_ROTATIONS))

        # ---- quang học: chỉ ảnh ----
        if random.random() < self.jitter_p:
            img = self.color_jitter(img)
        if random.random() < self.gray_p:
            # nhiều tập đích (DAGM, KSDD2, SDD, RSDD) gần như ảnh xám, trong khi VisA / MVTec là ảnh màu
            img = img.convert('L').convert('RGB')
        if random.random() < self.blur_p:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.blur_sigma)))

        return img, mask

    def __repr__(self):
        return 'PairAugment(' + ', '.join(f'{k}={v}' for k, v in self._desc.items()) + ')'
