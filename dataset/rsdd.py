import os
from .base_dataset import BaseDataset
from config import DATA_ROOT

RSDD2_CLS_NAMES = [
    'Metal15',
]
RSDD2_ROOT = os.path.join(DATA_ROOT, 'RSDD_Bayes')


class RSDD2Dataset(BaseDataset):
    def __init__(self, transform, target_transform, clsnames=RSDD2_CLS_NAMES, aug_rate=0.0, root=RSDD2_ROOT, training=True):
        super(RSDD2Dataset, self).__init__(
            clsnames=clsnames, transform=transform, target_transform=target_transform,
            root=root, aug_rate=aug_rate, training=training
        )

