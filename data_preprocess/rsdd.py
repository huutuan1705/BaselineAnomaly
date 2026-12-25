import os
import json
from dataset import RSDD2_ROOT, RSDD2_CLS_NAMES


class RSDDSolver(object):
    """Build meta.json for RSDD laid out as <root>/<cls>/{train,test,ground_truth}/<specie>/."""

    def __init__(self, root=RSDD2_ROOT, clsnames=RSDD2_CLS_NAMES):
        self.root = root
        self.clsnames = clsnames
        self.meta_path = f'{root}/meta.json'

    def run(self):
        info = dict(train={}, test={})
        for cls_name in self.clsnames:
            cls_dir = f'{self.root}/{cls_name}'
            for phase in ['train', 'test']:
                cls_info = []
                phase_dir = f'{cls_dir}/{phase}'
                species = sorted(os.listdir(phase_dir)) if os.path.isdir(phase_dir) else []
                for specie in species:
                    is_abnormal = specie != 'good'
                    masks = {}
                    if is_abnormal:
                        for m in os.listdir(f'{cls_dir}/ground_truth/{specie}'):
                            masks[os.path.splitext(m)[0]] = m
                    for img_name in sorted(os.listdir(f'{phase_dir}/{specie}')):
                        mask_path = ''
                        if is_abnormal:
                            # pair image and mask by file stem, not by sort order
                            mask_name = masks[os.path.splitext(img_name)[0]]
                            mask_path = f'{cls_name}/ground_truth/{specie}/{mask_name}'
                        cls_info.append(dict(
                            img_path=f'{cls_name}/{phase}/{specie}/{img_name}',
                            mask_path=mask_path,
                            cls_name=cls_name,
                            specie_name=specie,
                            anomaly=1 if is_abnormal else 0,
                        ))
                info[phase][cls_name] = cls_info

        with open(self.meta_path, 'w') as f:
            f.write(json.dumps(info, indent=4) + "\n")


if __name__ == '__main__':
    RSDDSolver().run()
