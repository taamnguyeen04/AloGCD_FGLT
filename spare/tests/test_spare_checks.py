"""Chạy thử tools/spare_checks.py trên dữ liệu giả (không cần DINOv2 / CUB).
    python tests/test_spare_checks.py"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
os.chdir(ROOT)

from torch.utils.data import ConcatDataset

import smoke_train_cpu as S          # TinyViT + dữ liệu giả có part
import data.get_datasets as GD
import model.backbone as MB
from tools import spare_checks as SC


def main():
    tmp = tempfile.mkdtemp(prefix='spare_checks_')

    def fake_get_datasets(name, train_t, test_t, args):
        L, UK, UU, T = S.make_data()
        ds = {'train_labelled': S.FakeDataset(*L, transform=test_t),
              'train_unlabelled': ConcatDataset([S.FakeDataset(*UK, transform=test_t),
                                                 S.FakeDataset(*UU, transform=test_t)]),
              'test': S.FakeDataset(*T, transform=test_t)}
        return None, None, None, ds
    GD.get_datasets = fake_get_datasets
    MB.load_backbone = lambda name, pretrained=True: S.TinyViT()
    MB.backbone_spec = lambda name: {'image_size': 32, 'feat_dim': 32, 'patch_size': 8}
    out = os.path.join(tmp, 'frozen.pt')
    SC.main(['extract-frozen', '--labeled-classes', '5', '--out', out, '--M', '3,4',
             '--fit-images', '60', '--batch-size', '16', '--num-workers', '0', '--device', 'cpu'])
    for key in ('km3', 'grid4'):
        SC.main(['analyze', '--feats', out, '--part-key', key, '--out-dir',
                       os.path.join(tmp, key), '--birth-min', '2', '--n-seeds', '2'])
    # chạy trên dump lúc train (có logit head) nếu đường dẫn được truyền vào
    if len(sys.argv) > 1:
        SC.main(['analyze', '--feats', sys.argv[1], '--part-key', 'slots', '--out-dir',
                 os.path.join(tmp, 'dump'), '--birth-min', '2', '--n-seeds', '2'])
    print('SPARE_CHECKS OK ->', tmp)


if __name__ == '__main__':
    main()
