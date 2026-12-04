"""Unit test cho toán SPARE (model/spare.py) và bank mới (model/part_modules.py).
Chạy: python -m pytest tests/test_spare.py -q   (hoặc python tests/test_spare.py)
Không cần GPU, dữ liệu hay DINOv2 — chỉ tensor ngẫu nhiên có cấu trúc biết trước."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from model.backbone import parse_block_index
from model.part_modules import PartPrototypeBank
from model.spare import (calibrate_tau, class_sums, group_vetoed,
                         merge_collapsed_born_dims, ownership_from_stats,
                         part_scores, pick_free_novel_dims)


def make_classes(C=4, M=3, d=64, seed=0):
    """Tâm thật theo slot. Lớp 1 = anh em của lớp 0: giống hệt slot 0 và 1,
    khác slot 2. Các lớp khác ngẫu nhiên."""
    g = torch.Generator().manual_seed(seed)
    cent = F.normalize(torch.randn(C, M, d, generator=g), dim=-1)
    cent[1, 0] = cent[0, 0]
    cent[1, 1] = cent[0, 1]
    return cent, g


def sample(cent, c, n, g, noise=0.25):
    M, d = cent.shape[1:]
    x = cent[c].unsqueeze(0) + noise * torch.randn(n, M, d, generator=g) / d ** 0.5 * 4
    return F.normalize(x, dim=-1)


class TestSpareMath(unittest.TestCase):
    def test_class_sums(self):
        r = F.normalize(torch.randn(10, 3, 8), dim=-1)
        y = torch.tensor([0, 1, 1, 2, 2, 2, 0, 0, 1, 2])
        S, N = class_sums(r, y, 4)
        self.assertTrue(torch.allclose(N, torch.tensor([3., 3., 4., 0.])))
        self.assertTrue(torch.allclose(S[2], r[y == 2].sum(0), atol=1e-6))

    def test_ownership_shared_vs_own_slot(self):
        cent, g = make_classes()
        # lớp 0 nhiều mẫu, lớp 1 (anh em) ít mẫu
        r = torch.cat([sample(cent, 0, 200, g), sample(cent, 1, 3, g),
                       sample(cent, 2, 50, g), sample(cent, 3, 50, g)])
        y = torch.tensor([0] * 200 + [1] * 3 + [2] * 50 + [3] * 50)
        S, N = class_sums(r, y, 4)
        own = ownership_from_stats(S, N, n_distinct=N, k0=5.0)
        self.assertEqual(int(own['sib'][1]), 0, 'sibling of class 1 must be class 0')
        Z1 = own['Z'][1]
        # slot chung (0, 1): mượn nhiều; slot riêng (2): giữ riêng
        self.assertLess(float(Z1[0]), 0.5)
        self.assertLess(float(Z1[1]), 0.5)
        self.assertGreater(float(Z1[2]), 0.8)
        # capacity của lớp ít mẫu có anh em gần < M
        self.assertLess(float(own['kappa'][1]), 2.5)
        self.assertTrue(torch.isfinite(own['P_tilde']).all())

    def test_null_scale_and_calibration(self):
        cent, g = make_classes(C=6)
        n_per = [100, 40, 10, 5, 3, 60]
        r = torch.cat([sample(cent, c, n, g) for c, n in enumerate(n_per)])
        y = torch.cat([torch.full((n,), c) for c, n in enumerate(n_per)])
        S, N = class_sums(r, y, 6)
        own = ownership_from_stats(S, N, n_distinct=N)
        tau, null, n_valid = calibrate_tau(r, y, own, alpha=0.05)
        self.assertGreater(n_valid, 200)
        self.assertTrue(1.0 < tau < 10.0, tau)
        # mẫu MỚI cùng phân phối: tỉ lệ bị phủ quyết ~ alpha (nới rộng vì n nhỏ)
        fresh = torch.cat([sample(cent, c, 200, g) for c in range(6)])
        fy = torch.arange(6).repeat_interleave(200)
        sc = part_scores(fresh, fy, own)
        fpr = float((sc['T'] > tau).float().mean())
        self.assertLess(fpr, 0.15, fpr)

    def test_max_beats_mean_for_single_slot_deviation(self):
        cent, g = make_classes()
        r = torch.cat([sample(cent, 0, 200, g), sample(cent, 2, 50, g), sample(cent, 3, 50, g)])
        y = torch.tensor([0] * 200 + [2] * 50 + [3] * 50)
        S, N = class_sums(r, y, 4)
        own = ownership_from_stats(S, N, n_distinct=N)
        known = sample(cent, 0, 300, g)
        novel = sample(cent, 1, 300, g)      # lớp 1 chưa có nhãn, khác lớp 0 đúng 1 slot
        cls = torch.zeros(600, dtype=torch.long)
        sc = part_scores(torch.cat([known, novel]), cls, own)
        from model.spare import safe_auroc
        lab = [0] * 300 + [1] * 300
        auc_max = safe_auroc(sc['T'].numpy(), lab)
        auc_mean = safe_auroc(sc['T_mean'].numpy(), lab)
        self.assertGreater(auc_max, 0.9)
        self.assertGreaterEqual(auc_max, auc_mean - 1e-6)
        # slot lệch được nhận ra là slot 2
        self.assertGreater(float((sc['m_star'][300:] == 2).float().mean()), 0.8)

    def test_loo_removes_self_bias(self):
        cent, g = make_classes()
        r = sample(cent, 0, 4, g)
        y = torch.zeros(4, dtype=torch.long)
        S, N = class_sums(r, y, 4)
        own = ownership_from_stats(S, N, n_distinct=N)
        with_self = part_scores(r, y, own, loo=False)['T']
        loo = part_scores(r, y, own, loo=True)['T']
        self.assertTrue(bool((loo > with_self).all()))

    def test_group_vetoed_and_free_dims(self):
        cent, g = make_classes()
        lab = sample(cent, 0, 30, g)
        ly = torch.zeros(30, dtype=torch.long)
        nov = sample(cent, 1, 12, g)
        S, N = class_sums(lab, ly, 4)
        own = ownership_from_stats(S, N, n_distinct=N)
        sc = part_scores(nov, torch.zeros(12, dtype=torch.long), own)
        veto = {'r': nov, 'parent': torch.zeros(12, dtype=torch.long), 'm_star': sc['m_star'],
                'u': sc['u'], 'uq': torch.arange(100, 112)}
        groups = group_vetoed(veto, lab, ly, {'gamma': 0.3, 'n_min': 5, 'persist': 1},
                              own=own, tau=2.0)
        kept = [gp for gp in groups if gp['keep']]
        self.assertEqual(len(kept), 1, groups)
        self.assertEqual(kept[0]['slot'], 2)
        # cần tồn tại 2 vòng: vòng đầu chưa giữ, vòng sau giữ
        g1 = group_vetoed(veto, lab, ly, {'gamma': 0.3, 'n_min': 5, 'persist': 2}, prev_groups=None)
        self.assertFalse(any(gp['keep'] for gp in g1))
        g2 = group_vetoed(veto, lab, ly, {'gamma': 0.3, 'n_min': 5, 'persist': 2}, prev_groups=g1)
        self.assertTrue(any(gp['keep'] for gp in g2))
        dims = pick_free_novel_dims(torch.tensor([0, 0, 0, 5, 1, 9]), taken={4}, num_labeled=3,
                                    num_classes=6, n=2)
        self.assertEqual(dims, [3, 5])


class TestBank(unittest.TestCase):
    def test_old_checkpoint_loads(self):
        old = PartPrototypeBank(5, 3, 16)
        sd = {k: v for k, v in old.state_dict().items() if k in ('prototypes', 'gate_logits')}
        new = PartPrototypeBank(5, 3, 16)
        new.load_state_dict(sd, strict=True)    # không được lỗi missing key
        self.assertTrue(torch.allclose(new.prototypes, old.prototypes))

    def test_sumcount_ownership_forward(self):
        cent, g = make_classes(C=4, d=16)
        bank = PartPrototypeBank(4, 3, 16, proto_mode='sumcount', weight_mode='ownership')
        r = torch.cat([sample(cent, 0, 40, g), sample(cent, 1, 3, g), sample(cent, 2, 20, g)])
        y = torch.tensor([0] * 40 + [1] * 3 + [2] * 20)
        bank.update_sumcount(r, y)
        P = F.normalize(bank.S[0] / bank.N[0], dim=-1)
        self.assertTrue(torch.allclose(bank.prototypes[0], P, atol=1e-5))
        bank.set_class_counts({0: 40, 1: 3, 2: 20})
        bank.refresh_ownership()
        self.assertEqual(float(bank.own_has[3]), 0.0)
        g_part, s, a = bank(r[:5])
        self.assertEqual(tuple(g_part.shape), (5, 4))
        self.assertTrue(torch.isfinite(g_part).all())
        self.assertTrue(torch.allclose(a, bank.own_eps + bank.own_Z))
        bank.decay_sumcount(0.5)
        self.assertAlmostEqual(float(bank.N[0]), 20.0, places=4)
        bank.init_child(3, 0, 2, r[40:43])
        self.assertAlmostEqual(float(bank.N[3]), 3.0)
        mu_p = bank.S[0] / bank.N[0]
        mu_c = bank.S[3] / bank.N[3]
        self.assertTrue(torch.allclose(mu_c[0], mu_p[0], atol=1e-5))
        self.assertFalse(torch.allclose(mu_c[2], mu_p[2], atol=1e-3))

    def test_default_is_v1(self):
        bank = PartPrototypeBank(4, 3, 16)
        r = F.normalize(torch.randn(6, 3, 16), dim=-1)
        g_part, s, a = bank(r)
        a_v1 = torch.sigmoid(bank.gate_logits)
        P = F.normalize(bank.prototypes, dim=-1)
        s_v1 = torch.einsum('bmd,cmd->bcm', r, P)
        g_v1 = (s_v1 * a_v1).sum(-1) / (a_v1.sum(-1) + 1e-6)
        self.assertTrue(torch.allclose(g_part, g_v1, atol=1e-6))

    def test_parse_block_index_handles_mlp_seq_and_blockchunk(self):
        self.assertEqual(parse_block_index('blocks.11.norm1.weight'), 11)
        self.assertEqual(parse_block_index('blocks.0.11.norm1.weight'), 11)
        self.assertEqual(parse_block_index('blocks.0.mlp.2.weight'), 0)
        self.assertEqual(parse_block_index('blocks.1.11.mlp.2.weight'), 11)
        self.assertIsNone(parse_block_index('patch_embed.proj.weight'))
        self.assertIsNone(parse_block_index('head.2.weight'))

    def test_merge_collapsed_born_dims_two_rounds(self):
        from types import SimpleNamespace
        bank = PartPrototypeBank(6, 3, 16, proto_mode='sumcount', weight_mode='ownership')
        bank.S[0] = torch.ones(3, 16) * 20.0
        bank.N[0] = 20.0
        bank.S[4] = torch.ones(3, 16) * 5.0
        bank.N[4] = 5.0
        bank.own_has[0] = 1.0
        bank.own_has[4] = 1.0

        class DummyDS:
            def __init__(self, labels):
                self.labels = list(labels)
                self.targets = self.labels

        lab_ds = DummyDS([0, 0, 4, 4, 4])
        train_loader = SimpleNamespace(dataset=SimpleNamespace(labelled_dataset=lab_ds))
        args = SimpleNamespace(
            spare_birth=True,
            _spare_born_dims={4: {'parent': 0, 'slot': 2, 'epoch': 10, 'born_round': 1, 'low_z_streak': 0, 'size': 3}},
            _promoted_labels={101: 4, 102: 4, 103: 4, 104: 1},
            _novel_dim_members={4: {101, 102, 103}},
            logger=None,
        )
        counts = {0: 2, 4: 3}
        added = {4: 3}

        # Round 1 (same as born_round): skipped
        bank.own_Z[4, 2] = 0.2
        self.assertEqual(merge_collapsed_born_dims(bank, args, 1, train_loader, counts, added), [])
        self.assertIn(4, args._spare_born_dims)

        # Round 2: Z < 0.5 -> streak = 1, not merged
        self.assertEqual(merge_collapsed_born_dims(bank, args, 2, train_loader, counts, added), [])
        self.assertEqual(args._spare_born_dims[4]['low_z_streak'], 1)

        # Round 3: Z >= 0.5 -> streak resets to 0
        bank.own_Z[4, 2] = 0.7
        self.assertEqual(merge_collapsed_born_dims(bank, args, 3, train_loader, counts, added), [])
        self.assertEqual(args._spare_born_dims[4]['low_z_streak'], 0)

        # Round 4 & 5: two consecutive rounds Z < 0.5 -> merged into parent 0
        bank.own_Z[4, 2] = 0.3
        self.assertEqual(merge_collapsed_born_dims(bank, args, 4, train_loader, counts, added), [])
        merged = merge_collapsed_born_dims(bank, args, 5, train_loader, counts, added)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]['dim'], 4)
        self.assertEqual(merged[0]['parent'], 0)
        self.assertEqual(merged[0]['reassigned'], 3)
        self.assertNotIn(4, args._spare_born_dims)
        self.assertNotIn(4, args._novel_dim_members)
        self.assertEqual(lab_ds.labels, [0, 0, 0, 0, 0])
        self.assertEqual(args._promoted_labels[101], 0)
        self.assertEqual(counts, {0: 5})
        self.assertEqual(added, {0: 3})
        self.assertAlmostEqual(float(bank.N[0]), 25.0, places=4)
        self.assertAlmostEqual(float(bank.N[4]), 0.0, places=4)
        self.assertEqual(float(bank.own_has[4]), 0.0)



class TestRound2(unittest.TestCase):
    """Đợt 2: tập giữ ngoài (split-conformal), tách nhóm sinh lớp."""

    def test_split_labeled_holdout(self):
        from model.spare import split_labeled_holdout

        class DS:
            def __init__(self):
                self.targets = [0] * 5 + [1] * 2 + [2] * 3
                self.uq_idxs = list(range(100, 110))
                self.transform = 'train'

            def __getitem__(self, i):
                return self.transform, self.targets[i], self.uq_idxs[i]

        base = DS()
        tr, ho, info = split_labeled_holdout(base, per_class=1, min_n=3, seed=0)
        self.assertEqual(info['n_holdout'], 2)            # lớp 0 và 2 (lớp 1 chỉ có 2 mẫu)
        self.assertEqual(len(tr) + len(ho), 10)
        self.assertFalse(set(tr.uq_idxs.tolist()) & set(ho.uq_idxs.tolist()))
        ho.transform = 'test'                             # không được rò sang tập train
        self.assertEqual(tr.transform, 'train')
        self.assertEqual(ho[0][0], 'test')
        self.assertEqual(sorted(set(ho.targets)), [0, 2])

    def test_conformal_tau_coverage(self):
        from model.spare import calibrate_tau_holdout
        cent, g = make_classes(C=5)
        n_tr = [40, 30, 20, 10, 6]
        r = torch.cat([sample(cent, c, n, g) for c, n in enumerate(n_tr)])
        y = torch.cat([torch.full((n,), c) for c, n in enumerate(n_tr)])
        S, N = class_sums(r, y, 5)
        own = ownership_from_stats(S, N, n_distinct=N)
        cal = torch.cat([sample(cent, c, 20, g) for c in range(5)])
        cy = torch.arange(5).repeat_interleave(20)
        tau, vals, n = calibrate_tau_holdout(cal, cy, own, alpha=0.1)
        self.assertEqual(n, 100)
        fresh = torch.cat([sample(cent, c, 400, g) for c in range(5)])
        fy = torch.arange(5).repeat_interleave(400)
        fpr = float((part_scores(fresh, fy, own)['T'] > tau).float().mean())
        self.assertLess(fpr, 0.2, fpr)                    # ~alpha (+ sai số mẫu)

    def test_split_members_kmeans(self):
        from model.spare import split_members_kmeans
        X = torch.cat([torch.randn(6, 8) + 5, torch.randn(6, 8) - 5])
        parts = split_members_kmeans(X, list(range(100, 112)), k=2, seed=0)
        self.assertEqual(sorted(len(p) for p in parts), [6, 6])
        self.assertEqual(sorted(sum(parts, [])), list(range(100, 112)))

if __name__ == '__main__':
    unittest.main()
