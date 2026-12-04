import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentPartModule(nn.Module):
    def __init__(self, dim, num_slots=3, temperature=0.07):
        super().__init__()
        self.num_slots = num_slots
        self.dim = dim
        self.temperature = temperature
        
        # Queries for latent parts, initialized orthogonally
        self.queries = nn.Parameter(torch.empty(num_slots, dim))
        nn.init.orthogonal_(self.queries)
        
    def forward(self, patch_tokens):
        """
        patch_tokens: (B, N, d) where N is number of patches (e.g. 196)
        Returns:
            r_norm: (B, M, d) L2-normalized part features
            A: (B, M, N) Attention maps
        """
        B, N, d = patch_tokens.shape
        
        # Dot product attention: (M, d) x (B, d, N) -> (B, M, N)
        # Scale by sqrt(d) for stable gradients; temperature sharpens the distribution
        logits = torch.einsum('md,bnd->bmn', self.queries, patch_tokens) / (math.sqrt(d) * self.temperature)
        
        # Softmax over patches
        A = F.softmax(logits, dim=-1)
        
        # Weighted pooling: (B, M, N) x (B, N, d) -> (B, M, d)
        r = torch.einsum('bmn,bnd->bmd', A, patch_tokens)
        
        # Normalize
        r_norm = F.normalize(r, dim=-1)
        
        return r_norm, A

class PartAwareModel(nn.Module):
    """
    Wrapper for evaluation. Combines CLS token from backbone
    with GATE-WEIGHTED part features from LatentPartModule.
    Cùng công thức với concat eval trong bacon.test() (single source of truth):
      pred = argmax(g_part); r_pool = Σ_m a[pred,m] r_m / Σ_m a[pred,m].
    part_bank=None -> fallback mean-pool (giữ compat với test cũ).
    grad_from_block: matches BaCon's training convention (frozen layers before this block).
    """
    def __init__(self, backbone, part_module, part_bank=None, grad_from_block=11):
        super().__init__()
        self.backbone = backbone
        self.part_module = part_module
        self.part_bank = part_bank
        self.grad_from_block = grad_from_block

    def forward(self, images):
        import torch
        from model.backbone import (forward_blocks_from,
                                    forward_frozen_prefix,
                                    split_cls_patches)
        with torch.no_grad():
            x = forward_frozen_prefix(self.backbone, images, self.grad_from_block)
        # Late blocks keep grad (requires_grad flags decide); matches the
        # train_dual convention where only blocks >= grad_from_block learn.
        # NOTE: x is detached here (eval wrapper); for training-time grad flow
        # through late blocks, callers should use train_dual's path instead.
        x = forward_blocks_from(x, self.backbone, self.grad_from_block)
        x = self.backbone.norm(x)  # (B, 1 + n_reg + N, d)

        z_cls, patch_tokens = split_cls_patches(x, self.backbone)

        r_norm, _ = self.part_module(patch_tokens)  # (B, M, d)
        if self.part_bank is not None:
            with torch.no_grad():
                g_part, _, a = self.part_bank(r_norm)
                pred = g_part.argmax(dim=-1)  # (B,)
                a_pred = a[pred]              # (B, M)
            r_pool = (r_norm * a_pred.unsqueeze(-1)).sum(dim=1) / (a_pred.sum(dim=1, keepdim=True) + 1e-6)
        else:
            r_pool = r_norm.mean(dim=1)       # (B, d) fallback

        z_eval = torch.cat([z_cls, r_pool], dim=-1)  # (B, 2d)
        z_eval = F.normalize(z_eval, p=2, dim=-1)

        return z_eval

def compute_spatial_loss(A, gamma_ent=0.1):
    """
    A: (B, M, N)
    Computes spatial diversity and concentration loss.
    """
    B, M, N = A.shape
    
    # 1. Diversity loss: penalize overlap
    if M > 1:
        # (B, M, N) x (B, N, M) -> (B, M, M)
        overlap = torch.einsum('bmn,bkn->bmk', A, A)
        mask = 1.0 - torch.eye(M, device=A.device).unsqueeze(0)
        # Average over B and M*(M-1)
        loss_overlap = (overlap * mask).sum() / (B * M * (M - 1))
    else:
        loss_overlap = torch.tensor(0.0, device=A.device)
        
    # 2. Entropy / Concentration penalty
    # Want to minimize entropy so attention is focused
    entropy = - (A * torch.log(A + 1e-8)).sum(dim=-1) # (B, M)
    loss_ent = entropy.mean()
    
    loss_total = loss_overlap + gamma_ent * loss_ent
    return loss_total, loss_overlap, loss_ent

class PartPrototypeBank(nn.Module):
    """Bank prototype (C, M, d).

    proto_mode : 'ema'      — v1: P[c] = normalize(m*P[c] + (1-m)*mean_batch)
                 'sumcount' — SPARE: S[c] += Σ r, N[c] += count, decay theo epoch,
                              prototype = normalize(S/N)  (kiểu e-means)
    weight_mode: 'gate'      — v1: trọng số slot = sigmoid(gate_logits) (học bằng loss)
                 'ownership' — SPARE: trọng số = eps + Z[c,m], prototype = P_tilde
                               (đã mượn anh em), tính lại bằng refresh_ownership()
    Mặc định ('ema', 'gate') cho kết quả y hệt v1.
    """
    def __init__(self, num_classes, num_slots, dim, proto_mode='ema',
                 weight_mode='gate', own_k0=5.0, own_eps=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.num_slots = num_slots
        self.dim = dim
        self.proto_mode = proto_mode
        self.weight_mode = weight_mode
        self.own_k0 = float(own_k0)
        self.own_eps = float(own_eps)
        self.last_own = None   # dict của lần refresh_ownership gần nhất (để log)

        # Prototype bank P: (C, M, d) — registered as buffer (EMA only, no grad)
        proto = torch.empty(num_classes * num_slots, dim)
        nn.init.orthogonal_(proto)
        self.register_buffer('prototypes', proto.view(num_classes, num_slots, dim))

        # Adaptive gates u: (C, M)
        # Initialize to 0.0, so sigmoid(0.0) = 0.5
        self.gate_logits = nn.Parameter(torch.zeros(num_classes, num_slots))

        # ---- SPARE: thống kê tổng/đếm + kết quả ownership (buffer, có trong ckpt) ----
        self.register_buffer('S', torch.zeros(num_classes, num_slots, dim))
        self.register_buffer('N', torch.zeros(num_classes))
        self.register_buffer('n_distinct', torch.zeros(num_classes))
        self.register_buffer('own_Z', torch.ones(num_classes, num_slots))
        self.register_buffer('own_P', torch.zeros(num_classes, num_slots, dim))
        self.register_buffer('own_has', torch.zeros(num_classes))

    # Checkpoint cũ (v1) không có các buffer SPARE -> giữ giá trị khởi tạo,
    # để load_state_dict(strict=True) vẫn chạy.
    _SPARE_KEYS = ('S', 'N', 'n_distinct', 'own_Z', 'own_P', 'own_has')

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for k in self._SPARE_KEYS:
            if prefix + k not in state_dict:
                state_dict[prefix + k] = getattr(self, k).detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def get_gates(self):
        # a_{c,m} = sigmoid(u_{c,m})
        return torch.sigmoid(self.gate_logits)

    def get_prototypes(self):
        # L2 normalize on d dimension
        return F.normalize(self.prototypes, dim=-1)

    def get_weights_and_prototypes(self):
        """(P, a) dùng trong forward, theo weight_mode."""
        if self.weight_mode == 'ownership':
            base = self.get_prototypes()
            has = (self.own_has > 0.5).view(-1, 1, 1)
            P = torch.where(has, self.own_P, base)
            a = self.own_eps + self.own_Z
            return P, a
        return self.get_prototypes(), self.get_gates()

    # ---------------- SPARE: tổng / đếm ----------------
    @torch.no_grad()
    def decay_sumcount(self, gamma):
        """Quên dần thống kê cũ (gọi 1 lần đầu mỗi epoch). gamma=1 -> không quên."""
        self.S.mul_(gamma)
        self.N.mul_(gamma)

    @torch.no_grad()
    def update_sumcount(self, r_norm, labels):
        """Cộng slot của batch vào S, N rồi đồng bộ prototypes = normalize(S/N)."""
        if r_norm.numel() == 0:
            return
        labels = labels.long()
        self.S.index_add_(0, labels, r_norm.float())
        self.N.index_add_(0, labels, torch.ones_like(labels, dtype=self.N.dtype))
        cs = torch.unique(labels)
        self.prototypes[cs] = F.normalize(self.S[cs] / self.N[cs].clamp(min=1e-6).view(-1, 1, 1), dim=-1)

    @torch.no_grad()
    def set_class_counts(self, counts):
        """counts: dict {lớp: số mẫu thật} hoặc tensor (C,). Dùng cho nhiễu trong Z."""
        if isinstance(counts, dict):
            t = torch.zeros(self.num_classes)
            for c, v in counts.items():
                if 0 <= int(c) < self.num_classes:
                    t[int(c)] = float(v)
            counts = t
        self.n_distinct.copy_(counts.to(self.n_distinct.device).float())

    @torch.no_grad()
    def refresh_ownership(self, sib_candidates=None):
        """Tính lại Z, anh em, P_tilde từ S, N hiện tại (gọi đầu epoch / sau pseudo)."""
        from model.spare import ownership_from_stats
        own = ownership_from_stats(self.S, self.N, n_distinct=self.n_distinct,
                                   k0=self.own_k0, sib_candidates=sib_candidates)
        self.own_Z.copy_(own['Z'])
        self.own_P.copy_(own['P_tilde'])
        self.own_has.copy_(own['has'].float())
        self.last_own = own
        return own

    @torch.no_grad()
    def init_child(self, k, parent, m_star, r_child):
        """Sinh lớp con ở dim k: thừa hưởng tâm cha ở mọi slot trừ m_star,
        slot m_star = trung bình nhóm. r_child: (n, M, d)."""
        n = float(r_child.shape[0])
        if self.N[parent] > 0:
            mu_p = self.S[parent] / self.N[parent]
        else:
            mu_p = F.normalize(self.prototypes[parent], dim=-1)
        mu_child = mu_p.clone()
        mu_child[m_star] = r_child[:, m_star].float().mean(0)
        self.S[k] = mu_child * n
        self.N[k] = n
        self.n_distinct[k] = n
        self.prototypes[k] = F.normalize(mu_child, dim=-1)

    @torch.no_grad()
    def merge_child(self, k, parent):
        """Gộp thống kê lớp con k về lớp cha parent và xoá dim k."""
        self.S[parent].add_(self.S[k])
        self.N[parent].add_(self.N[k])
        self.S[k].zero_()
        self.N[k].zero_()
        self.n_distinct[k].zero_()
        self.own_has[k].zero_()
        self.own_Z[k].fill_(1.0)
        if self.N[parent] > 0:
            self.prototypes[parent] = F.normalize(
                self.S[parent] / self.N[parent].clamp(min=1e-6).view(-1, 1, 1),
                dim=-1,
            )

    def forward(self, r_norm):
        """
        r_norm: (B, M, d)
        Returns:
            g_part: (B, C) normalized part score
            s: (B, C, M) cosine similarities
            a: (C, M) gates (v1) hoặc eps + Z (ownership)
        """
        P, a = self.get_weights_and_prototypes()  # (C, M, d), (C, M)

        # s_{i,c,m} = <r_{i,m}, p_{c,m}>
        # r_norm: (B, M, d), P: (C, M, d) -> s: (B, C, M)
        s = torch.einsum('bmd,cmd->bcm', r_norm, P)
        
        # g_{i,c}^{part} = \sum_m a_{c,m} s_{i,c,m} / (\sum_m a_{c,m} + \epsilon)
        weighted_s = s * a.unsqueeze(0) # (B, C, M)
        numerator = weighted_s.sum(dim=-1) # (B, C)
        denominator = a.sum(dim=-1).unsqueeze(0) + 1e-6 # (1, C)
        
        g_part = numerator / denominator # (B, C)
        
        return g_part, s, a
    @torch.no_grad()
    def update_ema(self, r_norm, labels, momentum=0.99):
        """
        Update known class prototypes using EMA.
        r_norm: (B, M, d)
        labels: (B,)
        """
        P = self.prototypes
        for c in torch.unique(labels):
            mask = (labels == c)
            if mask.sum() == 0:
                continue
            # Centroid of samples in this batch for class c
            r_c = r_norm[mask].mean(dim=0) # (M, d)
            # Update prototype
            P[c] = F.normalize(momentum * P[c] + (1 - momentum) * r_c, dim=-1)
        self.prototypes.copy_(P)

    @torch.no_grad()
    def update_ema_novel(self, r_norm, pseudo_labels, w, threshold=0.7, momentum=0.99, delta_c=None):
        """
        Update novel class prototypes using EMA with confidence filtering.
        r_norm: (B, M, d)
        pseudo_labels: (B,)
        w: (B,) probability confidence [0,1]
        """
        if delta_c is not None:
            threshold = delta_c
        P = self.prototypes
        for c in torch.unique(pseudo_labels):
            mask = (pseudo_labels == c) & (w > threshold)
            if mask.sum() == 0:
                continue
            
            w_c = w[mask].view(-1, 1, 1)  # (N_c, 1, 1)
            r_c = (r_norm[mask] * w_c).sum(dim=0) / (w_c.sum(dim=0) + 1e-6)  # (M, d)
            
            P[c] = F.normalize(momentum * P[c] + (1 - momentum) * r_c, dim=-1)
        self.prototypes.copy_(P)

def compute_fused_ce_loss(g_global, g_part, labels, lambda_part=0.5, tau=0.1,
                            est_adjustment=None):
    """
    Fused CE loss on labeled data.
    est_adjustment: optional (C,) logit-adjust vector (A4: tail bonus).
    None = legacy behavior.
    """
    g_fused = g_global + lambda_part * g_part
    scaled = g_fused / tau
    if est_adjustment is not None:
        scaled = scaled - est_adjustment
    loss_fused = F.cross_entropy(scaled, labels)
    return loss_fused, g_fused

def compute_margin_confidence(g_fused):
    """
    g_fused: (B, C)
    Returns margin confidence conf(x) = top1 - top2
    """
    top2_vals, _ = torch.topk(g_fused, k=2, dim=-1)
    conf = top2_vals[:, 0] - top2_vals[:, 1]
    return conf

def compute_target_capacity(pi_hat, M):
    """
    pi_hat: (C,) estimated class frequencies
    M: int, maximum number of slots
    Returns M_c_target: (C,)
    """
    pi_min = pi_hat.min()
    pi_max = pi_hat.max()
    
    if pi_max <= pi_min:
        return torch.ones_like(pi_hat) * M
    
    log_pi = torch.log(pi_hat + 1e-8)
    log_min = torch.log(pi_min + 1e-8)
    log_max = torch.log(pi_max + 1e-8)
    
    ratio = (log_pi - log_min) / (log_max - log_min + 1e-8)
    M_c = 1.0 + (M - 1.0) * ratio
    return torch.clamp(M_c, 1.0, float(M))

def compute_dist_adaptive_gate_loss(a, M_c_target):
    """
    a: (C, M) gates
    M_c_target: (C,)
    """
    gate_sum = a.sum(dim=-1) # (C,)
    loss_dist_gate = F.mse_loss(gate_sum, M_c_target)
    return loss_dist_gate

def compute_gate_reg_loss(a, M_min=1.0, lambda_bound=0.05):
    """
    Regularize gates to be binary and maintain lower bound.
    """
    # 1. Binarization loss: sum a(1-a)
    loss_bin = (a * (1 - a)).mean()
    
    # 2. Lower-bound penalty: max(0, M_min - sum a)
    gate_sum = a.sum(dim=-1) # (C,)
    loss_bound = F.relu(M_min - gate_sum).mean()
    
    loss_gate = loss_bin + lambda_bound * loss_bound
    return loss_gate, loss_bin, loss_bound
