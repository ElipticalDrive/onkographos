# Gaussian-JEPA Pretraining

Also called: Gaussian Joint-Embedding Predictive Architecture, Gaussian-JEPA, Joint-Embedding Predictive Learning for 3D Gaussian Splats

## Overview
Gaussian-JEPA is a self-supervised pretraining method for 3D Gaussian assets that predicts latent features of masked target blocks from shared context, using joint-embedding predictive learning to avoid raw-attribute reconstruction [S1, unofficial]. It sets itself apart from Gaussian-MAE by predicting latent representations instead of reconstructing Gaussian parameters, and from contrastive methods by explicitly supervising missing spatial content through latent prediction of held-out blocks [S1, unofficial]. It builds on [Momentum-GS](6553-momentum-gs.md) by providing a robust, object-level feature representation that is consistent across stochastic resampling, which serves as a foundation for downstream tasks like shape completion and segmentation.

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D Gaussian asset $X$ represented as a set of anisotropic primitives with 14 parameters each: centroids $C$ (3), opacity $O$ (1), scales $S$ (3), rotation quaternions $R$ (4), and DC spherical-harmonic coefficients $SH$ (3) [S1, unofficial].
*   **Output:** Frozen feature representations of Gaussian tokens that capture geometric and appearance information, optimized via a joint-embedding predictive objective [S1, unofficial].

**Data Structures and Layout:**
1.  **Gaussian Primitive Vector:** 14-dimensional vector per primitive [S1, unofficial].
2.  **Token Group:** A set of $k=32$ primitives centered around a Farthest Point Sampling (FPS)-selected centroid [S1, unofficial].
3.  **Token Sequence:** $T \in \mathbb{R}^{n \times D}$, where $n=64$ is the number of token groups and $D=384$ is the feature dimension [S1, unofficial].
4.  **Context:** $T_C \in \mathbb{R}^{(n-n_t) \times D}$, the tokens not assigned to any target block [S1, unofficial].
5.  **Target Blocks:** $\{B_m\}_{m=1}^M$, non-overlapping sets of token indices [S1, unofficial].

**Preprocessing:**
1.  Sample $p=1,024$ distinct primitives from an 8,192-entry buffer with replacement [S1, unofficial].
2.  Center centroids and divide by maximum radius to fit in a unit sphere [S1, unofficial].
3.  Map opacity logits through sigmoid to $[-1, 1]$ [S1, unofficial].
4.  Exponentiate log-scales, center, and normalize in 3D attribute space [S1, unofficial].
5.  Normalize rotation quaternions to unit length and sign-canonicalize by the first component [S1, unofficial].
6.  Multiply DC coefficients by spherical-harmonic constant, clip to $[-0.5, 0.5]$, and scale by $\sqrt{2/3}$ [S1, unofficial].

**Tokenization:**
1.  Compute centroids $C'$ of the sampled primitives [S1, unofficial].
2.  Select $n=64$ centers $U$ using Farthest Point Sampling (FPS) on $C'$ [S1, unofficial].
3.  For each center $u_i$, gather $k=32$ neighbors $I_i$ using hard KNN based on centroid distance [S1, unofficial].
4.  Express neighborhood centroids relative to the group center $u_i$ [S1, unofficial].
5.  Apply tokenizer $\psi$:
    *   Pointwise MLP: $14 \to 128 \to 256$ with BatchNorm and ReLU [S1, unofficial].
    *   Max pooling over the $k$ primitives to get a group descriptor [S1, unofficial].
    *   Concatenate descriptor with each local feature [S1, unofficial].
    *   Pointwise MLP: $512 \to 512 \to 384$ with BatchNorm and ReLU [S1, unofficial].
    *   Max pooling to produce one $384$-D token $t_i$ per group [S1, unofficial].
6.  Assemble $T = [t_1, \dots, t_n]$ [S1, unofficial].
7.  Embed centers $U$ using MLP $\rho$ ($3 \to 128 \to 384$) for positional embeddings [S1, unofficial].

**Multi-Scale Target Sampling:**
1.  Define schedule $s = [s_1, \dots, s_M]$ with $s_1 \ge \dots \ge s_M$ and total budget $n_t = \sum s_m$ [S1, unofficial]. Default: $M=4, s=[11, 9, 7, 5]$ [S1, unofficial].
2.  Initialize available indices $A_0 = \{1, \dots, n\}$ [S1, unofficial].
3.  For $m = 1$ to $M$:
    *   Select anchor $a_m$ uniformly from $A_{m-1}$ [S1, unofficial].
    *   Select $s_m$ nearest available centers $B_m$ to $a_m$ [S1, unofficial].
    *   Update $A_m = A_{m-1} \setminus B_m$ [S1, unofficial].
4.  Context indices $C = A_M$ [S1, unofficial].
    *   *Pitfall:* Non-overlap applies only to token-center indices. Because KNN neighborhoods are formed independently around different centers, context and target tokens may share underlying Gaussian primitives; the construction does not impose primitive-level disjointness [S1, unofficial].

**Training Loop:**
1.  **Online Encoder:** Process context $T_C$ with online encoder $f_\theta$ to get $Z_C = f_\theta(T_C, \rho(U_C)) \in \mathbb{R}^{B \times (n-n_t) \times D}$ [S1, unofficial].
2.  **EMA Encoder:** For each block $m$, process full token field $T$ with EMA encoder $f_\xi$ to get $H_m^\xi = f_\xi(T, \rho(U)) \in \mathbb{R}^{B \times n \times D}$ [S1, unofficial].
3.  **Target Selection:** Select target features $Z_m^\xi = H_m^\xi[B_m] \in \mathbb{R}^{B \times s_m \times D}$ [S1, unofficial].
4.  **Context Projection:** Map $Z_C$ to predictor width $D_p$: $Z_C' = W_p Z_C$ [S1, unofficial].
5.  **Prediction:**
    *   Create learned query $q \in \mathbb{R}^{D_p}$, repeat $s_m$ times: $Q_m = \mathbf{1}_{s_m} q^T$ [S1, unofficial].
    *   Concatenate context and queries: $[Z_C'; Q_m]$ [S1, unofficial].
    *   Embed positions: $\Pi_m = [\rho_\phi(U_C); \rho_\phi(U_{B_m})]$ where $\rho_\phi$ is $3 \to 128 \to D_p$ MLP [S1, unofficial].
    *   Pass through Transformer predictor $h_\phi$ [S1, unofficial].
    *   Retain final $s_m$ query outputs $V_m \in \mathbb{R}^{s_m \times D_p}$ [S1, unofficial].
    *   Apply linear heads $r_b$ ($D_p \to D$) for $b \in \{\text{geo, app}\}$ to get predictions $\hat{Z}_m^b \in \mathbb{R}^{s_m \times D}$ [S1, unofficial].
6.  **Target Projections:**
    *   For each $Z_m^\xi$, apply two independent MLP projectors $g_b$ ($D \to D \to D$, GELU) to get $Y_m^b$ [S1, unofficial].
    *   Detach and normalize: $Z_m^b = \text{LN}(\text{sg}(Y_m^b))$ [S1, unofficial].
7.  **Loss Computation:**
    *   **Prediction Loss:** $L_{\text{pred}} = \frac{1}{M} \sum_{m=1}^M \sum_{b \in \{\text{geo, app}\}} \text{SmoothL1}(\hat{Z}_m^b, Z_m^b)$ [S1, unofficial].
    *   **Grounding Loss:**
        *   Concatenate all $Y^b$ across batch and blocks to $Y^b \in \mathbb{R}^{L_t \times D}$ [S1, unofficial].
        *   Compute regularization $R_{\text{vis}}(Y^b)$:
            *   Centering: $R_{\text{center}} = \frac{1}{D} \|\mu_b\|^2$, where $\mu_b = \frac{1}{L_t} \sum_i Y_i^b$ [S1, unofficial].
            *   Scaling: $R_{\text{scale}} = \frac{1}{D} \sum_j (\sigma_{jb} - 1)^2$, where $\sigma_{jb} = \frac{\|Y_{:,j}^b\|_2}{\sqrt{L_t + \epsilon}}$ [S1, unofficial].
            *   Sliced-Wasserstein: $R_{\text{shape}} = \frac{1}{L_t K} \sum_t \sum_k (P_{ik}^t - q_i)^2$, where $K=256$ random directions, $q_i = \Phi^{-1}(i/(L_t+1))$, and $P_{ik}^t$ are sorted projections [S1, unofficial].
            *   $R_{\text{vis}}(Y^b) = R_{\text{center}} + R_{\text{scale}} + R_{\text{shape}}$ [S1, unofficial].
        *   Cross-covariance: $Y_e^b = Y^b - \text{mean}(Y^b)$, $\Gamma = \frac{1}{D} (Y_e^{\text{geo}})^T Y_e^{\text{app}}$, $L_{\text{cross}} = \|\Gamma\|_F^2 / D$ [S1, unofficial].
        *   $L_{\text{ground}} = R_{\text{vis}}(Y^{\text{geo}}) + R_{\text{vis}}(Y^{\text{app}}) + L_{\text{cross}}$ [S1, unofficial].
    *   **Total Loss:** $L = L_{\text{pred}} + \lambda L_{\text{ground}}$ with $\lambda = 0.1$ [S1, unofficial].
8.  **Update:**
    *   Update online encoder, predictor, heads, and projectors using $L$ [S1, unofficial].
    *   Update EMA encoder: $\xi \leftarrow \tau \xi + (1-\tau) \theta$ [S1, unofficial].

**Parameters:**
*   $n=64$ token centers, $k=32$ neighbors, $p=1,024$ sampled Gaussians [S1, unofficial].
*   $M=4$ target blocks, schedule $s=[11, 9, 7, 5]$, effective mask ratio $0.5$ [S1, unofficial].
*   Encoders: 12 layers, width 384, 6 heads, drop path 0.1 [S1, unofficial].
*   Predictor: 4 layers, width 192, 6 heads [S1, unofficial].
*   EMA momentum: $0.996$ to $0.9999$ [S1, unofficial].
*   SWD projections: $K=256$, loss weight $\lambda=0.1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def farthest_point_sample(points, n_centers):
    """Standard FPS on (B, P, 3) points. Returns (B, n_centers) indices."""
    B, P, _ = points.shape
    centroids = torch.zeros(B, n_centers, device=points.device, dtype=torch.long)
    dist = torch.ones(B, P, device=points.device) * 1e10
    rand_idx = torch.randint(P, (B,), device=points.device)
    centroids[:, 0] = rand_idx
    for i in range(1, n_centers):
        p = points[torch.arange(B), centroids[:, i-1]]
        dist_i = torch.norm(points - p.unsqueeze(1), dim=2)
        dist = torch.minimum(dist, dist_i)
        centroids[:, i] = torch.argmax(dist, dim=1)
    return centroids

def knn(points, centers, k):
    """Hard KNN. points: (P, 3), centers: (N, 3). Returns (N, k) indices."""
    dist = torch.cdist(centers, points)
    _, idx = torch.topk(dist, k, dim=1, largest=False)
    return idx

class Encoder(nn.Module):
    def __init__(self, depth, width, heads):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=width, nhead=heads, batch_first=True)
            for _ in range(depth)
        ])
    def forward(self, x, pos):
        x = x + pos
        for layer in self.layers:
            x = layer(x)
        return x

class TransformerPredictor(nn.Module):
    def __init__(self, depth, width, heads):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=width, nhead=heads, batch_first=True)
            for _ in range(depth)
        ])
    def forward(self, x, pos):
        x = x + pos
        for layer in self.layers:
            x = layer(x)
        return x

class GaussianJEPA:
    def __init__(self, n=64, k=32, p=1024, M=4, s=[11, 9, 7, 5], D=384, Dp=192):
        self.n, self.k, self.p = n, k, p
        self.M, self.s = M, s
        self.D, self.Dp = D, Dp
        self.nt = sum(s)
        self.online_encoder = Encoder(12, D, 6)
        self.ema_encoder = Encoder(12, D, 6)
        self.ema_momentum = 0.996
        self.context_proj = nn.Linear(D, Dp)
        self.pos_embed_centers = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, Dp))
        self.predictor = TransformerPredictor(4, Dp, 6)
        self.head_geo = nn.Linear(Dp, D)
        self.head_app = nn.Linear(Dp, D)
        self.proj_geo = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        self.proj_app = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        self.query = nn.Parameter(torch.randn(1, 1, Dp))
        self.tokenizer_mlp1 = nn.Sequential(nn.Linear(14, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 256))
        self.tokenizer_mlp2 = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, D))

    def preprocess(self, X):
        centroids = X[:, :3]
        max_r = torch.norm(centroids, dim=1).max()
        centroids = (centroids - centroids.mean(dim=0)) / max_r
        X[:, :3] = centroids
        X[:, 3:4] = torch.sigmoid(X[:, 3:4]) * 2 - 1
        scales = torch.exp(X[:, 4:7])
        scales = (scales - scales.mean(dim=0)) / (scales.norm(dim=0) + 1e-6)
        X[:, 4:7] = scales
        quats = X[:, 7:11]
        quats = quats / quats.norm(dim=1, keepdim=True)
        quats = torch.where(quats[:, 0:1] < 0, -quats, quats)
        X[:, 7:11] = quats
        dc = torch.clamp(X[:, 11:14], -0.5, 0.5) * torch.sqrt(torch.tensor(2.0/3.0))
        X[:, 11:14] = dc
        return X

    def tokenize(self, X):
        centroids = X[:, :3]
        centers_idx = farthest_point_sample(centroids.unsqueeze(0), self.n).squeeze(0)
        centers = centroids[centers_idx]
        neighbor_idx = knn(centroids, centers, self.k)
        tokens, pos_embeds = [], []
        for i in range(self.n):
            idx = neighbor_idx[i]
            group = X[idx]
            rel_cent = group[:, :3] - centers[i]
            local = torch.cat([rel_cent, group[:, 3:]], dim=1)
            h = F.relu(self.tokenizer_mlp1(local))
            desc = h.max(dim=0, keepdim=True)[0]
            h = torch.cat([h, desc.expand(self.k, -1)], dim=1)
            h = F.relu(self.tokenizer_mlp2(h))
            tokens.append(h.max(dim=0)[0])
            pos_embeds.append(self.pos_embed_centers(centers[i]))
        return torch.stack(tokens), torch.stack(pos_embeds)

    def compute_r_vis(self, Y):
        D, Lt = Y.shape[1], Y.shape[0]
        eps = 1e-6
        mu = Y.mean(dim=0)
        R_center = (1.0 / D) * mu.norm()**2
        Y_c = Y - mu
        sigma = Y_c.norm(dim=0) / torch.sqrt(torch.tensor(Lt + eps))
        R_scale = (1.0 / D) * ((sigma - 1)**2).sum()
        K = 256
        dirs = torch.randn(K, D, device=Y.device)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        proj = Y @ dirs.t()
        sorted_proj, _ = torch.sort(proj, dim=0)
        i = torch.arange(1, Lt + 1, device=Y.device).float()
        q = torch.erfinv(2 * (i / (Lt + 1)) - 1) * torch.sqrt(torch.tensor(2.0))
        R_shape = (1.0 / (Lt * K)) * ((sorted_proj - q.unsqueeze(1))**2).sum()
        return R_center + R_scale + R_shape

    def forward(self, X, B):
        X = self.preprocess(X)
        T, P = self.tokenize(X)
        available = list(range(self.n))
        target_indices, context_indices = [], []
        for m in range(self.M):
            anchor = torch.randint(len(available), (1,)).item()
            dists = torch.norm(P[available] - P[anchor], dim=1)
            _, top = torch.topk(dists, self.s[m], largest=False)
            sel = [available[i] for i in top]
            target_indices.append(sel)
            for idx in sel:
                available.remove(idx)
        context_indices = available
        Z_C = self.online_encoder(T[context_indices], self.pos_embed_centers(P[context_indices]))
        Z_full_ema = self.ema_encoder(T, P)
        Z_C_proj = self.context_proj(Z_C)
        losses = []
        all_Y_geo, all_Y_app = [], []
        for m in range(self.M):
            s_m = self.s[m]
            idx_m = target_indices[m]
            Z_m_ema = Z_full_ema[:, idx_m, :]
            Q_m = self.query.expand(B, s_m, -1)
            P_C = self.pos_embed_centers(P[context_indices])
            P_m = self.pos_embed_centers(P[idx_m])
            Pi_m = torch.cat([P_C, P_m], dim=0)
            seq = torch.cat([Z_C_proj, Q_m], dim=1)
            V_m = self.predictor(seq, Pi_m)[:, -s_m:, :]
            Z_hat_geo = self.head_geo(V_m)
            Z_hat_app = self.head_app(V_m)
            Y_geo = self.proj_geo(Z_m_ema)
            Y_app = self.proj_app(Z_m_ema)
            Z_geo = F.layer_norm(torch.detach(Y_geo), [self.D])
            Z_app = F.layer_norm(torch.detach(Y_app), [self.D])
            losses.append(F.smooth_l1_loss(Z_hat_geo, Z_geo) + F.smooth_l1_loss(Z_hat_app, Z_app))
            all_Y_geo.append(Y_geo)
            all_Y_app.append(Y_app)
        L_pred = sum(losses) / self.M
        Y_geo_cat = torch.cat(all_Y_geo, dim=1).view(-1, self.D)
        Y_app_cat = torch.cat(all_Y_app, dim=1).view(-1, self.D)
        R_geo = self.compute_r_vis(Y_geo_cat)
        R_app = self.compute_r_vis(Y_app_cat)
        Y_geo_c = Y_geo_cat - Y_geo_cat.mean(dim=0, keepdim=True)
        Y_app_c = Y_app_cat - Y_app_cat.mean(dim=0, keepdim=True)
        Gamma = (1.0 / self.D) * (Y_geo_c.t() @ Y_app_c)
        L_cross = Gamma.norm(p='fro')**2 / self.D
        L_ground = R_geo + R_app + L_cross
        return L_pred + 0.1 * L_ground

    def update_ema(self):
        for ema_p, p in zip(self.ema_encoder.parameters(), self.online_encoder.parameters()):
            ema_p.data = self.ema_momentum * ema_p.data + (1 - self.ema_momentum) * p.data
```

## Operating characteristics
*   **Time Complexity:** Pretraining step time is 21.9% higher than Gaussian-MAE due to the blockwise target pathway [S1, unofficial].
*   **Memory Complexity:** Peak allocated memory is 48.6% higher than Gaussian-MAE [S1, unofficial].
*   **Performance:** On ModelNet40-GS, it reduces relative embedding drift from 0.3400 to 0.2594 (23.7% reduction) and improves R@5 from 98.89% to 99.36% [S1, unofficial]. At 55% missing groups, it gains 20.02, 26.26, and 26.81 percentage points in R@1, R@5, and R@10 over Gaussian-MAE [S1, unofficial]. On ShapeNet55-GS, it reduces Chamfer Distance by 7.4% and improves F1% by 0.80 percentage points [S1, unofficial].
*   **Strengths:** More consistent across resampled inputs, retains more instance information under partial observations, better supports Gaussian completion [S1, unofficial].
*   **Limitations:** Higher pretraining cost (time and memory) compared to reconstruction-based methods [S1, unofficial].

## Background
Gaussian-JEPA was introduced by [S1, unofficial] as a self-supervised learning method for 3D Gaussian assets. It adapts the Joint-Embedding Predictive Architecture (JEPA) principle to Gaussian tokens, addressing the challenges of stochastic fixed-budget resampling and coupled attributes. It builds on the observation that contrastive learning depends on augmentations and global agreement, while reconstruction methods tie targets to specific samples [S1, unofficial].

## Sources
[S1] Gaussian-JEPA: Joint-Embedding Predictive Learning for 3D Gaussian Splats, https://arxiv.org/abs/2608.15651v1, fetched 2026-10-26 (unofficial)
