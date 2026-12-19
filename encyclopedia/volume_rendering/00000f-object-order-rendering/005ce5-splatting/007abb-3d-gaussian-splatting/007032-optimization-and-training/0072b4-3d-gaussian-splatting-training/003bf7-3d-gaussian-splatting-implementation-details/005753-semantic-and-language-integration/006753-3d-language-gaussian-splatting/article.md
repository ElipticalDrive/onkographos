# 3D Language Gaussian Splatting

Also called: LangSplat

## Overview
3D Language Gaussian Splatting (LangSplat) constructs a 3D language field using 3D Gaussians to enable precise, efficient open-vocabulary querying in 3D spaces [S1]. It addresses the imprecise object boundaries and slow rendering speeds of NeRF-based methods like LERF by leveraging tile-based splatting and hierarchical semantic supervision from SAM [S1]. Unlike its siblings that may use direct high-dimensional embedding storage or auxiliary DINO features, LangSplat employs a scene-specific autoencoder to compress CLIP embeddings into a low-dimensional latent space, significantly reducing memory overhead while maintaining multi-view consistency [S1].

## How it works
**Inputs:** A set of $T$ multi-view images $\{I_t\}_{t=1}^T$ of a 3D scene [S1].
**Outputs:** A set of 3D language Gaussians $\mathcal{G}$, each parameterized by position $\mu$, covariance $\Sigma$, opacity $\alpha$, color $c$, and three latent language embeddings $\{f^s, f^p, f^w\}$ corresponding to subpart, part, and whole semantic levels [S1]. A trained scene-specific autoencoder (Encoder $E$, Decoder $\Psi$) [S1].

**Data Structures:**
1.  **3D Language Gaussian $G_i$:**
    *   $\mu_i$: Mean position [S1].
    *   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix [S1].
    *   $\alpha_i \in [0, 1]$: Opacity [S1].
    *   $c_i$: Color (RGB) [S1].
    *   $f^s_i, f^p_i, f^w_i \in \mathbb{R}^d$: Latent language embeddings for subpart, part, and whole levels [S1].
2.  **Autoencoder:**
    *   Encoder $E: \mathbb{R}^D \to \mathbb{R}^d$ [S1].
    *   Decoder $\Psi: \mathbb{R}^d \to \mathbb{R}^D$ [S1].

**Steps:**
1.  **Hierarchical Semantic Extraction:**
    For each input image $I_t$:
    a.  Feed a regular grid of $32 \times 32$ point prompts into the Segment Anything Model (SAM) to obtain initial mask sets $\{M^0_s, M^0_p, M^0_w\}$ for subpart, part, and whole levels [S1].
    b.  Filter redundant masks in each set based on predicted IoU score, stability score, and overlap rate [S1].
    c.  Perform comprehensive full-image segmentation for each filtered mask set to generate three segmentation maps: $M^s_t, M^p_t, M^w_t$ [S1].
    d.  Extract CLIP image embeddings for each segmented region using the CLIP image encoder $V$:
        $$ L^l_t(v) = V(I_t \odot M^l(v)), \quad l \in \{s, p, w\} $$
        where $M^l(v)$ is the mask region pixel $v$ belongs to at semantic level $l$, and $\odot$ denotes element-wise multiplication (masking) [S1].

2.  **Scene-Specific Autoencoder Training:**
    a.  Train a lightweight autoencoder to map high-dimensional CLIP features to a low-dimensional latent space [S1].
    b.  The encoder $E$ maps $L^l_t(v) \in \mathbb{R}^D$ to $H^l_t(v) = E(L^l_t(v)) \in \mathbb{R}^d$ [S1].
    c.  The decoder $\Psi$ reconstructs the original embeddings from the latent representation [S1].
    d.  Optimize the autoencoder using the loss:
        $$ \mathcal{L}_{ae} = \sum_{l \in \{s,p,w\}} \sum_{t=1}^T d_{ae}(\Psi(E(L^l_t(v))), L^l_t(v)) $$
        where $d_{ae}$ combines L1 distance and cosine distance loss [S1].
    e.  Transform all training CLIP embeddings $\{L^l_t\}$ into scene-specific latent features $\{H^l_t\}$ using the trained encoder $E$ [S1].

3.  **3D Language Gaussian Initialization and Optimization:**
    a.  Initialize 3D Gaussians [S1]. Augment each Gaussian $G_i$ with three latent language embeddings $\{f^s_i, f^p_i, f^w_i\}$ initialized from the projected latent features $H^l_t$ [S1].
    b.  Render the 3D language scene to 2D using tile-based rasterization [S1]. For a pixel $v$ and semantic level $l$, the rendered language embedding $F^l(v)$ is:
        $$ F^l(v) = \sum_{i \in \mathcal{N}} f^l_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
        where $\mathcal{N}$ is the set of Gaussians in the tile, $\alpha_i$ is the opacity, and the product term represents transmittance [S1].
    c.  Optimize the Gaussian parameters (including $f^l_i$) by minimizing the language loss:
        $$ \mathcal{L}_{lang} = \sum_{l \in \{s,p,w\}} \sum_{t=1}^T d_{lang}(F^l_t(v), H^l_t(v)) $$
        where $d_{lang}$ is a distance function (typically cosine or L1) between the rendered latent feature and the target latent feature $H^l_t(v)$ [S1].

4.  **Inference and Querying:**
    a.  Render the language embeddings $F^l$ from the optimized 3D Gaussians to 2D [S1].
    b.  Decode the rendered latent features back to CLIP space using the trained decoder: $\hat{L}^l = \Psi(F^l) \in \mathbb{R}^D$ [S1].
    c.  For a text query, compute the CLIP text embedding $\phi_{qry}$ [S1].
    d.  Compute the relevancy score for each pixel/point [S1]. Let $\phi_{img}$ be the decoded CLIP embedding and $\phi_{canon}$ be the CLIP embedding of a predefined canonical phrase (e.g., "object", "things", "stuff", "texture") [S1]. The relevancy score is:
        $$ \text{score} = \min_i \frac{\exp(\phi_{img} \cdot \phi_{qry})}{\exp(\phi_{img} \cdot \phi_{qry}) + \exp(\phi_{img} \cdot \phi_{canon})} $$
        where $\phi_i^{canon}$ indexes the canonical phrases [S1].
    e.  Select the semantic level ($s, p, w$) that yields the highest relevancy score for the query [S1].
    f.  **3D Object Localization:** Choose the 3D point with the highest relevance score [S1].
    g.  **3D Semantic Segmentation:** Filter out points with relevancy scores lower than a chosen threshold and predict object masks with the remaining regions [S1].

**Formulas:**
*   $G(x) = \exp(-\frac{1}{2}(x-\mu)^T \Sigma^{-1}(x-\mu))$: 3D Gaussian function where $\mu$ is mean and $\Sigma$ is covariance matrix [S1].
*   $L^l_t(v) = V(I_t \odot M^l(v))$: CLIP feature extraction for mask $M^l(v)$ at level $l$ [S1].
*   $\mathcal{L}_{ae} = \sum_{l \in \{s,p,w\}} \sum_{t=1}^T d_{ae}(\Psi(E(L^l_t(v))), L^l_t(v))$: Autoencoder reconstruction loss using L1 and cosine distance [S1].
*   $F^l(v) = \sum_{i \in \mathcal{N}} f^l_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)$: Tile-based splatting rendering of language features [S1].
*   $\mathcal{L}_{lang} = \sum_{l \in \{s,p,w\}} \sum_{t=1}^T d_{lang}(F^l_t(v), H^l_t(v))$: Language supervision loss between rendered and target latent features [S1].

**Parameters:**
*   $D=512$: Dimension of the CLIP embedding space [S1].
*   $d=3$: Dimension of the scene-specific latent space, chosen for excellent model efficiency and accuracy [S1].
*   $\phi_{canon}$: CLIP embeddings of predefined canonical phrases chosen from 'object', 'things', 'stuff', and 'texture' [S1].

**Edge Cases and Pitfalls:**
*   Directly learning 512-dimensional CLIP features increases memory requirements for storing 3D Gaussians by over 35 times compared to RGB colors without spherical harmonics, leading to L1 cache memory exhaustion [S1].
*   The method relies on SAM for initial mask generation; poor segmentation quality can propagate errors into the latent space [S1].
*   Performance is limited to the three predefined semantic scales (subpart, part, whole) during training, requiring level selection at inference [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LangSplat:
    def __init__(self, d_latent: int = 3, d_clip: int = 512):
        self.d_latent = d_latent
        self.d_clip = d_clip
        # Encoder E maps D-dimensional CLIP features to latent space d [S1]
        self.encoder = nn.Sequential(nn.Linear(d_clip, 256), nn.ReLU(), nn.Linear(256, d_latent))
        # Decoder Ψ reconstructs original CLIP embeddings [S1]
        self.decoder = nn.Sequential(nn.Linear(d_latent, 256), nn.ReLU(), nn.Linear(256, d_clip))
        self.gaussians = None
        self.autoencoder_trained = False

    def train_autoencoder(self, clip_embeddings: torch.Tensor):
        """Train scene-specific autoencoder on CLIP embeddings [S1]."""
        optimizer = torch.optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=1e-3)
        flat_embs = clip_embeddings.view(-1, self.d_clip)
        for epoch in range(100):
            latent = self.encoder(flat_embs)
            recon = self.decoder(latent)
            # d_ae combines L1 and cosine distance loss [S1]
            l1_loss = F.l1_loss(recon, flat_embs)
            cosine_loss = 1 - F.cosine_similarity(recon, flat_embs, dim=1).mean()
            loss = l1_loss + cosine_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.autoencoder_trained = True

    def get_target_latents(self, clip_embeddings: torch.Tensor) -> torch.Tensor:
        """Transform CLIP embeddings to scene-specific latent features using trained encoder E [S1]."""
        if not self.autoencoder_trained:
            raise RuntimeError("Autoencoder not trained")
        flat_embs = clip_embeddings.view(-1, self.d_clip)
        return self.encoder(flat_embs).view_as(clip_embeddings)

    def render_language(self, gaussians, camera_params) -> torch.Tensor:
        # Tile-based rasterization of 3D Gaussians to 2D image plane [S1].
        # Computes F^l(v) = sum_{i in N} f_i^l * alpha_i * prod_{j<i} (1 - alpha_j) for each level l.
        # Returns tensor of shape (H, W, 3, d_latent). Not given in the sources.
        pass

    def optimize_gaussians(self, images, masks, camera_params, target_latents):
        """Optimize Gaussian parameters by minimizing language loss [S1]."""
        optimizer = torch.optim.Adam(self.gaussians.parameters(), lr=1e-4)
        for step in range(10000):
            rendered_latents = self.render_language(self.gaussians, camera_params)
            lang_loss = 0
            for l in range(3):
                mask = masks[:, l]
                rendered = rendered_latents[:, l]
                target = target_latents[:, l]
                if mask.any():
                    # d_lang is a distance function for 3D Language Gaussians [S1]
                    lang_loss += F.l1_loss(rendered[mask], target[mask])
            optimizer.zero_grad()
            lang_loss.backward()
            optimizer.step()

    def query(self, text_query_emb: torch.Tensor, rendered_latents_3d: torch.Tensor):
        """Compute relevancy scores for open-vocabulary querying [S1]."""
        canonical_phrases = ["object", "things", "stuff", "texture"]
        # Standard CLIP text encoder [G]
        canon_embs = [torch.randn(self.d_clip) for _ in canonical_phrases]
        decoded_latents = self.decoder(rendered_latents_3d)
        scores = []
        for l in range(3):
            point_embs = decoded_latents[:, l]
            sim_query = (point_embs * text_query_emb).sum(dim=1)
            canon_sims = torch.stack([(point_embs * c).sum(dim=1) for c in canon_embs])
            ratios = []
            for c_sim in canon_sims:
                # score = min_i exp(ϕ_img · ϕ_qry) / (exp(ϕ_img · ϕ_qry) + exp(ϕ_img · ϕ_canon)) [S1]
                ratio = torch.exp(sim_query) / (torch.exp(sim_query) + torch.exp(c_sim))
                ratios.append(ratio)
            level_score = torch.min(torch.stack(ratios), dim=0)[0]
            scores.append(level_score)
        scores_tensor = torch.stack(scores)
        best_level_idx = torch.argmax(scores_tensor, dim=0)
        best_scores = torch.gather(scores_tensor, 0, best_level_idx.unsqueeze(0)).squeeze(0)
        return best_scores, best_level_idx
```

## Operating characteristics
*   **Memory:** Significantly reduced compared to direct CLIP storage. Storing 512-dimensional CLIP features increases memory requirements by over 35 times compared to RGB colors (without spherical harmonics), leading to L1 cache exhaustion [S1]. LangSplat uses a latent dimension $d=3$, drastically lowering this cost [S1].
*   **Speed:** 199x faster than LERF at 1440x1080 resolution [S1]. This efficiency comes from tile-based splatting instead of volume rendering [S1].
*   **Accuracy:** 
    *   Localization accuracy on LERF dataset: LangSplat 84.3% overall vs LERF 73.6% vs LSeg 21.1% [S1].
    *   3D semantic segmentation IoU on LERF dataset: LangSplat 51.4% overall vs LERF 37.4% vs LSeg 16.6% [S1].
*   **Strengths:** Precise object boundaries, efficient rendering, open-vocabulary querying, no need for DINO regularization [S1].
*   **Limitations:** Requires SAM for initial mask generation; performance depends on the quality of the autoencoder reconstruction; limited to predefined semantic levels (subpart, part, whole) during training [S1].

## Background
LangSplat was introduced in 2024 by Wang et al. [S1]. It builds on the principles of 3D Gaussian Splatting and addresses limitations in NeRF-based language fields like LERF, which suffer from imprecise features and slow rendering [S1]. It incorporates hierarchical semantics from SAM and uses a scene-specific autoencoder to compress CLIP embeddings [S1].

## Sources
[S1] LangSplat: 3D Language Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.01895, fetched 2026-10-26
