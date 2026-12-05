# SAX-NeRF

Also called: Neural Attenuation Fields, NAF, Structure-Aware X-ray Neural Radiodensity Fields
## Overview
SAX-NeRF is a neural field method for sparse-view Cone-Beam CT (CBCT) reconstruction that models the 3D volume as a continuous radiodensity field [S1, unofficial]. It solves the problem of reconstructing high-quality 3D volumes from a limited number of 2D X-ray projections, addressing sparse-view artifacts like floaters and aliasing [S1, unofficial]. Unlike standard RGB NeRF methods that predict view-dependent color and density, SAX-NeRF models a view-independent radiodensity field $\rho(\mathbf{x})$ and uses a Line Segment-based Transformer (Lineformer) with a Masked Local-Global (MLG) ray sampling strategy to capture 2D and 3D structural dependencies in X-ray imaging [S2].
## How it works
**Inputs:** $K$ 2D X-ray projections with known camera extrinsics and intrinsics [S2].
**Outputs:** A trained Lineformer network $\mathcal{F}_{\Theta_L}$ representing the radiodensity field $\rho(\mathbf{x})$ [S2].

**Data Structures:**
The core architecture is the Lineformer, a neural network backbone [S2]. Its basic unit is the Line Segment-based Attention Block (LSAB), which contains a fully connected (fc) layer, two layer normalization (LN) layers, a feed-forward network (FFN), and a Line Segment-based Multi-head Self-Attention (LS-MSA) module [S2]. The LS-MSA splits learnable weight matrices $W_{Q_i}, W_{K_i}, W_{V_i} \in \mathbb{R}^{C \times C}$ into $k$ heads along the channel dimension to compute attention over sampled points [S2].

**Steps:**
1. **Ray Sampling:** Use the Masked Local-Global (MLG) strategy to sample a batch of X-rays $\mathbf{R}$ landing on the 2D projections for training [S2].
2. **Point Sampling:** For each X-ray $\mathbf{r} \in \mathbf{R}$, sample $N$ point positions $\mathbf{P} = \{\mathbf{p}_1, \dots, \mathbf{p}_N\} \in \mathbb{R}^{N \times 3}$ along the ray segment between near and far bounds $t_n$ and $t_f$ [S2].
3. **Radiodensity Prediction:** Feed the point positions $\mathbf{P}$ into the Lineformer to produce the radiodensity values $\mathbf{D}$ [S2].
4. **Differentiable Rendering:** Compute the predicted intensity $I_{pred}$ by integrating the predicted radiodensity along the ray using the Beer-Lambert law [S2].
5. **Optimization:** Update the Lineformer weights $\Theta_L$ by minimizing the difference between $I_{pred}$ and the ground-truth projection intensity $I_{gt}$ [S2].

**Formulas:**
* Radiodensity field mapping: $\mathcal{F}_{\Theta_L}: (x, y, z) \rightarrow \rho$, where $\mathcal{F}_{\Theta_L}$ is the Lineformer with weights $\Theta_L$ and $\rho \in \mathbb{R}$ is the radiodensity [S2].
* Ground-truth intensity (Beer-Lambert law): $I_{gt}(\mathbf{r}) = I_0 \cdot \exp\left(-\int_{t_n}^{t_f} \rho(\mathbf{r}(t)) \, dt\right)$, where $I_0$ is the initial X-ray intensity, $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ is the ray equation, and $t_n, t_f \in \mathbb{R}$ are the near and far bounds [S2].
* Discretized rendering: $I_{pred} = I_0 \cdot \exp\left(-\sum_{i=1}^{N} \rho_i \cdot \delta_i\right)$, where $\rho_i$ is the predicted radiodensity at point $i$ and $\delta_i$ is the step size [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_sax_nerf(projections, extrinsics, intrinsics, K, N, num_epochs):
    # Initialize Lineformer weights Theta_L
    model = Lineformer()
    optimizer = Adam(model.parameters())
    I_0 = 1.0  # Initial X-ray intensity [S2]
    
    for epoch in range(num_epochs):
        # 1. Ray Sampling: MLG strategy selects rays R landing on projections [S2]
        rays = sample_rays_mlG(projections, extrinsics, intrinsics, K)
        
        # 2. Point Sampling: N points per ray between tn and tf [S2]
        points_list = []
        deltas_list = []
        for r in rays:
            t_vals = torch.linspace(r.t_n, r.t_f, N)
            p = r.o + t_vals.unsqueeze(1) * r.d  # Shape: (N, 3)
            points_list.append(p)
            deltas_list.append(torch.diff(torch.cat([r.t_n.unsqueeze(0), r.t_f.unsqueeze(0)])))
            
        points = torch.stack(points_list)  # Shape: (B, N, 3)
        deltas = torch.stack(deltas_list).unsqueeze(1)  # Shape: (B, 1)
        
        # 3. Radiodensity Prediction: Lineformer maps positions to radiodensity [S2]
        radiodensities = model(points)  # Shape: (B, N)
        
        # 4. Differentiable Rendering: Beer-Lambert integration [S2]
        integrals = torch.sum(radiodensities * deltas, dim=1)  # Shape: (B,)
        pred_intensity = I_0 * torch.exp(-integrals)
        
        # 5. Optimization: Minimize difference with ground truth [S2]
        gt_intensity = projections.intensity  # Shape: (B,)
        loss = MSELoss(pred_intensity, gt_intensity)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**Parameters:**
* Number of views $K$: Evaluated at 5, 10, 20, 30, and 60 views [S1, unofficial].
* Hardware: RTX A6000 [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Runtime:** The method is prohibitively slow for real-world clinical deployment [S1, unofficial].
* **Sparse Views:** Performance degrades as view count decreases, though it maintains higher PSNR than DiffVox for 30–60 views [S1, unofficial].
* **Precision:** The exponential integration in the Beer-Lambert law requires careful handling of numerical underflow/overflow when radiodensity values are large or step sizes are coarse [G].
## Subtopics

### [DIF-Net](19518-dif-net.md)
DIF-Net is a supervised deep learning method for sparse-view Cone-Beam CT (CBCT) reconstruction that formulates the CT volume as a continuous intensity field $g: \mathbb{R}^3 \rightarrow \mathbb{R}$, regressing the intensity value $v$ of an arbitrary 3D point $p$ from $K$ 2D projections $I$. Unlike NeRF-based methods that require per-patient optimization, DIF-Net learns prior knowledge from a large dataset, enabling high-quality reconstruction from extremely sparse views ($\le 10$) without per-scan training. It differs from voxel-based methods by avoiding 3D CNNs for feature decoding, thereby reducing memory requirements and enabling scalable output resolutions without model retraining.

## Operating characteristics
**Time Complexity:** Prohibitively slow. Takes 10.3 hours to reconstruct a volume from 60 input views on an RTX A6000 [S1, unofficial]. This is orders of magnitude slower than traditional methods like Siddon's method or Nesterov, which take no more than 5 minutes [S1, unofficial].
**Memory Complexity:** Not given in the sources [S1, unofficial][S2].
**Measured Performance:**
* **PSNR:** Achieves higher PSNR than DiffVox for 30–60 views [S1, unofficial].
* **Quality:** Produces higher fidelity novel views with fewer stereotypical sparse-view artifacts (floaters, aliasing) compared to previous neural field methods [S1, unofficial].
**Strengths:** High reconstruction quality (PSNR) for moderate sparse-view counts (30–60 views); effective at reducing sparse-view artifacts [S1, unofficial][S2].
**Limitations:** Extremely slow runtime (10.3h for 60 views), making it unsuitable for real-world clinical deployment compared to faster baselines [S1, unofficial].
**When to use:** When reconstruction quality (PSNR) is prioritized over speed and sufficient time is available for per-scan optimization [G].
**When not to use:** When real-time or near-real-time reconstruction is required, or when the number of views is very low (where DIF-Net may be preferable) or very high (where traditional methods are faster and comparable) [G].
## Background
SAX-NeRF (Structure-Aware X-ray Neural Radiodensity Fields) is a neural field method designed for sparse-view CBCT reconstruction [S2]. It addresses the limitation of standard NeRF algorithms that overlook X-ray penetration and attenuation properties by explicitly modeling a view-independent radiodensity field and using a Lineformer backbone to capture internal 3D structures [S2]. The method is used as a baseline in evaluations of differentiable voxel-based reconstruction techniques, such as DiffVox, where it is compared against traditional iterative algorithms (Siddon's method, Nesterov) and other neural field approaches (NAF) [S1, unofficial]. The original publication details are not explicitly provided in the cited sources, but it is established as a foundational neural field approach for X-ray imaging [S2].
## Sources
[S1] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S2] Structure-Aware Sparse-View X-Ray 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01062, fetched 2026-10-26
