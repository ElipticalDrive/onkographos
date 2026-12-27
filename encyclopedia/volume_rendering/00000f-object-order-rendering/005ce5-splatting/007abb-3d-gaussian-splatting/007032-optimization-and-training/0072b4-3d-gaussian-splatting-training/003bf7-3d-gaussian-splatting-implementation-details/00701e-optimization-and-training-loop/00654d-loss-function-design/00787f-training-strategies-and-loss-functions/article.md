# Training Strategies and Loss Functions

Also called: GS-LRM Training, Multiscale FFT Loss Training

## Overview
This method defines the optimization objective and training schedule for 3D Gaussian Splatting frameworks that incorporate progressive multiscale decoding and frequency-domain constraints, specifically as implemented in PFGS [S1]. It solves the problem of reconstructing high-fidelity, sharp 3D scenes by combining standard photometric rendering losses with multiscale spatial losses and high-frequency spectral losses [S1]. It differs from standard 3D Gaussian Splatting training by introducing a two-stage progressive optimization process and an explicit Fast Fourier Transform (FFT) loss term to recover fine details, whereas standard methods typically rely solely on L1/SSIM photometric losses [S1].

## How it works
The training procedure consists of a pretraining phase followed by a joint optimization phase using a composite loss function [S1].

**Inputs:**
- Ground truth images $I_{gt}$ and corresponding camera parameters [G].
- Initial Gaussian parameters (mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $\alpha$, spherical harmonics coefficients $\mathbf{c}$) [G].

**Outputs:**
- Optimized Gaussian parameters $\theta$ [G].

**Data Structures:**
- $I_{gs}(\mathbf{u})$: Rendered image at pixel $\mathbf{u}$ using current Gaussians.
- $I_s^i(\mathbf{u})$: Rendered image at scale $s$ and loop $i$ from the progressive decoder.
- $\Omega$: Set of all pixel coordinates $\{u, v\}$ in the image domain.

**Parameters:**
- $\gamma_1 = 0.75$: Weight for the base Gaussian rendering loss [S1].
- $\gamma_2 = 1.0$: Weight for the multiscale image loss [S1].
- $\gamma_3 = 0.25$: Weight for the multiscale frequency reconstruction loss [S1].
- $w(l)$: Loop weighting function, defined as $0.75$ if $l=1$, else $1.0$ [S1].
- $r_s$: Downsampling factor for scale $s$, where the image is downsampled by $s^2$ [S1].
- $l$: Loop index in the progressive decoder, ranging from $1$ to $2$ [S1].
- $s$: Scale index, ranging from $1$ to $3$ [S1].
- Pretraining epochs: 8 [S1].

**Steps:**
1. **Pretraining:** Train the feature extractor and Gaussian regressor for 8 epochs using only the base Gaussian rendering loss $\mathcal{L}_{gs}$ to obtain a reasonable initial rendering function [S1].
2. **Joint Optimization:** Combine the pre-trained modules with the remaining modules (progressive decoder) and optimize using the total loss $\mathcal{L}_{total}$ [S1].

**Loss Formulas:**
The base Gaussian rendering loss $\mathcal{L}_{gs}$ is the L1 loss between the rendered image and ground truth [S1]:
$$ \mathcal{L}_{gs} = \sum_{\mathbf{u} \in \Omega} \frac{1}{|\Omega|} \|I_{gs}(\mathbf{u}) - I_{gt}(\mathbf{u})\|_1 $$
Note: The source notation $\frac{1}{\Omega}$ denotes averaging over the pixel domain $\Omega$ [S1].

The progressively multiscale image loss $\mathcal{L}_{min}$ computes L1 errors across multiple scales and decoder loops, weighted by $w(l)$ [S1]:
$$ \mathcal{L}_{min} = \sum_{i=1}^2 \sum_{s=1}^3 w(l) \sum_{\mathbf{u} \in \Omega} \frac{1}{|\Omega|} \|I_s^i(\mathbf{u}) - I_{gt \downarrow r_s}(\mathbf{u})\|_1 $$
Note: The source notation $\sum_{i=l}^2$ and $\sum_{s=r}^3$ contains typographical errors for the loop and scale bounds; the correct bounds are $i \in \{1, 2\}$ and $s \in \{1, 2, 3\}$ [S1].

The multiscale frequency reconstruction loss $\mathcal{L}_{mfr}$ applies FFT to both rendered and ground truth images to enforce high-frequency consistency [S1]:
$$ \mathcal{L}_{mfr} = \sum_{i=1}^2 \sum_{s=1}^3 w(l) \sum_{\mathbf{u} \in \Omega} \frac{1}{|\Omega|} \|FFT(I_s^i(\mathbf{u})) - FFT(I_{gt \downarrow r_s}(\mathbf{u}))\|_1 $$

The total loss is the weighted sum [S1]:
$$ \mathcal{L}_{total} = \gamma_1 \mathcal{L}_{gs} + \gamma_2 \mathcal{L}_{min} + \gamma_3 \mathcal{L}_{mfr} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_pfgs(gaussians, gt_images, camera_params, pretrain_epochs=8, joint_epochs=100):
    # Stage 1: Pretraining
    for epoch in range(pretrain_epochs):
        for view in gt_images:
            I_gs = rasterize_gaussians(gaussians, view.camera)
            L_gs = 0.0
            for u in Omega:
                L_gs += abs(I_gs[u] - view.image[u])
            L_gs /= len(Omega)
            L_gs.backward()
            optimizer.step()
            optimizer.zero_grad()

    # Stage 2: Joint Optimization
    for epoch in range(joint_epochs):
        total_loss = 0.0
        for view in gt_images:
            L_min = 0.0
            L_mfr = 0.0
            for i in range(1, 3):
                w_l = 0.75 if i == 1 else 1.0
                for s in range(1, 4):
                    I_s_i = decode_progressive(gaussians, view.camera, loop=i, scale=s)
                    I_gt_down = interpolate(view.image, scale=1.0/(s**2), mode='bilinear')
                    L_min += w_l * sum(abs(I_s_i[u] - I_gt_down[u]) for u in Omega) / len(Omega)
                    FFT_rendered = fft2(I_s_i)
                    FFT_gt = fft2(I_gt_down)
                    L_mfr += w_l * sum(abs(FFT_rendered[u] - FFT_gt[u]) for u in Omega) / len(Omega)

            I_gs_primary = rasterize_gaussians(gaussians, view.camera)
            L_gs_primary = sum(abs(I_gs_primary[u] - view.image[u]) for u in Omega) / len(Omega)

            loss = 0.75 * L_gs_primary + 1.0 * L_min + 0.25 * L_mfr
            total_loss += loss
            total_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
```

## Operating characteristics
- **Strengths:** Effective at reconstructing sharper edges and boundaries of images by restoring high-frequency components [S1].
- **Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
This training strategy was introduced in the PFGS (Point Cloud Rendering via Feature Splatting) framework [S1]. It addresses limitations in standard Gaussian Splatting regarding high-frequency detail preservation by integrating frequency-domain constraints and progressive multiscale decoding [S1].

## Sources
[S1] PFGS: High Fidelity Point Cloud Rendering via Feature Splatting, https://doi.org/10.1007/978-3-031-73010-8_12, fetched 2026-10-26
