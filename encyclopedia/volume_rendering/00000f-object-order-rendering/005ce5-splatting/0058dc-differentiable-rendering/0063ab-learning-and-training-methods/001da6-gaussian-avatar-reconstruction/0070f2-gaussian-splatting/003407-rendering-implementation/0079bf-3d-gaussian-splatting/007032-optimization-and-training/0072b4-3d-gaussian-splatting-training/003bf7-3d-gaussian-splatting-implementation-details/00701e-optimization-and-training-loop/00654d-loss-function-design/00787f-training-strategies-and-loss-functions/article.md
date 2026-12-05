# Training Strategies and Loss Functions

Also called: GS-LRM Training, Multiscale FFT Loss Training

## Overview
This method defines the optimization objective and training schedule for 3D Gaussian Splatting frameworks that incorporate progressive multiscale decoding and frequency-domain constraints, specifically as implemented in PFGS [S1]. It solves the problem of reconstructing high-fidelity, sharp 3D scenes by combining standard photometric rendering losses with multiscale spatial losses and high-frequency spectral losses [S1]. It differs from standard 3D Gaussian Splatting training by introducing a two-stage progressive optimization process and an explicit Fast Fourier Transform (FFT) loss term to recover fine details, whereas standard methods typically rely solely on L1/SSIM photometric losses [S1, 23977].

## How it works
The training procedure consists of a pretraining phase followed by a joint optimization phase using a composite loss function.

**Inputs:**
- Ground truth images $I_{gt}$ at various resolutions.
- Camera parameters for each view.
- Initial Gaussian parameters (mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $\alpha$, spherical harmonics coefficients $\mathbf{c}$).

**Outputs:**
- Optimized Gaussian parameters $\theta$.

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
$$ \mathcal{L}_{gs} = \sum_{\mathbf{u} \in \Omega} \frac{1}{\Omega} \|I_{gs}(\mathbf{u}) - I_{gt}(\mathbf{u})\|_1^1 $$

The progressively multiscale image loss $\mathcal{L}_{min}$ computes L1 errors across multiple scales and decoder loops, weighted by $w(l)$ [S1]:
$$ \mathcal{L}_{min} = \sum_{i=1}^2 \sum_{s=1}^3 w(l) \frac{1}{\Omega} \|I_s^i(\mathbf{u}) - I_{gt \downarrow r_s}(\mathbf{u})\|_1^1 $$
Note: The source notation $\sum_{i=l}^2$ implies summation over loop indices $i$ from 1 to 2, and $\sum_{s=r}^3$ implies summation over scale indices $s$ from 1 to 3, with $I_{gt \downarrow r_s}$ being the ground truth downsampled by factor $s^2$ [S1].

The multiscale frequency reconstruction loss $\mathcal{L}_{mfr}$ applies FFT to both rendered and ground truth images to enforce high-frequency consistency [S1]:
$$ \mathcal{L}_{mfr} = \sum_{i=1}^2 \sum_{s=1}^3 w(l) \frac{1}{\Omega} \|FFT(I_s^i(\mathbf{u})) - FFT(I_{gt \downarrow r_s}(\mathbf{u}))\|_1^1 $$

The total loss is the weighted sum [S1]:
$$ \mathcal{L}_{total} = \gamma_1 \mathcal{L}_{gs} + \gamma_2 \mathcal{L}_{min} + \gamma_3 \mathcal{L}_{mfr} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_pfgs(gaussians, gt_images, camera_params, epochs=8, joint_epochs=100):
    # Stage 1: Pretraining
    for epoch in range(epochs):
        for view in gt_images:
            # Render image using current Gaussians
            I_gs = render_gaussian_splatting(gaussians, view.camera)
            
            # Compute base L1 loss
            L_gs = mean_l1(I_gs, view.image)
            
            # Backpropagate L_gs to update Gaussians
            L_gs.backward()
            optimizer.step()
            optimizer.zero_grad()

    # Stage 2: Joint Optimization with Multiscale and FFT Losses
    for epoch in range(joint_epochs):
        total_loss = 0.0
        
        for view in gt_images:
            # Render multiscale outputs from progressive decoder
            # Returns list of images at different scales for each loop
            multiscale_outputs = render_progressive_decoder(gaussians, view.camera)
            
            L_min = 0.0
            L_mfr = 0.0
            
            # Loop over decoder loops (i=1 to 2)
            for i in range(1, 3):
                # Loop weighting
                w_l = 0.75 if i == 1 else 1.0
                
                # Loop over scales (s=1 to 3)
                for s in range(1, 4):
                    # Get rendered image at scale s, loop i
                    I_s_i = multiscale_outputs[i][s]
                    
                    # Downsample ground truth by s^2
                    I_gt_down = downsample(view.image, factor=s**2)
                    
                    # Multiscale Image Loss (L1)
                    L_min += w_l * mean_l1(I_s_i, I_gt_down)
                    
                    # Multiscale Frequency Loss (FFT L1)
                    # FFT operation on image tensor
                    FFT_rendered = fast_fourier_transform(I_s_i)
                    FFT_gt = fast_fourier_transform(I_gt_down)
                    L_mfr += w_l * mean_l1(FFT_rendered, FFT_gt)
            
            # Base Gaussian Loss (for the primary resolution)
            I_gs_primary = render_gaussian_splatting(gaussians, view.camera)
            L_gs_primary = mean_l1(I_gs_primary, view.image)
            
            # Combine losses with weights
            loss = (0.75 * L_gs_primary) + (1.0 * L_min) + (0.25 * L_mfr)
            
            total_loss += loss
            
            # Backpropagate total loss
            total_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
```

## Operating characteristics
- **Complexity:** The addition of FFT operations and multiscale rendering increases computational cost per iteration compared to standard 3D Gaussian Splatting. FFT is $O(N \log N)$ where $N$ is the number of pixels. Multiscale rendering requires generating and rasterizing Gaussians at multiple resolutions or using a progressive decoder structure [S1].
- **Performance:** The method achieves higher PSNR and SSIM scores on datasets like ScanNet, DTU, and THuman2.0 compared to baselines, particularly in reconstructing sharp edges and high-frequency details [S1].
- **Strengths:** Effective at recovering fine geometric details and textures that are often blurred by standard L1/SSIM losses. The two-stage training prevents early instability.
- **Limitations:** Requires careful tuning of $\gamma$ weights. The FFT loss may be sensitive to phase alignment if not implemented carefully (though L1 on magnitude/complex components is implied by the source notation) [S1].

## Background
This training strategy was introduced in the PFGS (Point Cloud Rendering via Feature Splatting) framework [S1]. It addresses limitations in standard Gaussian Splatting regarding high-frequency detail preservation by integrating frequency-domain constraints and progressive multiscale decoding [S1].

## Sources
[S1] PFGS: High Fidelity Point Cloud Rendering via Feature Splatting, https://doi.org/10.1007/978-3-031-73010-8_12, fetched 2026-10-26
