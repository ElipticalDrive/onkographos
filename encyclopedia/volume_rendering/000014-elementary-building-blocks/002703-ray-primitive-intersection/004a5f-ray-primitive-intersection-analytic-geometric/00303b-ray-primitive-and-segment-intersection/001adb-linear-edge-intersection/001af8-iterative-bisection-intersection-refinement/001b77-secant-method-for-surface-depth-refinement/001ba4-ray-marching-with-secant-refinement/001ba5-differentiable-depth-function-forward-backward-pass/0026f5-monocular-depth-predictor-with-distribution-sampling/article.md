# Monocular Depth Predictor with Distribution Sampling

Also called: Depth Prediction via Discrete Distribution Sampling, DepthPredictorMonocular

## Overview
A neural network module that predicts a depth distribution for each ray from image features by discretizing the depth range into buckets, predicting a probability density function (PDF) and intra-bucket offsets, and sampling from this distribution to determine depth values [S1, unofficial]. It differs from standard cost volume aggregation by explicitly modeling the uncertainty of depth hypotheses via a learnable projection and sampling mechanism, allowing for differentiable depth extraction and direct integration into ray marching pipelines [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `features` tensor of shape `[batch, view, ray, surface, depth, 2]` containing raw logits for PDF and offset [S1, unofficial].
*   **Input:** `near` tensor of shape `[batch, view]` specifying the near plane distance [S1, unofficial].
*   **Input:** `far` tensor of shape `[batch, view]` specifying the far plane distance [S1, unofficial].
*   **Input:** `deterministic` boolean flag controlling sampling behavior [S1, unofficial].
*   **Input:** `gaussians_per_pixel` integer specifying the number of samples to draw from the depth distribution [S1, unofficial].
*   **Input:** `use_transmittance` boolean flag determining opacity calculation method [S1, unofficial].
*   **Output:** `depth` tensor of shape `[batch, view, ray, surface, sample]` containing the sampled absolute depths [S1, unofficial].
*   **Output:** `pdf` tensor of shape `[batch, view, ray, surface, sample]` containing the sampled PDF densities [S1, unofficial].
*   **Output:** `opacity` tensor of shape `[batch, view, ray, surface, sample]` containing the computed opacities [S1, unofficial].

**Data Structures:**
The core component is the `DepthPredictorMonocular` class, which maintains the following state:
*   `projection`: An `nn.Sequential` module containing a `ReLU` activation followed by a `Linear` layer mapping input dimension `d_in` to `2 * num_samples * num_surfaces` [S1, unofficial].
*   `sampler`: A `DistributionSampler` instance responsible for discrete sampling and gathering [S1, unofficial].
*   `to_pdf`: An `nn.Softmax` layer applied along the last dimension to normalize PDF values [S1, unofficial].
*   `to_offset`: An `nn.Sigmoid` layer to bound offset values to $[0, 1]$ [S1, unofficial].
*   `num_samples`: Integer defining the number of depth buckets per surface [S1, unofficial].
*   `num_surfaces`: Integer defining the number of distinct surfaces to model [S1, unofficial].
*   `use_transmittance`: Boolean flag for opacity computation [S1, unofficial].

**Parameters:**
*   `num_samples`: Number of depth samples per surface [S1, unofficial].
*   `num_surfaces`: Number of distinct surfaces to model [S1, unofficial].
*   `use_transmittance`: Boolean flag determining whether opacity is computed via transmittance formula or taken directly from PDF density [S1, unofficial].
*   `gaussians_per_pixel`: Integer specifying the number of samples (buckets) to draw from the depth distribution [S1, unofficial].

**Steps:**
1.  **Projection:** Pass the input `features` through `self.projection` to obtain raw logits [S1, unofficial].
2.  **Rearrange:** Rearrange projected features from shape `... (dpt srf c)` to `c ... srf dpt` where $c=2$, separating `pdf_raw` and `offset_raw` [S1, unofficial].
3.  **Normalize PDF:** Apply `self.to_pdf` (Softmax) to `pdf_raw` along the last dimension to get normalized PDF values [S1, unofficial].
4.  **Normalize Offset:** Apply `self.to_offset` (Sigmoid) to `offset_raw` to get intra-bucket offsets [S1, unofficial].
5.  **Sample:** Sample depth indices and PDF values using `self.sampler.sample(pdf, deterministic, gaussians_per_pixel)` [S1, unofficial].
6.  **Gather Offsets:** Gather the intra-bucket offsets corresponding to the sampled indices: `offset = self.sampler.gather(index, offset)` [S1, unofficial].
7.  **Compute Relative Disparity:** Calculate relative disparity from the sampled integer index and continuous offset [S1, unofficial].
8.  **Depth Conversion:** Convert relative disparity to absolute depth using near and far plane values: `depth = relative_disparity_to_depth(relative_disparity, near, far)` [S1, unofficial].
9.  **Opacity Calculation:**
    *   If `use_transmittance` is true, compute opacity by dividing the PDF by the transmittance at the sampled point [S1, unofficial]. Calculate cumulative sum of PDF: `partial = pdf.cumsum(dim=-1)` [S1, unofficial]. Shift the cumulative sum to align with the previous bucket's transmittance: `partial = torch.cat((torch.zeros_like(partial[..., :1]), partial[..., :-1]), dim=-1)` [S1, unofficial]. Gather the computed opacity values for the sampled indices: `opacity = self.sampler.gather(index, opacity)` [S1, unofficial].
    *   If `use_transmittance` is false, set opacity directly to the sampled PDF density: `opacity = pdf_i` [S1, unofficial].

**Formulas:**
*   Relative disparity: $relative\_disparity = \frac{index + offset}{s}$, where $s$ is the number of samples (buckets) [S1, unofficial].
*   Opacity (transmittance mode): $opacity = \frac{pdf}{1 - partial + 10^{-10}}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class DepthPredictorMonocular(nn.Module):
    def __init__(self, d_in, num_samples, num_surfaces, use_transmittance=True):
        super().__init__()
        self.num_samples = num_samples
        self.num_surfaces = num_surfaces
        self.use_transmittance = use_transmittance
        
        # Projection layer: maps input features to raw PDF and offset logits
        # Output dimension: 2 * num_samples * num_surfaces
        self.projection = nn.Sequential(
            nn.ReLU(),
            nn.Linear(d_in, 2 * num_samples * num_surfaces)
        )
        
        # Normalization hooks
        self.to_pdf = nn.Softmax(dim=-1)
        self.to_offset = nn.Sigmoid()
        
        # Sampler instance (assumed to handle discrete sampling and gathering)
        self.sampler = DistributionSampler()

    def forward(self, features, near, far, deterministic=False, gaussians_per_pixel=None, use_transmittance=None):
        if gaussians_per_pixel is None:
            gaussians_per_pixel = self.num_samples
        if use_transmittance is None:
            use_transmittance = self.use_transmittance

        # Step 1: Project features
        # features shape: (batch, view, ray, surface, depth, 2)
        # Note: The 'depth' dimension in the input corresponds to the bucket dimension 'num_samples'
        projected = self.projection(features)
        
        # Step 2: Rearrange and Normalize
        # Reshape last dimension to (num_samples, num_surfaces, 2)
        projected = projected.view(*projected.shape[:-1], self.num_samples, self.num_surfaces, 2)
        # Permute to (2, batch, view, ray, num_surfaces, num_samples)
        # Matches rearrange signature: "... (dpt srf c) -> c ... srf dpt"
        projected = projected.permute(1, 0, 2, 3, 4, 5)
        
        # Split into pdf_raw and offset_raw
        pdf_raw, offset_raw = torch.unbind(projected, dim=0)
        
        # Step 3 & 4: Normalize
        pdf = self.to_pdf(pdf_raw)
        offset = self.to_offset(offset_raw)
        
        # Step 5: Sample
        index, pdf_i = self.sampler.sample(pdf, deterministic, gaussians_per_pixel)
        
        # Step 6: Gather Offsets
        offset = self.sampler.gather(index, offset)
        
        # Step 7: Relative Disparity
        s = self.num_samples
        relative_disparity = (index + offset) / s
        
        # Step 8: Depth Conversion
        # Standard inverse depth interpolation [G]
        inv_near = 1.0 / near
        inv_far = 1.0 / far
        inv_depth = (1.0 - relative_disparity) * inv_near + relative_disparity * inv_far
        depth = 1.0 / inv_depth
        
        # Step 9: Opacity
        if use_transmittance:
            partial = pdf.cumsum(dim=-1)
            partial = torch.cat((torch.zeros_like(partial[..., :1]), partial[..., :-1]), dim=-1)
            opacity_raw = pdf / (1 - partial + 1e-10)
            opacity = self.sampler.gather(index, opacity_raw)
        else:
            opacity = pdf_i
            
        return depth, pdf, opacity

class DistributionSampler:
    def sample(self, pdf, deterministic, gaussians_per_pixel):
        # Standard sampling implementation [G]
        if deterministic:
            values, indices = torch.topk(pdf, gaussians_per_pixel, dim=-1)
            return indices, values
        else:
            indices = torch.multinomial(pdf.view(-1, pdf.shape[-1]), gaussians_per_pixel, replacement=True)
            indices = indices.view(*pdf.shape[:-1], gaussians_per_pixel)
            pdf_i = torch.gather(pdf, -1, indices)
            return indices, pdf_i

    def gather(self, index, tensor):
        # Standard gather implementation [G]
        return torch.gather(tensor, -1, index)
```

**Edge Cases and Pitfalls:**
*   **Numerical Stability:** When computing opacity via transmittance, a small epsilon ($10^{-10}$) is added to the denominator to prevent division by zero [S1, unofficial].

## Subtopics

### [Depth Probability Volume Estimation](8538-depth-probability-volume-estimation.md)
Depth Probability Volume (DPV) Estimation constructs a 3D representation where each voxel encodes the probability density of surface depth along a ray, derived from multi-view feature consistency. It solves the problem of robust depth estimation in multi-view stereo and novel view synthesis by converting a cost volume into a probabilistic distribution, enabling the calculation of expected depth and confidence intervals. It differs from standard cost volume aggregation by explicitly modeling the uncertainty of depth hypotheses via a 3D CNN, allowing for differentiable depth extraction.

## Operating characteristics
Not given in the sources.

## Background
The method originates from the PixelSplat framework, which uses a neural network to predict depth distributions for ray marching in novel view synthesis [S1, unofficial]. It builds on the concept of differentiable depth functions, allowing gradients to flow through the depth prediction to the decoder parameters and latent code [S1, unofficial].

## Sources
[S1] dcharatan/pixelsplat, https://github.com/dcharatan/pixelsplat, fetched 2026-10-27 (unofficial)
