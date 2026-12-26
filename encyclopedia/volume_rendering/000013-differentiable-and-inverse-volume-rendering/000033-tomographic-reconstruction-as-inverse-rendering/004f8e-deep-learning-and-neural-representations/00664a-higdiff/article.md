# HiGDiff
## Overview
HiGDiff is a feed-forward hierarchical Gaussian diffusion framework for constrained Computed Tomography (CT) reconstruction that decomposes the recovery process spatially and hierarchically from global structure to local detail [S1, unofficial]. It addresses joint degradations—where sparse-view sampling aliasing, limited-angle directional incompleteness, and low-dose photon noise are coupled—by using separate Gaussian banks for attenuation geometry and residual boundaries, conditioned on acquisition metadata [S1, unofficial]. Unlike sibling methods that use a single shared representation for all features, HiGDiff establishes an explicit functional hierarchy where a structure diffusion stage recovers global geometry and conditions a subsequent detail diffusion stage for tissue transitions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Degraded projection data affected by sparse views, limited angles, or low dose; acquisition metadata including view density, angular span, and dose levels [S1, unofficial].
*   **Outputs:** A volumetric attenuation field represented by two banks of learnable 3D Gaussian primitives, refined by a residual module [S1, unofficial].

**Data Structures:**
1.  **Foreground Capacity Field:** A learnable scalar field estimating the utility of allocating Gaussian primitives to specific spatial regions and modulating their denoising features [S1, unofficial].
2.  **Physics-Conditioned Anatomical Anchors:** Physics-conditioned anatomical anchors used to guide the allocation of primitives to informative regions [S1, unofficial].
3.  **Structure Gaussian Bank:** A set of 3D Gaussian primitives representing global attenuation geometry [S1, unofficial].
4.  **Detail Gaussian Bank:** A set of 3D Gaussian primitives representing residual boundaries and tissue transitions [S1, unofficial].
5.  **Gradient-Isolated Residual Module:** A network module that compensates for residual errors under a fixed primitive budget and preserves the rendered Gaussian field as the reconstruction backbone [S1, unofficial].

**Method Steps:**
1.  **Metadata Conditioning:** The reconstruction process is conditioned on the input view density, angular span, and dose metadata to adapt to the specific degradation type [S1, unofficial].
2.  **Structure Diffusion:** A diffusion process operates on the Structure Gaussian Bank to recover the global attenuation geometry [S1, unofficial].
3.  **Capacity Allocation:** The Foreground Capacity Field and Physics-Conditioned Anatomical Anchors are used to allocate learnable Gaussian primitives to anatomically informative regions, modulating their denoising features [S1, unofficial].
4.  **Detail Diffusion:** The learned representation from the Structure Gaussian Bank conditions a second diffusion stage on the Detail Gaussian Bank to recover residual boundaries and tissue transitions [S1, unofficial]. This instantiates multi-stage diffusion dependency directly in the space of explicit CT Gaussian parameters rather than dense image or volume states [S1, unofficial].
5.  **Rendering:** The resulting Gaussian banks are rendered into attenuation fields [S1, unofficial].
6.  **Residual Refinement:** A gradient-isolated residual module refines the rendered fields to compensate for residual errors and preserve the Gaussian reconstruction as the output backbone [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def HiGDiff(degraded_projections, metadata):
    # Step 1: Condition on acquisition metadata (view density, angular span, dose)
    conditioning = embed_metadata(metadata)  # [G] Maps scalar metadata to diffusion timestep embeddings via MLP

    # Step 2: Structure Diffusion Stage
    structure_bank = initialize_gaussian_bank()  # [G] Samples initial 3D Gaussian parameters (mean, covariance, opacity) from noise
    for t in reversed(range(num_diffusion_steps)):
        noise = sample_noise_like(structure_bank)
        pred = structure_denoiser(structure_bank, conditioning, t)
        structure_bank = update_gaussians(structure_bank, pred, noise, t)  # [G] Standard DDPM reverse step

    # Step 3: Foreground Capacity and Allocation
    capacity_field = compute_foreground_capacity(structure_bank)  # [G] Predicts scalar utility map per voxel from structure features
    anchors = compute_anatomical_anchors(structure_bank)  # [G] Extracts physics-conditioned features guiding allocation to informative regions
    allocated_features = modulate_features(structure_bank, capacity_field, anchors)  # [G] Element-wise scaling of Gaussian features by capacity and anchors

    # Step 4: Detail Diffusion Stage
    detail_bank = initialize_gaussian_bank()  # [G] Samples initial 3D Gaussian parameters from noise
    detail_conditioning = combine(structure_bank, allocated_features)  # [G] Concatenates structure representation and modulated features
    for t in reversed(range(num_diffusion_steps)):
        noise = sample_noise_like(detail_bank)
        pred = detail_denoiser(detail_bank, detail_conditioning, t)
        detail_bank = update_gaussians(detail_bank, pred, noise, t)  # [G] Standard DDPM reverse step

    # Step 5: Rendering
    structure_field = render_gaussians(structure_bank)  # [G] Alpha-composites 3D Gaussians along rays to produce attenuation field
    detail_field = render_gaussians(detail_bank)  # [G] Alpha-composites 3D Gaussians along rays to produce residual attenuation field

    # Step 6: Residual Refinement
    refined_field = gradient_isolated_refinement(structure_field, detail_field)  # [G] Network module compensating for residual errors under fixed primitive budget

    return refined_field
```

**Parameters:**
*   **Capacity Field:** A learnable scalar field that estimates the utility of allocating Gaussian primitives to specific regions and modulates their denoising features within a fixed primitive budget [S1, unofficial].
*   **Diffusion Steps:** Number of denoising steps for structure and detail stages (Not given in the sources).
*   **Learning Rate:** For training the Gaussian parameters, capacity field, and residual module (Not given in the sources).

**Edge Cases and Pitfalls:**
*   **Joint Degradation:** The method handles the coupling of sampling aliasing, directional incompleteness, and photon noise, which obscures both long-range anatomy and local tissue transitions [S1, unofficial].
*   **Primitive Budget Constraints:** The gradient-isolated module compensates for residual errors under a fixed primitive budget, preventing detail loss when the bank size is limited [S1, unofficial].

## Operating characteristics
*   **Performance:** On the LDCT-PD dataset, HiGDiff improves macro-average PSNR by 5.81 dB and SSIM by 0.113 over the strongest metric-specific baselines [S1, unofficial]. It achieves the best macro-average SSIM on all three tested datasets and the best macro-average PSNR on both 3D datasets [S1, unofficial].
*   **Complexity:** The method is feed-forward after training, so inference speed is determined by the diffusion sampling steps and Gaussian rendering cost [S1, unofficial].
*   **Strengths:** Explicitly handles joint degradations; separates global structure from local detail to prevent ambiguity; uses explicit Gaussian parameters for multi-stage diffusion dependency [S1, unofficial].
*   **Limitations:** Requires training of two diffusion stages and a capacity field; performance depends on the accuracy of the foreground capacity field in allocating primitives [S1, unofficial].
*   **When to use:** Severe constrained CT acquisition with sparse views, limited angles, or low dose, particularly when these degradations are present jointly [S1, unofficial].

## Background
HiGDiff was proposed by Yang et al. in a preprint titled "Feed-Forward Hierarchical Gaussian Diffusion for Extreme CT Reconstruction" [S1, unofficial]. It addresses gaps in existing Gaussian CT methods, which typically use one bank for both global geometry and residual detail, leaving the functional hierarchy implicit under joint degradation [S1, unofficial]. The work builds on the trend of using explicit Gaussian representations for CT and multi-stage diffusion models, but instantiates the dependency directly in the space of explicit CT Gaussian parameters rather than dense image or volume states [S1, unofficial]. Code and experimental configurations are openly available at github.com/Bean-Young/HiGDiff [S1, unofficial].

## Sources
[S1] Feed-Forward Hierarchical Gaussian Diffusion for Extreme CT Reconstruction, https://doi.org/10.48550/arxiv.2608.15343, fetched 2026-10-26 (unofficial)
