# Multiple Importance Sampling without Selection (mismvpt)
Also called: MIS multi-view path tracing, Multi-view Path Tracing with Classical MIS, mismvpt

## Overview
Multiple Importance Sampling without Selection (mismvpt) is a multi-view rendering estimator that combines base paths and shifted paths (reused from other cameras) using standard Multiple Importance Sampling (MIS) weights [S1]. It solves the problem of integrating contributions from multiple viewpoints by treating shifted prefixes as additional samples for a target pixel [S1]. Unlike its sibling [Multi-View Path Tracing with MWIS](1834-multi-view-path-tracing-with-mwis.md), which uses prefix selection and reweighting to match a target PDF, mismvpt applies no selection and uses a uniform weight distribution across all valid shifted prefixes, leading to higher variance when the shifted distribution does not match the ideal importance sampling distribution [S1].

## How it works
**Inputs:**
*   A set of $N$ cameras [S1].
*   For each pixel $i$ in each camera, a base prefix $\bar{x}_i$ sampled according to a base PDF $p_i$ [S1].
*   The rendering equation integrand $f_j(\bar{x}_j)$ for pixel $j$ [S1].
*   Normalization constants $c_i$ and $c_j$ for the base and ideal PDFs respectively [S1].
*   The Jacobian determinant $|S^0_{i \to j}|$ for shifting a path from camera $i$ to camera $j$ [S1].

**Outputs:**
*   Pixel intensities $I_j$ for all pixels $j$ [S1].

**Data Structures:**
*   `Sr`: A scalar accumulator for the sum of ratios of ideal PDFs to shifted PDFs [S1].
*   `I_j`: The accumulated intensity for pixel $j$ [S1].

**Steps:**
1.  **Base Sampling:** For each pixel $i$, sample the base prefix $\bar{x}_i$ [S1].
2.  **Initialization:** Initialize the sum of ratios $S_r \leftarrow 0$ [S1].
3.  **Shift and Evaluate:** For each camera $k$:
    a. Shift the base path $\bar{x}_i$ to camera $k$ through pixel $j$ to obtain the shifted prefix $\bar{x}_j$ [S1].
    b. Evaluate the shifted PDF $p_{i \to j}(\bar{x}_j)$ using the formula:
       $$ p_{i \to j}(\bar{x}_j) = \frac{c_i \cdot p_i(\bar{x}_i)}{|S^0_{i \to j}|} $$
       where $p_i(\bar{x}_i)$ is the base PDF, $c_i$ is the normalization constant for the base PDF, and $|S^0_{i \to j}|$ is the Jacobian determinant of the shift transformation [S1].
    c. Evaluate the ideal PDF $p_{j \to j}(\bar{x}_j)$ using the formula:
       $$ p_{j \to j}(\bar{x}_j) = c_j \cdot p_j(\bar{x}_j) $$
       where $p_j(\bar{x}_j)$ is the ideal importance sampling PDF for pixel $j$, and $c_j$ is its normalization constant [S1].
    d. Accumulate the ratio into $S_r$:
       $$ S_r \leftarrow S_r + \frac{p_{j \to j}(\bar{x}_j)}{p_{i \to j}(\bar{x}_j)} $$
       [S1].
4.  **Suffix Sampling:** Sample light sources to compute direct illumination and sample a path suffix to compute indirect illumination [S1].
5.  **Weight Calculation:** For each prefix $\bar{x}_j$ associated with pixel $j$, evaluate the MIS weight $w_i(\bar{x}_j)$ as:
    $$ w_i(\bar{x}_j) = \frac{1}{S_r} $$
    [S1].
6.  **Accumulation:** Accumulate the contribution to pixel intensity $I_j$:
    $$ I_j \leftarrow I_j + w_i(\bar{x}_j) \cdot \frac{f_j(\bar{x}_j)}{p_{i \to j}(\bar{x}_j)} $$
    [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mismvpt_render(cameras, pixels, scene):
    # I maps pixel identifiers to accumulated intensity
    I = {j: 0.0 for j in pixels}

    for i in pixels:
        # 1. Sample base prefix for pixel i
        x_bar_i = sample_prefix(i, scene)
        p_i = evaluate_pdf(x_bar_i, i)
        c_i = get_normalization(i)

        Sr = 0.0
        shifts = []

        # 2. Loop over all cameras k to shift the base path
        for k in cameras:
            # Shift base path x_bar_i to camera k through pixel j
            x_bar_j, j = shift_path(x_bar_i, k)

            # Evaluate shifted PDF: p_{i->j}(x_bar_j) = c_i * p_i(x_bar_i) / |S^0_{i->j}|
            jacobian = evaluate_jacobian(x_bar_i, x_bar_j, i, k)
            p_i_to_j = (c_i * p_i) / jacobian

            # Evaluate ideal PDF: p_{j->j}(x_bar_j) = c_j * p_j(x_bar_j)
            p_j = evaluate_pdf(x_bar_j, j)
            c_j = get_normalization(j)
            p_j_to_j = c_j * p_j

            # Accumulate ratio into Sr
            if p_i_to_j > 0:
                Sr += p_j_to_j / p_i_to_j

            shifts.append((x_bar_j, j, p_i_to_j))

        # 3. Sample suffix for direct and indirect illumination
        # Compute integrand f_j(x_bar_j) for each shifted path
        for x_bar_j, j, p_i_to_j in shifts:
            f_j = compute_radiance(x_bar_j, scene)

            # 4. Evaluate MIS weight and accumulate to pixel j
            if Sr > 0:
                w_i = 1.0 / Sr
                if p_i_to_j > 0:
                    I[j] += w_i * (f_j / p_i_to_j)

    return I

# Standard helper operations representing underlying path tracer routines
def sample_prefix(pixel_id, scene):
    # Returns a path prefix sampled according to the base PDF for pixel_id
    pass
def evaluate_pdf(path, pixel_id):
    # Returns the probability density of the path for pixel_id
    pass
def get_normalization(pixel_id):
    # Returns the normalization constant c for the pixel's PDF
    pass
def shift_path(prefix, target_camera):
    # Returns the shifted path and the target pixel index j
    pass
def evaluate_jacobian(prefix, shifted_prefix, src_pixel, target_camera):
    # Returns the determinant |S^0_{i->j}| of the shift transformation
    pass
def compute_radiance(path, scene):
    # Returns the rendering equation integrand f_j(path) including direct/indirect
    pass
```

**Edge Cases and Pitfalls:**
*   **Non-Progressive:** The estimator is not progressive because $S_r$ depends on all cameras. A full pass over all pixels of all cameras is required to get a complete pixel value [S1].
*   **Zero PDFs:** Division by zero occurs if $p_{i \to j}(\bar{x}_j)$ is zero. Guard against this in implementation [G].
*   **Anisotropic Volumes:** Reusing all prefixes disregarding scattering components results in noisier estimates than the baseline (VPT) in anisotropic volumes [S1].

## Subtopics

### [Full MIS in Bidirectional Path Tracing](2033-full-mis-in-bidirectional-path-tracing.md)
Full MIS in Bidirectional Path Tracing is a variant of Bidirectional Path Tracing (BPT) that computes Multiple Importance Sampling (MIS) weights using exact, cheap-to-evaluate full path probability density functions (PDFs) derived from the null-scattering framework. Unlike traditional BPT implementations that restrict MIS weights to directional real-scattering PDFs, this method incorporates medium sampling (attenuation) into the weight calculation, significantly improving accuracy for paths connecting through dense participating media. It builds on [Multiple Importance Sampling without Selection (mismvpt)](1848-multiple-importance-sampling-without-selection-mismvpt.md) by providing the specific path PDF formulation required for BPT vertex connections [G].

## Operating characteristics
*   **Variance:** Exhibits higher variance than [Multi-View Path Tracing with MWIS](1834-multi-view-path-tracing-with-mwis.md) because the distribution of shifted prefixes does not follow the ideal importance sampling for a given pixel, and the mixture density is not optimal for variance reduction [S1].
*   **Noise:** Exhibits more noise than the baseline (VPT) in anisotropic volumes when reusing all prefixes disregarding scattering components [S1].
*   **Progressivity:** Not progressive; requires a full pass over all pixels of all cameras to compute $S_r$ [S1].
*   **Bias:** Unbiased, unlike some biased MIS variants [S1].

## Background
The method is described in "Volumetric Multi‐View Rendering" [S1]. It is presented as a classical MIS approach for multi-view path tracing, contrasting with the more advanced MWIS estimator with prefix selection also presented in the same work [S1]. The approach leverages the redundancy between views by shifting paths and combining them via standard MIS weights [S1].

## Sources
[S1] Volumetric Multi‐View Rendering, https://doi.org/10.1111/cgf.14481, fetched 2026-10-26
