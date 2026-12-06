# Neural Light Fields with Ray-Space Embedding

Also called: Neural Light Fields, Ray-Space Embedding Networks

## Overview
Neural Light Fields with Ray-Space Embedding is a view synthesis method that maps 4D ray parameters directly to integrated radiance, enabling rendering with a single network evaluation per pixel for small baseline light fields [S1, unofficial]. It distinguishes itself from NeRF by avoiding hundreds of volume rendering evaluations per ray, and from AutoInt by achieving comparable performance without the accuracy loss associated with approximating nested volume rendering integrals [S1, unofficial]. This method builds on [Position Encoding and Embedding](18459-position-encoding-and-embedding.md) and relates to [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md), [Ray-Space Embedding Network with Local Affine Transformation](18128-ray-space-embedding-network-with-local-affine-transformation.md), [Skeleton-Relative Encoding](18148-skeleton-relative-encoding.md), [Position Encoding](18204-position-encoding.md), and [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md).

## How it works
**Inputs and Outputs:**
*   **Input:** 4D ray-space coordinates representing the ray's position and direction [S1, unofficial].
*   **Output:** Integrated radiance (color) along the ray [S1, unofficial].

**Data Structures:**
*   **Ray-Space Embedding Network:** A neural network that re-maps the input 4D ray-space into an intermediate, interpolable latent space [S1, unofficial]. Exact layout details (layer sizes, activation functions, bit packing) are not provided in the sources [S1, unofficial].

**Method Steps:**
1.  **Ray Parameterization:** Define the input ray using 4D coordinates representing its position and direction in a light field parameterization [S1, unofficial].
2.  **Ray-Space Embedding:** Pass the 4D ray coordinates through the Ray-Space Embedding Network to map them into the intermediate latent space [S1, unofficial]. This facilitates the registration of rays observing the same 3D points and the interpolation of unobserved rays [S1, unofficial].
3.  **Radiance Prediction:** Pass the embedded latent vector to a final prediction head to output the integrated radiance [G].
4.  **Rendering:** For each pixel, generate the corresponding ray and compute its color using the above steps. This requires only one network evaluation per pixel under the assumption that radiance is constant along rays [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Baseline Size:** The method supports rendering with a single network evaluation per pixel for small baseline light fields, and only a few evaluations per pixel for larger baselines [S1, unofficial].
*   **Dataset Regime:** Dense forward-facing datasets (e.g., Stanford Light Fields) use the ray-space embedding network alone to provide state-of-the-art view synthesis quality [S1, unofficial]. Sparse input sequences (e.g., Real Forward-Facing) require the local light field representation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Using the same neural network architecture as in NeRF to parameterize a light field leads to poor interpolation quality for view synthesis because learning a function on 4D ray space from partial observations (2D slices) is significantly more challenging than learning 3D density [S1, unofficial].
*   The assumption that radiance is constant along rays holds only when the convex hull of the scene geometry does not contain any viewpoints used for rendering [S1, unofficial].

**Local Light Fields for Sparse Inputs:**
For sparse input sequences (e.g., Real Forward-Facing), the method represents scenes with a set of local light fields [S1, unofficial].
1.  **Segmentation:** Divide the scene or ray space into local regions [G].
2.  **Local Embedding:** Each local light field learns a simpler embedding that is less prone to large depth and texture changes [S1, unofficial].
3.  **Evaluation:** Render rays by determining which local light field applies and performing several network evaluations per ray [S1, unofficial].

## Operating characteristics
*   **Speed:** Supports rendering with a single network evaluation per pixel for small baseline light fields, and only a few evaluations per pixel for larger baselines [S1, unofficial]. This is significantly faster than NeRF, which requires hundreds of evaluations per ray [S1, unofficial].
*   **Memory:** Maintains a small memory footprint compared to volumetric representations [S1, unofficial].
*   **Quality:** Achieves state-of-the-art view synthesis quality on dense forward-facing datasets (Stanford Light Fields) [S1, unofficial]. For sparse inputs, results are competitive with NeRF-based approaches [S1, unofficial].
*   **Limitations:** Performance degrades if the assumption of constant radiance along rays is violated (i.e., if the camera viewpoints are inside the scene's convex hull) [S1, unofficial]. Interpolation quality is poor if standard NeRF architectures are used without the ray-space embedding [S1, unofficial].

## Background
The concept of a light field as the integral of a radiance field mapping ray parameters to integrated radiance was established in prior work [13, 21] cited in [S1, unofficial]. The specific method of using a ray-space embedding network to learn neural light fields was introduced by Ben-Shimon et al. in 2021 [S1, unofficial]. The work was conducted while the author was an intern at Meta [S1, unofficial].

## Sources
[S1] Learning Neural Light Fields with Ray-Space Embedding Networks, https://doi.org/10.48550/arxiv.2112.01523, fetched 2026-10-26 (unofficial)
