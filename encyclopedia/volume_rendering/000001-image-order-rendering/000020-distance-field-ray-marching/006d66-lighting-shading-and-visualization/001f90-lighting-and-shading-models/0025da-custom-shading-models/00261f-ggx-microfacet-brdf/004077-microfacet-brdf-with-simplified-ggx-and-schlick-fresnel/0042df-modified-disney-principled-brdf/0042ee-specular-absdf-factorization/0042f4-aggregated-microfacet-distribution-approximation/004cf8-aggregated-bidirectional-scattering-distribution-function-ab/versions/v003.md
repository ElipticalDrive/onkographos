# Aggregated Bidirectional Scattering Distribution Function (ABSDF)
Also called: ABSDF-based method, Scene Appearance Aggregation for LoD Rendering

## Overview
The Aggregated Bidirectional Scattering Distribution Function (ABSDF) is a method for efficient scene appearance aggregation for Level-of-Detail (LoD) rendering, designed to handle scenes with high geometric complexity and instancing [S1, unofficial]. It defines a 4D function of incident and outgoing directions that describes the far-field appearance of a scene aggregate by integrating the 8D light transport function over positions, effectively capturing the aggregated appearance of all surfaces within a volume [S1, unofficial]. Unlike explicit geometry rendering, ABSDF precomputes aggregated visibility and material properties, allowing the renderer to avoid tracing explicit geometry and shadow rays, thereby reducing the sample count required for convergence [S1, unofficial]. It builds on [Aggregated Microfacet Distribution Approximation](10880-aggregated-microfacet-distribution-approximation.md) by providing a closed-form factorization that supports all-frequency and view-dependent effects [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scene composed of multiple aggregated objects and instances, defined by their geometry, materials (modeled via Disney Principled BRDF with GGX microfacets), and spatial layout [S1, unofficial].
*   **Output:** A rendered image at a specified LoD resolution (e.g., $64^3$, $128^3$, $256^3$, $512^3$) with precomputed aggregated data structures [S1, unofficial].

**Data Structures:**
The method relies on a voxel grid representation of the scene where each voxel stores aggregated data derived from the surfaces within it [S1, unofficial].
1.  **Aggregated Interior Visibility (AIV):** A high-dimensional data structure representing visibility within the volume [S1, unofficial]. It is compressed using Compact Principal Component Analysis (CPCA) [S1, unofficial].
2.  **Aggregated Boundary Visibility (ABV):** A data structure representing visibility at the boundaries of the voxel, used to compute partial occlusion between different instances [S1, unofficial].
3.  **NDF Lobes:** The material appearance is approximated using up to 4 surface Normal Distribution Function (NDF) lobes in the "maximum" configuration [S1, unofficial].

**Parameters:**
*   **LoD Resolution:** The spatial subdivision resolution (e.g., $64^3$, $128^3$) [S1, unofficial].
*   **NDF Lobes:** Number of lobes for material approximation (up to 4) [S1, unofficial].
*   **Truncation Thresholds:** Coefficient truncation for AIV and ABV data (e.g., 1%, 10%) [S1, unofficial].
*   **CPCA Representatives:** Number of representatives kept for CPCA compression (1 or more) [S1, unofficial].

**Steps:**
1.  **Spatial Subdivision:** Subdivide the scene into voxels at a resolution suitable for the pixel footprint, ensuring each voxel satisfies the far-field assumption [S1, unofficial].
2.  **Precomputation:**
    *   Integrate the product of base material, foreshortening factors, and bidirectional visibility over the underlying surfaces to compute the ABSDF [S1, unofficial].
    *   Compute Aggregated Interior Visibility (AIV) and Aggregated Boundary Visibility (ABV) [S1, unofficial].
    *   Apply Compact Principal Component Analysis (CPCA) to compress the high-dimensional AIV data [S1, unofficial].
    *   Apply coefficient truncation to AIV and ABV data to reduce memory footprint [S1, unofficial].
    *   Use a truncated ellipsoid primitive to approximate the voxel shape, improving the preservation of local correlation compared to a cubic primitive [S1, unofficial].
3.  **Instance Selection:** For scenes with multiple aggregated objects and instancing, each instance selects its LoD level based on its screen-space projection size so that content far away can be rendered with coarser LoDs [S1, unofficial].
4.  **Rendering:**
    *   Evaluate the ABSDF to determine outgoing radiance for each voxel hit [S1, unofficial].
    *   Use ABV to compute partial occlusion between different instances, treating them as uncorrelated [S1, unofficial].
    *   Use precomputed AIV to determine visibility, avoiding the tracing of shadow rays [S1, unofficial].
    *   Perform splitting to allocate more samples for lighting (e.g., Next Event Estimation) since the representation is already anti-aliased [S1, unofficial].

**Formulas:**
The ABSDF $\hat{f}(\omega_i, \omega_o)$ is defined by integrating the product of base material, foreshortening factors, and bidirectional visibility over the underlying surfaces [S1, unofficial]. The normalization term uses the projected area $|A|_{\omega_o}$ for simplicity, though the visible projected area $|A_v(\omega_o)|$ could also be used as it cancels out in accumulation equations [S1, unofficial].

The symmetry property of the ABSDF is:
$$ |A|_{\omega_o} \hat{f}(\omega_i, \omega_o) = |A|_{\omega_i} \hat{f}(\omega_o, \omega_i) $$
where $|A|_{\omega_o}$ is the projected area of the voxel in the direction $\omega_o$ [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Independence Assumptions:** Eq. 6 assumes independence between visibility and material in a single voxel, which can lead to artifacts, especially at coarse scales [S1, unofficial]. Eq. 25 assumes independence between visibility along two directions, which can lead to incorrect occlusion when the camera and light source are collocated [S1, unofficial].
*   **Angular Resolution:** At the coarsest scale, the multi-lobe NDF may not have sufficient angular resolution to resolve all highlights, resulting in a slightly darker look [S1, unofficial].
*   **Truncation Errors:** Hard shadows may have small imperfections due to visibility coefficient truncation and compression. 1% truncation results in visible inaccuracy, while 10% truncation introduces barely recognizable error [S1, unofficial].
*   **CPCA Compression:** Using only 1 CPCA representative reduces CPCA to simple vector quantization and approximates per-cluster subspaces poorly [S1, unofficial].

## Operating characteristics
*   **Memory Complexity:** The memory footprint is largely independent of the original scene complexity, providing asymptotic benefits for larger scenes [S1, unofficial]. It requires more memory than HybridLoD and NonExp mainly due to high-dimensional aggregated visibility data even after compression [S1, unofficial]. The memory cost is agnostic to whether the original scene contains instanced geometry [S1, unofficial]. The memory footprint scales quadratically with respect to LoD resolution [S1, unofficial].
*   **Performance:** The method is comparable to the PT (Path Tracing) baseline in terms of rendering speed, whereas HybridLoD and NonExp are significantly slower, likely due to the complexity of nested ray marching or sampling [S1, unofficial]. The method avoids spending a large number of samples to trace explicit geometry, allowing for more samples to be allocated for lighting [S1, unofficial].
*   **Quality:** The method achieves superior quality compared to existing methods (HybridLoD, NonExp) and DAP on various scenes, as shown by lower RMSE in comparisons [S1, unofficial].
*   **Measured Performance:** On the Forest scene (16.2M unique triangles, 175.2M after instancing), results remain close to references at $128^3$, $256^3$, and $512^3$ scales [S1, unofficial]. On the Metropolis cityscape (82 unique objects, 270 instances), the original scene costs 46.9 GB, while the method's representation costs 5.33 GB and takes 1300 seconds to render at 1280×540 resolution with 2048 samples per pixel [S1, unofficial]. In ablation studies at $64^3$ resolution: Chandelier "Maximum" uses 70.1 MB, 1.91 s, RMSE 0.070; 1 NDF lobe uses 69.5 MB, 1.87 s, RMSE 0.077; 10% AIV truncation uses 48.9 MB, 1.91 s, RMSE 0.070; 1% AIV truncation uses 46.8 MB, 1.62 s, RMSE 0.081; 10% ABV truncation uses 31.2 MB, 1.81 s, RMSE 0.071; 1% ABV truncation uses 27.3 MB, 1.78 s, RMSE 0.101; 1 CPCA representative uses 27.2 MB, 1.85 s, RMSE 0.078 [S1, unofficial]. Oleander "Maximum" uses 125.8 MB, 5.13 s, RMSE 0.025; 1 NDF lobe uses 124.5 MB, 5.03 s, RMSE 0.025; 10% AIV truncation uses 66.6 MB, 5.13 s, RMSE 0.026; 1% AIV truncation uses 60.7 MB, 4.57 s, RMSE 0.028; 10% ABV truncation uses 154.7 MB, 5.08 s, RMSE 0.032; 1% ABV truncation uses 77.4 MB, 5.18 s, RMSE 0.116; 1 CPCA representative uses 71.2 MB, 5.14 s, RMSE 0.053 [S1, unofficial]. Equal-time rendering on the Forest scene achieves an RMSE of 0.042 compared to PT Reference when rendering for 1 second with 2 ray samples per pixel and 5 NEE samples per ray sample [S1, unofficial].
*   **When to Use:** Suitable for large, complex scenes with high geometric complexity and instancing, where explicit rendering is infeasible due to memory constraints [S1, unofficial].
*   **When Not to Use:** Not suitable for small scenes where explicit representation is more efficient [S1, unofficial]. The current implementation focuses on direct illumination; extending to global illumination would require modeling multiple scattering between different parts of the scene [S1, unofficial].

## Background
The Aggregated Bidirectional Scattering Distribution Function (ABSDF) method was presented in the paper "Efficient Scene Appearance Aggregation for Level-of-Detail Rendering" by Yang Zhou, Tao Huang, Ravi Ramamoorthi, Pradeep Sen, and Ling-Qi Yan, published in October 2024 [S1, unofficial]. The method addresses the challenge of rendering large, complex scenes with high geometric detail by aggregating the appearance of surfaces within a volume into a compact representation [S1, unofficial]. It builds upon previous work in appearance aggregation and LoD rendering, aiming to provide a scalable solution for physically based rendering of massive scenes [S1, unofficial].

## Sources
[S1] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
