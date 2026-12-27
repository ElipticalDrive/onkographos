# Convolution of Aggregated Microfacet and Surface NDF

Also called: Microfacet-NDF Convolution

## Overview
This method computes the effective normal distribution function (NDF) for a microflake participating medium by convolving the aggregated microfacet distribution $\hat{D}_{mic}$ with the surface NDF $p_N(n)$ [S1, unofficial]. It solves the problem of modeling how surface roughness and microflake orientation jointly affect scattering in single-scattering approximations [S1, unofficial]. It differs from sibling methods by explicitly representing the surface NDF as a mixture of SGGX distributions and approximating the convolution of each mixture component with the microfacet distribution as a single, roughened SGGX distribution, enabling efficient precomputed lookup rather than runtime integration [S1, unofficial].

## How it works
**Inputs:**
- Aggregated microfacet distribution $\hat{D}_{mic}$, represented as a mixture of lobes with weights $m_j$ and roughness parameters $\alpha_j$ [S1, unofficial].
- Surface NDF $p_N(n)$, represented as a mixture of $k$ SGGX lobes with weights $w_i$, eigenbases $R_i$, and anisotropic roughness $\alpha_i$ [S1, unofficial].

**Outputs:**
- Convolved NDF $D_{conv}(\omega_h)$, represented as a mixture of SGGX distributions [S1, unofficial].

**Data Structures:**
- **Mapping Table $M_3$**: A 3D lookup table storing the mapping $\alpha^+ = M_3(\alpha, \alpha_i)$ for convolving roughness parameters [S1, unofficial]. Exact sizes and bit packing are not given in the sources.
- **Inverse LTC Table $T_{LTC}^{-1}$**: A 1D table for the inverse Linearly Transformed Cosine transform, varying only with roughness [S1, unofficial].
- **Normalization Table $M_5$**: A 1D table storing the integral of the GGX distribution over the full sphere $S^2$ as a function of roughness $\alpha$ [S1, unofficial].

**Steps:**
1. Decompose mixtures: Represent the surface NDF as a sum of $k$ SGGX lobes: $p_N(n) = \sum_{i=1}^{k} w_i D_{sggx}(n; R_i, \alpha_i)$ [S1, unofficial]. Represent the aggregated microfacet distribution as a mixture of lobes with weights $m_j$ and roughness $\alpha_j$ [S1, unofficial].
2. Per-lobe convolution mapping: For each pair of lobes $(i, j)$, compute the effective roughness $\alpha^+_{ij}$ using the precomputed mapping table [S1, unofficial]. The eigenbasis $R_i$ remains fixed [S1, unofficial].
3. Construct convolved NDF: Sum the contributions of all lobe pairs to form the final convolved NDF [S1, unofficial].
4. Correction for conditioned angular domain: The method ignores Heaviside function terms $\mathbb{1}(n \cdot \omega_i)$ and $\mathbb{1}(n \cdot \omega_o)$ that restrict the integration domain to a spherical triangle, instead using an approximation that assumes constant contribution in the shape term [S1, unofficial]. The integration over the spherical triangle is solved using Linearly Transformed Cosines (LTC), with the inverse transform precomputed as $T_{LTC}^{-1}$ [S1, unofficial]. The denominator of the shape term is normalized using $M_5(\alpha)$ [S1, unofficial]. The smooth microfacet shadowing-masking term $G$ is multiplied post-convolution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_convolved_ndf(surface_lobes, micro_lobes, M3, M5):
    # surface_lobes: list of (w_i, R_i, alpha_i)
    # micro_lobes: list of (m_j, alpha_j)
    # M3: 3D lookup table function M3(alpha_surf, alpha_micro)
    # M5: 1D lookup table function M5(alpha)
    result = []
    for w_i, R_i, alpha_i in surface_lobes:
        for m_j, alpha_j in micro_lobes:
            # Fit beta distribution to alpha_j and query M3 for mapped roughness
            alpha_j_mapped = fit_beta_and_query_M3(alpha_j)  # [G] standard beta fitting step implied by source
            alpha_plus = M3(alpha_i, alpha_j_mapped)
            # Approximate per-lobe convolution as roughened SGGX
            D_conv_ij = D_sggx(R_i, alpha_plus)
            result.append((w_i * m_j, D_conv_ij))
    return result
```

**Formulas:**
- $D_{conv}(\omega_h) = \sum_{i=1}^{2} \sum_{j=1}^{k} w_i m_j D_{conv}(\omega_h)_{ij}$: Convolved NDF, where $w_i$ and $m_j$ are mixture weights, and $D_{conv}(\omega_h)_{ij}$ is the per-lobe convolution contribution [S1, unofficial].
- $D_{conv}(\omega_h)_{ij} \approx D_{sggx}(\omega; R_i, \alpha^+_{ij})$: Approximation of the per-lobe convolution as a roughened SGGX distribution with fixed eigenbasis $R_i$ and mapped roughness $\alpha^+_{ij}$ [S1, unofficial].
- $\alpha^+_{ij} = M_3(\alpha_i, M_3(\alpha_j))$: Mapped roughness, where $M_3$ is the 3D lookup table, $\alpha_i$ is the surface NDF lobe roughness, and $M_3(\alpha_j)$ is a shorthand for fitting a beta distribution to $\alpha_j$ and querying the table for the roughness of the $j$-th microfacet lobe [S1, unofficial].

**Parameters:**
- $M_3$: Stored as a 3D table [S1, unofficial]. Typical values are not given in the sources.
- $T_{LTC}^{-1}$: 1D table varying only with roughness [S1, unofficial].
- $M_5(\alpha)$: 1D table for the normalization term [S1, unofficial].

**Edge Cases and Pitfalls:**
- The constant contribution assumption in the shape term for the conditioned angular domain correction can cause under- or overestimates, resulting in slightly darker or brighter results and stretched lobe shapes compared to references [S1, unofficial].

## Subtopics

### Correction for Conditioned Angular Domain
An approximation technique for the conditioned angular domain in SGGX convolution, which assumes constant contribution in the shape term [S1, unofficial]. It uses a 1D table for the inverse LTC transform varying only with roughness, denoted $T_{LTC}^{-1}$, and a 1D table for the normalization term (integral of GGX over full sphere), denoted $M_5(\alpha)$ [S1, unofficial]. The constant contribution assumption can cause under- or overestimates, resulting in slightly darker or brighter results and stretched lobe shapes compared to references [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per lobe pair after precomputation, as it relies on table lookups for the mapping $M_3$ [S1, unofficial].
- **Memory Complexity**: Requires storage for the 3D mapping table $M_3$, the 1D inverse LTC table $T_{LTC}^{-1}$, and the 1D normalization table $M_5$ [S1, unofficial].
- **Strengths**: Efficient runtime evaluation; avoids expensive numerical integration; compact representation using SGGX mixtures [S1, unofficial].
- **Limitations**: Approximation errors due to the constant contribution assumption in the conditioned angular domain correction, leading to slight inaccuracies in lobe shape and intensity [S1, unofficial].

## Background
The method is described in "Efficient Scene Appearance Aggregation for Level-of-Detail Rendering" [S1, unofficial]. It builds on prior work in normal map filtering and specular shading antialiasing [S1, unofficial], as well as the SGGX distribution [Heitz et al. 2015] and Linearly Transformed Cosines [Heitz et al. 2016]. The convolution technique is inspired by Xu et al. [2013] [S1, unofficial].

## Sources
[S1] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
