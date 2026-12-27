# Pixel Boundary Sampling

Also called: Boundary Integral for Pixel Filters, Silhouette Integral Method

## Overview
Pixel Boundary Sampling is a technique in differentiable rendering that handles discontinuities at pixel filter boundaries by explicitly integrating over the boundary, allowing the use of box filters instead of Gaussian filters to reduce variance [S1]. It builds on [Boundary Sampling Methods](21571-boundary-sampling-methods.md) and sets itself apart from alternatives like the unbounded Gaussian filter approach by avoiding the extra variance introduced by the derivative of Gaussian weights in the divergence term [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The pixel domain $\mathcal{U}$, the silhouette region $\mathcal{U}_{\text{sil}}$, the warp field $\mathcal{V}$, and the radiance $L$ [S1].
*   **Output:** The silhouette integral $I_{\text{sil}}$ [S1].

**Data Structures:**
*   $\mathcal{U}_b$: The pixel filter boundary, defined as the set of axis-aligned line segments bounding the pixel domain $\mathcal{U}$ [S1].
*   $\mathbf{n}_b$: The outward-pointing normal vector of the pixel filter boundary $\mathcal{U}_b$ [S1].

**Steps:**
1.  Define the unbounded space $\mathcal{U}_\infty$ containing the pixel domain $\mathcal{U}$ [S1].
2.  Split the integral domain into two parts: the region inside the pixel filter but outside the silhouette ($\mathcal{U} \setminus \mathcal{U}_{\text{sil}}$) and the region outside the pixel filter but excluding the boundary ($(\mathcal{U}_\infty \setminus \mathcal{U}) \setminus \mathcal{U}_b$) [S1].
3.  Apply the divergence theorem to the second area integral (the region outside the pixel filter) to convert it into a boundary integral over $\mathcal{U}_b$ [S1].
4.  Compute the final integral using the derived formula [S1].

**Formulas:**
The silhouette integral $I_{\text{sil}}$ is initially split as:
$$I_{\text{sil}} = \int_{\mathcal{U} \setminus \mathcal{U}_{\text{sil}}} \nabla \cdot (L\mathcal{V}) + \int_{(\mathcal{U}_\infty \setminus \mathcal{U}) \setminus \mathcal{U}_b} \nabla \cdot (L\mathcal{V}) \quad (15)$$

Applying the divergence theorem to the second term yields:
$$I_{\text{sil}} = \int_{\mathcal{U} \setminus \mathcal{U}_{\text{sil}}} \nabla \cdot (L\mathcal{V}) - \oint_{\mathcal{U}_b} L(\mathcal{V} \cdot \mathbf{n}_b) \quad (16)$$

Where:
*   $I_{\text{sil}}$ is the silhouette integral [S1].
*   $\mathcal{U}$ is the pixel domain [S1].
*   $\mathcal{U}_{\text{sil}}$ is the silhouette region [S1].
*   $\mathcal{U}_\infty$ is the unbounded space [S1].
*   $\mathcal{U}_b$ is the pixel filter boundary [S1].
*   $L$ is radiance [S1].
*   $\mathcal{V}$ is the warp field [S1].
*   $\mathbf{n}_b$ is the outward pointing normal of the pixel filter boundary [S1].
*   The negative sign accounts for considering regions outside the pixel filter [S1].

**Parameters:**
*   **Filter type:** Box filter. This is chosen to avoid the extra variance introduced by the derivative of Gaussian weights in the divergence [S1].

**Edge Cases and Pitfalls:**
*   **Gaussian Filter Variance:** Using an unbounded Gaussian filter to avoid boundary complexity introduces extra variance due to the variation in pixel filters in the divergence [S1].
*   **Boundary Discontinuity:** The product $L\mathcal{V}$ does not vanish smoothly at the pixel filter boundary $\mathcal{U}_b$, necessitating the explicit boundary integral [S1].
*   **Sampling $\mathcal{U}_b$:** Unlike silhouette boundaries in $\mathcal{U}_{\text{sil}}$, $\mathcal{U}_b$ is easy to sample since it only contains axis-aligned line segments of equal length [S1].

## Operating characteristics
Not given in the sources.

## Background
The technique was developed to address the complexity of handling pixel filter boundaries that arises when using box filters, which are preferred for their lower variance compared to Gaussian filters [S1]. Prior approaches by Loubet et al. [2019] and Bangaru et al. [2020] used unbounded Gaussian filters to avoid boundary complexity, but this introduced extra variance due to the variation in pixel filters in the divergence [S1].

## Sources
[S1] Differentiable Rendering of Neural SDFs through Reparameterization, https://doi.org/10.1145/3550469.3555397, fetched 2026-10-26
