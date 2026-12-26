# Optimal Projection Angle Selection via Mutual Information Minimization

Also called: Information theoretic projection angle selection, Information-Theoretic Angle Selection, Information-theoretic tomography angle selection, MI-based angle optimization, Mutual Information Optimization, Optimal Projection Angles

## Overview
This method selects the optimal set of projection angles $\theta_i$ for tomographic reconstruction by minimizing the posterior entropy of the inferred 3D volume $H(\mathcal{D}|\mathcal{X})$ [S1, unofficial]. It operates on the principle that maximizing the joint entropy of the observed projections $H(\mathcal{X})$ reduces the uncertainty about the underlying data, assuming the noise entropy $H(\mathcal{X}|\mathcal{D})$ is independent of angle choice [S1, unofficial]. Unlike [Explicit Radon Transform Analysis](9108-explicit-radon-transform-analysis.md) which relies on geometric completeness, or [Signal-to-Noise Ratio (SNR) for Tomography](14356-signal-to-noise-ratio-snr-for-tomography.md) which focuses on measurement fidelity, this approach uses information theory to quantify redundancy between views [S1, unofficial]. It sets itself apart by approximating higher-order statistical dependencies as pairwise mutual information (MI), allowing for efficient numerical optimization of angle configurations [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   $N$: The number of desired projection angles [S1, unofficial].
*   $\Sigma$: The covariance matrix of the 3D data distribution (often assumed axisymmetric Gaussian $\sigma^2 I$ for analytical simplification) [S1, unofficial].
*   $\sigma_0$: The standard deviation of additive i.i.d. Gaussian noise in the projections [S1, unofficial].
*   Geometry type: Parallel beam or Cone beam (determines periodicity and Fourier coefficients) [S1, unofficial].
*   Cone angle $\phi$ (for cone beam): Defined by source-to-origin distance $L$ and data spread $\sigma$, where $\tan(\phi/2) = \sigma/L$ [S1, unofficial].

**Outputs:**
*   A set of optimal angles $\Theta = \{\theta_1, \dots, \theta_N\}$ that minimizes the sum of pairwise mutual information terms [S1, unofficial].

### Data Structures
*   **Fourier Coefficients Table ($A$):** A lookup table mapping cone angles $\phi$ to Fourier coefficients $a_k$ for $k=0,\dots,6$ [S1, unofficial].
    *   Structure: Array of shape $(M, 7)$, where $M$ is the number of discrete cone angles (e.g., 4 for $\phi \in \{10^\circ, 15^\circ, 20^\circ, 25^\circ\}$) [S1, unofficial].
    *   Fields: $a_0, a_1, a_2, a_3, a_4, a_5, a_6$ [S1, unofficial].
    *   Default values (for $\varepsilon = 0.1$):
        *   $\phi=10^\circ$: $[0.66, -0.02, -0.46, -0.01, -0.13, 0.0, -0.01]$
        *   $\phi=15^\circ$: $[0.67, -0.05, -0.43, -0.03, -0.12, -0.01, -0.01]$
        *   $\phi=20^\circ$: $[0.69, -0.10, -0.39, -0.05, -0.10, -0.01, -0.02]$
        *   $\phi=25^\circ$: $[0.73, -0.16, -0.29, -0.07, -0.08, -0.02, -0.02]$ [S1, unofficial].

### Steps

1.  **Define Pairwise Mutual Information Function:**
    Calculate the mutual information $I(\alpha_{ij})$ between two projections separated by angular distance $\alpha_{ij} = |\theta_j - \theta_i|$ [S1, unofficial].
    
    *Analytical Form (Axisymmetric Gaussian):*
    For an axisymmetric Gaussian prior with noise ratio $\varepsilon = \sigma_0^2/\sigma^2$:
    $$
    I(\alpha_{ij}) = -\frac{1}{2} \ln \left( 1 - \frac{\cos^2 \alpha_{ij}}{(1 + \varepsilon)^2} \right)
    $$
    where $\alpha_{ij}$ is in radians [S1, unofficial].
    
    *General Form (Non-axisymmetric):*
    If $\Sigma$ is not axisymmetric, use:
    $$
    I(\alpha_{ij}|\Sigma) = -\frac{1}{2} \ln \left( 1 - \frac{(\mathbf{b}_i^T \Sigma \mathbf{b}_j)^2}{(\sigma_0^2 + \mathbf{b}_i^T \Sigma \mathbf{b}_i)(\sigma_0^2 + \mathbf{b}_j^T \Sigma \mathbf{b}_j)} \right)
    $$
    where $\mathbf{b}_i = [1, 0]^T$ and $\mathbf{b}_j = [\cos \alpha_{ij}, \sin \alpha_{ij}]^T$ are direction vectors [S1, unofficial].

    *Surrogate Form (Cone Beam Approximation):*
    For cone beam geometries, the MI function is approximated using a Fourier series surrogate to capture decorrelation at $\pi$:
    $$
    I(\alpha) = -\frac{1}{2} \log \left( \sum_{k=0}^{6} a_k \cos(k\alpha) \right)
    $$
    where coefficients $a_k$ are retrieved from the Fourier Coefficients Table based on the cone angle $\phi$ [S1, unofficial].

2.  **Formulate Optimization Objective:**
    The goal is to maximize the joint entropy $H(\mathcal{X})$ [S1, unofficial]. Using the pairwise approximation:
    $$
    H(\mathcal{X}) \approx \sum_{i=1}^N H(\mathcal{X}_i) - \sum_{1 \le i < j \le N} I(\mathcal{X}_i; \mathcal{X}_j)
    $$
    Since marginal entropies $H(\mathcal{X}_i)$ are constant with respect to angle selection, minimizing the total pairwise MI minimizes the posterior entropy:
    $$
    \min_{\Theta} \sum_{1 \le i < j \le N} I(\theta_j - \theta_i)
    $$ [S1, unofficial].

3.  **Numerical Optimization:**
    Optimize the angles $\theta_i \in [0, 2\pi)$ to minimize the surrogate MI sum [S1, unofficial].
    
    *   **Odd $N$:** The optimal angles are uniformly distributed:
        $$
        \theta_i = \frac{2\pi i}{N}, \quad i=0,\dots,N-1
        $$ [S1, unofficial].
        
    *   **Even $N$ (Parallel Beam):** Angles divide the half-circle:
        $$
        \theta_i = \frac{\pi i}{N}, \quad i=0,\dots,N-1
        $$
        Note: Due to symmetry $I(\pi)=I(0)$, angles $\theta$ and $\theta+\pi$ are redundant [S1, unofficial].
        
    *   **Even $N$ (Cone Beam):** To increase angular separation and reduce MI, reflect some angles into the opposite half-circle [S1, unofficial].

4.  **Monte Carlo Verification (Optional):**
    To validate the MI model for specific cone angles:
    1.  Sample $N_{mc}=100,000$ points $(x,y)$ from $\mathcal{N}(0, I)$ [S1, unofficial].
    2.  Apply cone beam projection transform:
        $$
        \tilde{r} = \left\| x + (x-s) \frac{L-x \cdot n}{(x-s) \cdot n} - Ln \right\|
        $$
        where $s = [L\sin\theta, -L\cos\theta]$ and $n = [-\sin\theta, \cos\theta]$ [S1, unofficial].
    3.  Add Gaussian noise with $\sigma_0 = 0.1$ to the noiseless projections $\tilde{r}_1, \tilde{r}_2$ to obtain $r_1, r_2$ [S1, unofficial].
    4.  Compute correlation $\rho$ and MI: $I(\alpha) = -0.5 \log(1 - \rho)$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def calculate_pairwise_mi_parallel(alpha, sigma_0, sigma_data):
    """
    Calculates pairwise MI for parallel beam with axisymmetric Gaussian.
    alpha: angular separation in radians.
    sigma_0: noise std dev.
    sigma_data: data std dev.
    """
    epsilon = (sigma_0 / sigma_data) ** 2
    term = (np.cos(alpha) ** 2) / ((1 + epsilon) ** 2)
    # Guard against precision errors causing log(0) or complex results [G]
    term = np.minimum(term, 1.0 - 1e-10)
    return -0.5 * np.log(1 - term)

def calculate_pairwise_mi_cone_surrogate(alpha, coeffs):
    """
    Calculates surrogate MI for cone beam using Fourier coefficients.
    alpha: angular separation in radians.
    coeffs: list of 7 coefficients [a0, ..., a6].
    """
    sum_cos = sum(a * np.cos(k * alpha) for k, a in enumerate(coeffs))
    # Guard against log of negative number due to approximation bounds [G]
    sum_cos = np.maximum(sum_cos, 1e-10)
    return -0.5 * np.log(sum_cos)

def optimize_angles(N, geometry_type, cone_angle_deg=None, coeffs=None):
    """
    Returns optimal angles based on geometry type and N parity.
    """
    if geometry_type == "parallel":
        if N % 2 != 0:
            # Odd N: Uniform distribution over 2pi
            return np.linspace(0, 2 * np.pi, N, endpoint=False)
        else:
            # Even N: Uniform distribution over pi (half-circle)
            return np.linspace(0, np.pi, N, endpoint=False)
    elif geometry_type == "cone":
        if N % 2 != 0:
            return np.linspace(0, 2 * np.pi, N, endpoint=False)
        else:
            # Even N cone beam: Source states higher angular separation is achieved 
            # by reflecting some angles into the opposite half-circle.
            # Exact reflection pattern requires numerical optimization of the 
            # surrogate MI sum, which is not specified in the source.
            # Return half-circle baseline as reference.
            return np.linspace(0, np.pi, N, endpoint=False)
    else:
        raise ValueError("geometry_type must be 'parallel' or 'cone'")

def verify_mi_cone_mc(theta1, theta2, L, sigma_data, sigma_0):
    """
    Monte Carlo verification of MI for cone beam per source steps.
    """
    N_mc = 100000
    # 1. Sample points from axisymmetric Gaussian N(0, I)
    points = np.random.normal(0, 1, (N_mc, 2))
    
    # 2. Apply coordinate transform for both angles
    # Source sets theta1=0 for reference, but general case rotates vectors
    s1 = np.array([L * np.sin(theta1), -L * np.cos(theta1)])
    n1 = np.array([-np.sin(theta1), np.cos(theta1)])
    s2 = np.array([L * np.sin(theta2), -L * np.cos(theta2)])
    n2 = np.array([-np.sin(theta2), np.cos(theta2)])
    
    # Eq 8 implementation: distance from origin to projected point on detector plane
    def project_point(p, s, n, L):
        diff = p - s
        t = (L - np.dot(p, n)) / np.dot(diff, n)
        proj = p + diff * t - L * n
        return np.linalg.norm(proj, axis=1)
    
    r1_noisy = project_point(points, s1, n1, L) + np.random.normal(0, 0.1, N_mc)
    r2_noisy = project_point(points, s2, n2, L) + np.random.normal(0, 0.1, N_mc)
    
    # 3. Add Gaussian noise sigma_0=0.1 (hardcoded per source)
    # 4. Calculate correlation coefficient rho
    rho = np.corrcoef(r1_noisy, r2_noisy)[0, 1]
    
    # 5. Compute MI
    rho_clamped = np.clip(rho, -0.9999, 0.9999)
    return -0.5 * np.log(1 - rho_clamped)
```

### Parameters and Edge Cases
*   **Noise Level ($\varepsilon$):** The Fourier coefficients in Table 3 are tabulated for $\varepsilon = 0.1$ [S1, unofficial].
*   **Parallel Beam Symmetry:** For parallel beams, $I(\pi) = I(0)$ [S1, unofficial]. This forces all odd Fourier coefficients $a_k$ ($k=1,3,\dots$) to be zero [S1, unofficial].
*   **Cone Beam Decorrelation:** For cone beams, $I(\pi) < I(0)$ [S1, unofficial]. This necessitates non-zero odd coefficients to model the reduction in MI at $\pi$ [S1, unofficial].
*   **Periodicity:** The angular distance $\alpha_{ij}$ is symmetric ($\alpha_{ij} = \alpha_{ji}$) and periodic with $2\pi$ (or $\pi$ for parallel) [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Precomputation:** Fourier coefficients for the surrogate form are derived via Monte Carlo sampling ($N=100,000$ points) and tabulated once per cone angle configuration [S1, unofficial].
*   **Optimization:** For odd $N$, angles are computed directly via $\theta_i = 2\pi i/N$ [S1, unofficial]. For even $N$ with cone beams, it requires numerical optimization of the surrogate MI sum, scaling with $O(N^2)$ for pairwise evaluation [S1, unofficial].
*   **Memory:** Minimal. Requires storing $N$ angles and a small $7 \times M$ coefficient table [S1, unofficial].

### Measured Performance
*   The method identifies $0^\circ$ and $90^\circ$ as optimal for $N=2$ parallel projections, consistent with minimizing MI [S1, unofficial].
*   For cone beams, the method demonstrates that reflecting angles into the opposite half-circle for even $N$ yields better angular separation than simple half-circle uniform distribution [S1, unofficial].

### Strengths and Limitations
*   **Strengths:** Provides a principled, information-theoretic basis for angle selection. Handles both parallel and cone beam geometries. Simple closed-form angles for odd $N$ [S1, unofficial].
*   **Limitations:** Relies on the assumption that higher-order mutual information can be approximated by pairwise terms. Assumes Gaussian priors for the analytical form. The surrogate Fourier approximation may lose accuracy for extreme cone angles or noise levels not covered in the table [S1, unofficial].

## Background

### Origin and History
This method originates from the work on "Neural rendering enables dynamic tomography" [S1, unofficial]. It applies information theory to the problem of selecting projection angles in tomographic reconstruction, specifically within the context of neural rendering and differentiable rendering [S1, unofficial].

### Development
The approach builds on the postulate that minimizing the posterior entropy $H(\mathcal{D}|\mathcal{X})$ is equivalent to maximizing the joint entropy of projections $H(\mathcal{X})$ [S1, unofficial]. It distinguishes itself from photographic NeRF angle selection (which separates views by $180^\circ$) by recognizing that X-ray projections at $\theta$ and $\theta+\pi$ are not identical in cone beam geometry, leading to different optimal configurations [S1, unofficial].

## Sources

[S1] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
