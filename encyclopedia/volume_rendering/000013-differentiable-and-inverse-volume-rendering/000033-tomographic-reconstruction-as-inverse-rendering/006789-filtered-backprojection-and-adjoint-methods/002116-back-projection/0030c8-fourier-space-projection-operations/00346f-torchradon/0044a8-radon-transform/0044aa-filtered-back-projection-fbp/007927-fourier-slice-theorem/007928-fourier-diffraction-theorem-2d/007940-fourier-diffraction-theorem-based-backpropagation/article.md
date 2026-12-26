# Fourier Diffraction Theorem based backpropagation

Also called: Backpropagation Algorithm, Two-Dimensional Backpropagation Algorithm

## Overview
The Fourier Diffraction Theorem based backpropagation algorithm solves the inverse scattering problem by reconstructing the scattering potential $f(\mathbf{r})$ directly from measured scattered field data $\widehat{U}_{B,\phi_0}(k_{Dx})$ [S1, unofficial]. It accounts for diffraction effects by mapping data from circular arcs in Fourier space rather than straight lines, as described in [Fourier Diffraction Theorem (2D)](24143-fourier-diffraction-theorem-2d.md) [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Scattered field data $\widehat{U}_{B,\phi_0}(k_{Dx})$ sampled at detector coordinates $k_{Dx}$ for various acquisition angles $\phi_0$ [S1, unofficial].
*   **Parameters:** Wavenumber $k_m$, scattering strength parameter $M$, distance parameter $l_D$, aperture factor $a_0$ [S1, unofficial].
*   **Output:** Reconstructed scattering potential $f(\mathbf{r})$ in spatial coordinates $\mathbf{r} = (x, z)$ [S1, unofficial].

**Data Structures**
The input data is stored as a 2D array indexed by angle $\phi_0$ and detector coordinate $k_{Dx}$ [G]. The output is a 2D grid representing the spatial domain [G].

**Steps**
1.  Initialize a complex-valued output grid for $\mathbf{r}$ [G].
2.  Iterate over acquisition angles $\phi_0$ from $0$ to $2\pi$ [S1, unofficial].
3.  For each $\phi_0$, define unit vectors $\mathbf{s}_0 = (-\sin \phi_0, \cos \phi_0)$ and $\mathbf{t}_\perp = (\cos \phi_0, \sin \phi_0)$ [S1, unofficial].
4.  Iterate over detector samples $k_{Dx}$ [G].
5.  Check validity: ensure $|k_{Dx}| < k_m$ [S1, unofficial].
6.  Compute phase term 1: $\Phi_1 = -i k_m M l_D$ [S1, unofficial].
7.  Compute effective wavevector: $\mathbf{k}_{\text{eff}} = k_{Dx} \mathbf{t}_\perp + k_m(M - 1) \mathbf{s}_0$ [S1, unofficial].
8.  Compute phase term 2: $\Phi_2 = i \mathbf{k}_{\text{eff}} \cdot \mathbf{r}$ [S1, unofficial].
9.  Accumulate weighted contribution: $\Delta f(\mathbf{r}) \leftarrow \Delta f(\mathbf{r}) + |k_{Dx}| \widehat{U}_{B,\phi_0}(k_{Dx}) \exp(\Phi_1) \exp(\Phi_2) \Delta k_{Dx} \Delta \phi_0$ [G].
10. Finalize: Multiply the accumulated sum by the global constant factor $C = -\frac{i k_m}{a_0 (2\pi)^{3/2}}$ [S1, unofficial].

**Formula**
The final reconstruction formula is derived by transforming the inverse Fourier integral from $(k_x, k_z)$ to $(k_{Dx}, \phi_0)$ [S1, unofficial]:
$$ f(\mathbf{r}) = -\frac{i k_m}{a_0 (2\pi)^{3/2}} \int_{-\infty}^{\infty} dk_{Dx} \int_{0}^{2\pi} d\phi_0 \, |k_{Dx}| \, \widehat{U}_{B,\phi_0}(k_{Dx}) \, \exp(-i k_m M l_D) \, \exp\left[i \left( k_{Dx} \mathbf{t}_\perp + k_m(M - 1) \mathbf{s}_0 \right) \cdot \mathbf{r} \right] $$

**Coordinate Transform and Jacobian**
The transformation from rotated Fourier space $\mathbf{k}'$ to non-rotated $\mathbf{k}$ is given by $\mathbf{k} = D_{\phi_0} \mathbf{k}'$ [S1, unofficial]:
$$ k_x = k_{Dx} \cos \phi_0 - \left[ \sqrt{k_m^2 - k_{Dx}^2} - k_m \right] \sin \phi_0 $$
$$ k_z = k_{Dx} \sin \phi_0 + \left[ \sqrt{k_m^2 - k_{Dx}^2} - k_m \right] \cos \phi_0 $$
The Jacobian determinant for this transform is:
$$ \det(J) = \frac{k_m k_{Dx}}{\sqrt{k_m^2 - k_{Dx}^2}} $$
The factor $1/2$ in the intermediate integral accounts for the double coverage of Fourier space when integrating $\phi_0$ from $0$ to $2\pi$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def backpropagation(U_B, k_Dx_grid, phi_0_grid, k_m, M, l_D, a_0, r_grid):
    """
    Reconstruct scattering potential f(r) using Fourier Diffraction Theorem based backpropagation.
    
    Args:
        U_B: ndarray, shape (N_phi, N_kdx). Scattered field data [S1, unofficial].
        k_Dx_grid: ndarray, shape (N_kdx,). Detector coordinates $k_{Dx}$ [S1, unofficial].
        phi_0_grid: ndarray, shape (N_phi,). Acquisition angles in radians [S1, unofficial].
        k_m: float. Wavenumber [S1, unofficial].
        M: float. Scattering parameter [S1, unofficial].
        l_D: float. Distance parameter [S1, unofficial].
        a_0: float. Aperture factor [S1, unofficial].
        r_grid: ndarray, shape (Ny, Nx, 2). Spatial coordinates (x, z) [G].
        
    Returns:
        f: ndarray, shape (Ny, Nx). Reconstructed potential [S1, unofficial].
    """
    # Initialize output grid [G]
    f = np.zeros_like(r_grid[..., 0], dtype=np.complex128)
    
    # Compute constant factor C [S1, unofficial]
    const_factor = -1j * k_m / (a_0 * (2 * np.pi)**1.5)
    
    # Compute |k_Dx| as part of the integrand [S1, unofficial]
    abs_kdx = np.abs(k_Dx_grid)
    
    # Discretization step sizes for Riemann sum integration [G]
    dk = k_Dx_grid[1] - k_Dx_grid[0]
    dphi = phi_0_grid[1] - phi_0_grid[0]
    
    # Iterate over angles and detector samples [S1, unofficial]
    for i, phi in enumerate(phi_0_grid):
        # Define unit vectors s0 and t_perp [S1, unofficial]
        s0 = np.array([-np.sin(phi), np.cos(phi)])
        t_perp = np.array([np.cos(phi), np.sin(phi)])
        
        # Compute phase term 1: exp(-i * k_m * M * l_D) [S1, unofficial]
        phase1 = np.exp(-1j * k_m * M * l_D)
        
        # Compute axial component of wavevector: k_m * (M - 1) * s0 [S1, unofficial]
        k_axial = k_m * (M - 1) * s0
        
        for j, kdx in enumerate(k_Dx_grid):
            # Pitfall: Check validity constraint |k_Dx| < k_m [S1, unofficial]
            if np.abs(kdx) >= k_m:
                # The assumption (k_m M)^2 = k_m^2 - k_Dx^2 > 0 fails.
                # This region corresponds to evanescent waves or invalid sampling.
                continue
            
            # Vector decomposition: k_eff = k_Dx * t_perp + k_m(M-1)s0 [S1, unofficial]
            k_eff = kdx * t_perp + k_axial
            
            # Compute phase term 2: exp[i(k_{Dx} t_perp + k_m(M - 1) s_0) . r] [S1, unofficial]
            phase2 = np.exp(1j * np.sum(r_grid * k_eff, axis=-1))
            
            # Accumulate weighted contribution with integration step sizes [G]
            weight = abs_kdx[j] * U_B[i, j] * dk * dphi
            f += weight * phase1 * phase2
            
    # Apply global constant factor [S1, unofficial]
    f *= const_factor
    
    return f
```

**Parameters**
*   **Integration Range $\phi_0$:** $0$ to $2\pi$. Integration over $180^\circ$ is insufficient for homogeneous Fourier space coverage [S1, unofficial].
*   **Factor $1/2$:** Included in the derivation to average the double coverage of Fourier space [S1, unofficial].
*   **Constraint:** $|k_{Dx}| < k_m$ must hold for the standard formula [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Evanescent Waves:** If $|k_{Dx}| \ge k_m$, the term $\sqrt{k_m^2 - k_{Dx}^2}$ becomes imaginary, violating the assumption $(k_m M)^2 = k_m^2 - k_{Dx}^2 > 0$ required for the standard formula [S1, unofficial].
*   **Fourier Coverage:** Using only $0$ to $\pi$ leads to incomplete coverage in Fourier space [S1, unofficial].

## Operating characteristics
*   **Complexity:** The algorithm involves a double integral over $k_{Dx}$ and $\phi_0$. For discrete data with $N_{kdx}$ samples and $N_{\phi}$ angles, and a reconstruction grid of size $N_r$, the complexity is $O(N_{kdx} \cdot N_{\phi} \cdot N_r)$ [G].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** The reconstruction scales linearly with the constant factor $-\frac{i k_m}{a_0(2\pi)^{3/2}}$ and includes a $1/2$ averaging factor for double Fourier space coverage [S1, unofficial].
*   **Limitations:** Requires full $2\pi$ angular coverage for accurate reconstruction [S1, unofficial].

## Background
The backpropagation algorithm is presented as a solution to the inverse scattering problem derived via coordinate transforms in Fourier space [S1, unofficial]. It is used in the context of diffraction tomography [S1, unofficial].

## Sources
[S1] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)
