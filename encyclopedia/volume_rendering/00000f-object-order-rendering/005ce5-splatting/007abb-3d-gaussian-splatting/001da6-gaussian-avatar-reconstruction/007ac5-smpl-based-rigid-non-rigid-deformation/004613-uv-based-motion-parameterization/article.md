# UV-based motion parameterization

Also called: Motion parameterization scheme

## Overview
UV-based motion parameterization models dynamic human motion by reparameterizing 3D space-time query points into a lower-dimensional 2D surface-time domain [S1]. It solves the high-dimensional motion field learning problem by exploiting the prior that human deformation occurs primarily at the surface level, distinguishing it from volumetric space-time parameterizations [S1].

## How it works
The method transforms query points from world space to a canonical space and then reparameterizes them for a residual deformation network [S1].

**Inputs and Outputs:**
*   **Inputs:** Canonical 3D point $x$, pose parameters $\rho$, skinning weights $w$, time $t$, and UV coordinates $(u, v)$ associated with the point on the parametric mesh [S1].
*   **Outputs:** Residual deformation $\Delta\Phi(u, v, t)$ and the final deformed position $\Phi(x, w, u, v, \rho, t)$ [S1].

**Data Structures:**
*   **UV Coordinates:** A 2D vector $(u, v)$ mapping the 3D point to the surface of the parametric model [S1].
*   **Time:** A scalar $t$ representing the frame index or normalized time [S1].
*   **Hash Encoding:** Multiresolution hash encoding $\psi_{res}$ applied to the input vector $(u, v, t)$ [S1].

**Steps:**
1.  **Canonical Mapping:** Transform the query point $x$ from world space to the canonical rest pose using SMPL parameters to obtain its UV coordinates $(u, v)$ [S1].
2.  **Parameterization:** Concatenate the current time $t$ with the UV coordinates $(u, v)$ to form the motion parameterization input vector $\mathbf{z} = [u, v, t]$ [S1].
3.  **Encoding:** Apply multiresolution hash encoding $\psi_{res}$ to the input vector $\mathbf{z}$ [S1].
4.  **Residual Prediction:** Feed the encoded input into a residual deformation network $MLP_{res}$ to regress the residual deformation $\Delta\Phi$ [S1].
5.  **Final Deformation:** Combine the rigid LBS deformation $\Phi_{LBS}$ with the predicted residual $\Delta\Phi$ to obtain the final deformed position [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_deformation(x, w, rho, t, u, v):
    # Step 1: Canonical mapping
    # Sources do not specify the exact inverse deformation implementation [S1].
    
    # Step 2: Parameterization
    z = [u, v, t]
    
    # Step 3: Encoding
    # Multiresolution hash encoding applied to z [S1]
    z_encoded = z  # Hash encoding output
    
    # Step 4: Residual prediction
    # MLP_res forward pass [S1]
    delta_phi = z_encoded  # Residual deformation output
    
    # Step 5: Final deformation
    # LBS deformation defined in parent article [G]
    phi_lbs = x  # Placeholder for LBS output
    phi_final = phi_lbs + delta_phi
    
    return phi_final, delta_phi
```

**Formulas:**
The residual deformation is defined as:
$$ \Delta\Phi(u, v, t) = MLP_{res} (\psi_{res} (u, v, t)) $$
where $\Delta\Phi$ is the residual deformation vector [S1].

The full human motion at frame $t$ is defined as:
$$ \Phi(x, w, u, v, \rho, t) = \Phi_{LBS} (x, w, \rho) + \Delta\Phi(u, v, t) $$
where $\Phi_{LBS}$ is the rigid deformation obtained via Linear Blend Skinning [S1].

**Parameters:**
*   **Network Architecture:** $MLP_{res}$ is a multi-layer perceptron [S1]. The specific depth and width are not given in the sources, but it is noted that a larger network is used when comparing against positional encoding of $(x, t)$ [S1].
*   **Hash Encoding:** Multiresolution hash encoding $\psi_{res}$ is used [S1].

**Edge Cases and Pitfalls:**
*   **Dimensionality:** Using naive $(x, y, z, t)$ encoding requires learning a much higher-dimensional space, leading to slower convergence and higher memory usage [S1].
*   **Surface Prior:** The method relies on the observation that typical human motion happens at a surface level rather than a volumetric level, reducing the 4D volumetric motion to the 3D surface-time domain [S1].

## Subtopics

### Residual Deformation Module
A module that regresses residual deformation $\Delta\Phi$ to refine surface geometry [S1]. It uses the UV-based motion parameterization to reduce dimensionality from 4D space-time to 3D surface-time [S1]. It concatenates time $t$ with UV coordinates $(u, v)$, applies multiresolution hash encoding $\psi_{res}$, and feeds the result through $MLP_{res}$ to regress $\delta$ (denoted as $\Delta\Phi$) [S1]. The full motion is $\Phi(x, w, u, v, \rho, t) = \Phi_{LBS} (x, w, \rho) + \Delta\Phi(u, v, t)$ [S1].

### Cqrtuvw¡BCDE
A method evaluated in Tables gI! and gR!, likely involving coordinate-based or UV-parameterized neural fields for dynamic human reconstruction [S2, unofficial]. Reported metrics include PSNR, SSIM, and LPIPS values for various configurations, such as `%"8 )!! !'8 !"* "8 <%* %#` and `)"<8 !*% !'8 *%" "8 <!* %*!` [S2, unofficial].

## Operating characteristics
*   **Memory Efficiency:** The $(u, v, t)$ parameterization is significantly more memory efficient than $(x, t)$ or other 4D space-time encodings due to lower dimensionality [S1].
*   **Convergence Speed:** By reducing the dimensionality of the motion field, the method boosts convergence rate [S1]. It can be optimized at 1/100 of the time of previous methods [S1].
*   **Performance:** Given a 100-frame monocular video of $512 \times 512$ resolution, the method can produce photorealistic free-viewpoint videos in minutes on an RTX 3090 GPU [S1].
*   **Comparison:** $(u, v, t)$ outperforms alternative inputs such as positional encoded $(x, t)$, hash encoded $x$ with per-frame learnable latent codes, and hash encoded $x$ with pose parameters [S1].

## Background
The method was introduced in "Learning Neural Volumetric Representations of Dynamic Humans in Minutes" [S1]. It is inspired by displacement map and bump map techniques from traditional Computer Graphics pipelines [S1]. The key observation is that typical human motion happens at a surface level rather than a volumetric level, allowing the reduction of 4D volumetric motion to the 3D surface-time domain [S1].

## Sources
[S1] Learning Neural Volumetric Representations of Dynamic Humans in Minutes, https://doi.org/10.1109/cvpr52729.2023.00846, fetched 2026-10-30
[S2] Acceleration Approach for Neural Radiance Field in Dynamic 3D Human Reconstruction, https://doi.org/10.19678/j.issn.1000-3428.0069317, fetched 2026-10-27 (unofficial)
