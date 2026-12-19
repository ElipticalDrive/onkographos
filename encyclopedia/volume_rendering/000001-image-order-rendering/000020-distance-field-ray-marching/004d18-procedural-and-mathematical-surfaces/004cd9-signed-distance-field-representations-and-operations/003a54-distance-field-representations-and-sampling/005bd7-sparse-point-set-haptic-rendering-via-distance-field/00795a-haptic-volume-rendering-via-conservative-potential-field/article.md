# Haptic Volume Rendering via Conservative Potential Field

Also called: CSRBF-based Haptic Rendering, Direct visual and haptic volume rendering, Haptic volume rendering via potential/force field, Potential Field Haptics, Potential-based haptic rendering

## Overview
This method generates continuous haptic force fields directly from volumetric medical data without requiring intermediate mesh generation or surface definition [S1]. It solves the problem of unstable or discrete haptic feedback in stiff objects by computing a $C^2$-continuous conservative potential field shaped by compactly supported radial basis functions (CSRBFs) placed at voxel positions [S1].

## How it works
**Inputs:**
*   Volumetric data: A set of $N$ voxels [S1].
*   For each voxel $i$: position $\mathbf{v}_i = (v_{i,x}, v_{i,y}, v_{i,z})^T$ and opacity $\alpha_i \in [0, 1]$ [S1].
*   Haptic device end-effector position: $\mathbf{q} = (q_x, q_y, q_z)^T$ [S1].
*   Parameters: Weight scaling factor $c$, influence radius $r^* = (r_x^*, r_y^*, r_z^*)^T$ [S1].

**Outputs:**
*   Haptic force vector $\mathbf{F}(\mathbf{q})$ applied to the haptic device [S1].

**Data Structures:**
*   Voxel list: Array of structures containing $\mathbf{v}_i$ and $\alpha_i$ [S1].
*   No spatial acceleration structure is explicitly defined in the source, though computation is limited to voxels within the influence radius [S1].

**Steps:**

1.  **Compute Normalized Distance:** For the current end-effector position $\mathbf{q}$, calculate the normalized distance $r_i(\mathbf{q})$ to each voxel $i$ [S1]:
    $$r_i(\mathbf{q}) = \sqrt{\left(\frac{q_x - v_{i,x}}{r_x^*}\right)^2 + \left(\frac{q_y - v_{i,y}}{r_y^*}\right)^2 + \left(\frac{q_z - v_{i,z}}{r_z^*}\right)^2}$$
    If $r_i(\mathbf{q}) > 1$, the voxel does not contribute to the potential at $\mathbf{q}$ [S1].

2.  **Compute CSRBF Kernel Value:** For each voxel where $r_i(\mathbf{q}) \leq 1$, compute the kernel value $f[r_i(\mathbf{q})]$ using the Wendland type compact support function [S1]:
    $$f[r_i(\mathbf{q})] = (1 - r_i(\mathbf{q}))^4 (4r_i(\mathbf{q}) + 1)$$
    If $r_i(\mathbf{q}) > 1$, $f[r_i(\mathbf{q})] = 0$ [S1].

3.  **Compute Potential Field:** Calculate the scalar potential $\phi(\mathbf{q})$ as a weighted sum of CSRBFs normalized by the sum of the basis functions [S1]:
    $$\phi(\mathbf{q}) = \frac{\sum_{i=1}^N \alpha_i f[r_i(\mathbf{q})]}{\sum_{i=1}^N f[r_i(\mathbf{q})]}$$
    The denominator sums over all $N$ voxels, but terms where $r_i > 1$ evaluate to zero [S1].

4.  **Compute Haptic Force:** Calculate the force $\mathbf{F}(\mathbf{q})$ as the negative gradient of the potential field, scaled by $c$ [S1]:
    $$\mathbf{F}(\mathbf{q}) = -c \nabla \phi(\mathbf{q})$$
    The gradient $\nabla \phi(\mathbf{q})$ is computed analytically using the chain rule on the CSRBF kernel derivatives with respect to $\mathbf{q}$ [G].

5.  **Apply Force:** Apply $\mathbf{F}(\mathbf{q})$ to the haptic device [S1].

6.  **Clamping/Stopping:** The force field stops users approximately 0.5 mm before actual collision with the object surface [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_haptic_force(q, voxels, c, r_star):
    """
    Computes the haptic force at position q using CSRBF-based potential field.
    
    Args:
        q: tuple (qx, qy, qz) - End-effector position.
        voxels: list of dicts, each with 'v' (tuple vx, vy, vz) and 'alpha' (float 0-1).
        c: float - Weight scaling factor (stiffness).
        r_star: tuple (rx_star, ry_star, rz_star) - Influence radius.
        
    Returns:
        tuple (Fx, Fy, Fz) - Haptic force vector.
    """
    qx, qy, qz = q
    rx_star, ry_star, rz_star = r_star
    
    N_val = 0.0
    D_val = 0.0
    grad_N_x = 0.0
    grad_N_y = 0.0
    grad_N_z = 0.0
    grad_D_x = 0.0
    grad_D_y = 0.0
    grad_D_z = 0.0
    
    for voxel in voxels:
        vx, vy, vz = voxel['v']
        alpha = voxel['alpha']
        
        # Step 1: Normalized distance
        dx = (qx - vx) / rx_star
        dy = (qy - vy) / ry_star
        dz = (qz - vz) / rz_star
        
        r_i = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        # Step 2: Kernel value and derivative
        if r_i <= 1.0:
            # f(r) = (1-r)^4 * (4r + 1)
            # df/dr = -20 * r * (1-r)^3
            f_i = (1 - r_i)**4 * (4 * r_i + 1)
            df_dr = -20 * r_i * (1 - r_i)**3
            
            # Chain rule: df/dqx = df/dr_i * dr_i/dqx
            # dr_i/dqx = (qx - vx) / (r_i * (rx_star)^2)
            if r_i > 1e-9:
                dr_dqx = dx / (r_i * rx_star)
                dr_dqy = dy / (r_i * ry_star)
                dr_dqz = dz / (r_i * rz_star)
            else:
                dr_dqx = 0.0
                dr_dqy = 0.0
                dr_dqz = 0.0
                
            df_dqx = df_dr * dr_dqx
            df_dqy = df_dr * dr_dqy
            df_dqz = df_dr * dr_dqz
            
            # Accumulate Numerator (N) and Denominator (D)
            N_val += alpha * f_i
            D_val += f_i
            
            # Accumulate Gradients
            grad_N_x += alpha * df_dqx
            grad_N_y += alpha * df_dqy
            grad_N_z += alpha * df_dqz
            
            grad_D_x += df_dqx
            grad_D_y += df_dqy
            grad_D_z += df_dqz
            
    # Step 3: Compute Potential and Gradient
    if D_val == 0:
        return (0.0, 0.0, 0.0)
        
    phi = N_val / D_val
    
    # grad(phi) = (grad(N)*D - N*grad(D)) / D^2
    denom_sq = D_val * D_val
    
    grad_phi_x = (grad_N_x * D_val - N_val * grad_D_x) / denom_sq
    grad_phi_y = (grad_N_y * D_val - N_val * grad_D_y) / denom_sq
    grad_phi_z = (grad_N_z * D_val - N_val * grad_D_z) / denom_sq
    
    # Step 4: Force
    Fx = -c * grad_phi_x
    Fy = -c * grad_phi_y
    Fz = -c * grad_phi_z
    
    return (Fx, Fy, Fz)
```

**Parameters:**
*   $c$ (Weight scaling factor): Controls stiffness. Typical value: $c = 11$ for skull data [S1].
*   $r^*$ (Influence radius): Defines spatial extent of CSRBFs. Typical value: $r^* = 4s$, where $s$ is voxel size [S1]. For the skull dataset, $r^* = (1.952, 1.952, 2.800)^T$ mm [S1].
*   $\alpha_i$ (Voxel opacity): Weight for voxel $i$. Range $[0, 1]$ [S1].

**Edge Cases and Pitfalls:**
*   **Influence Radius Trade-off:** High $r^*$ causes loss of haptic detail and force fields spanning beyond the object surface [S1]. Low $r^*$ causes high force gradients at surfaces, leading to instability due to mechanical properties of the haptic device [S1]. Value combinations resulting in forces/stiffness exceeding device capabilities must be discarded [S1].
*   **Homogeneous Regions:** The method renders zero forces in areas of uniform opacity [S1]. This may not provide appropriate feedback for a tool positioned inside an object, as it does not actively push the tool out [S1].
*   **Clipping:** Clipping planes are implemented by ignoring voxel opacities on one side of the plane [S1]. Tissue removal is implemented by zeroing corresponding voxel opacities [S1].

## Operating characteristics
*   **Time Complexity:** The computational cost is limited because the force at position $\mathbf{q}$ only depends on CSRBFs located at voxel positions $\mathbf{v}_i$ within the radius of influence (where $r_i \leq 1$) [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In a path-following experiment with 8 participants, median task completion time was 33.630 s with haptics vs 42.624 s without [S1]. Median distance to skull surface was 0.394 mm vs 1.281 mm without haptics [S1].
*   **Strengths:** Guarantees $C^2$-continuous potential field even with discrete voxel inputs [S1]. No mesh generation required [S1]. Allows straightforward adaptation of the force field for dynamic changes such as clipping or tissue removal [S1].
*   **Limitations:** Renders no forces in homogeneous areas, which may be inappropriate for internal tool positioning [S1]. Stability is sensitive to the choice of $r^*$ and $c$ relative to the haptic device's mechanical limits [S1].
*   **When to use:** Immersive VR exploration of medical volume data, surgical simulation (e.g., pedicle screw placement), and real-time clipping plane interaction [S1].
*   **When not to use:** When accurate feedback inside homogeneous objects is required without additional force fields such as opacity-dependent viscosity [S1].

## Background
*   **Origin:** Proposed by B. Faludi and E. I. Zoller [S1].
*   **History:** Previous methods by Avila and Sobierajski derived haptic forces from voxel opacities but produced discrete forces at voxel resolution and unstable feedback on stiff objects [S1]. This method improves upon that by using CSRBFs to ensure continuity [S1].
*   **Usage:** Used for immersive VR exploration of medical volume data, surgical simulation, and patient-specific surgical planning [S1].

## Sources
[S1] Direct Visual and Haptic Volume Rendering of Medical Data Sets for an Immersive Exploration in Virtual Reality, https://doi.org/10.1007/978-3-030-32254-0_4, fetched 2026-10-26
