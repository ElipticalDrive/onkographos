# Tensor Field Ray Bending
Also called: Bending rule, Ray direction update

## Overview
Tensor Field Ray Bending is a visualization method where parallel rays are issued toward a tensor field and bent by a transforming force derived from the local tensor value [S1]. It differs from Hesselink's hyperstreamline algorithm by not requiring symmetric tensors and by providing flexibility to control path traces via a wavelength-dependent scaling parameter [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor field $T(P)$ defined over a volume, a set of initial parallel rays with direction $D_0$ and position $P_0$, a time step $\Delta t$, and user-specified constants $a$ and $b$ [S1].
*   **Output:** A set of bent ray paths (trajectories) and their deformed cross-sections (ellipses or tubes) [S1].

**Data Structures:**
Not given in the sources [S1].

**Steps:**
1. Issue a set of parallel rays toward the tensor field [S1].
2. At the current ray position $P$, retrieve the local tensor value $T(P)$ [S1].
3. Calculate the net bending force $\Delta D_t$ as the product of the tensor and the current ray direction [S1].
4. Update the ray direction using the bending rule [S1].
5. Normalize the new direction at the end of each step [S1].
6. Update the normalized velocity $V(t)$ using the differential form [S1].
7. Update the ray position using discrete integration $P_{t+1} = P_t + V_t \Delta t$ [S1, G].
8. Encode information in other eigendirections along the ray trajectory using elliptical cross sections [S1].
9. Draw all bent rays within the tensor field simultaneously, rendering ellipses individually or assembling them to form a tube for visualization [S1].

**Formulas:**
*   $\Delta D_t = T(P) \cdot D_t$ [S1]. Where $D_t$ is the direction of a ray at time step $t$, $P$ is its position, and $T(P)$ is the tensor value at $P$ [S1].
*   $D_{t+1} = \frac{D_t + s(\lambda) \cdot \Delta D_t \Delta t}{\|D_t + s(\lambda) \cdot \Delta D_t \Delta t\|}$ [S1]. Where $D_{t+1}$ is the new direction, $s(\lambda)$ is a scaling parameter, and $\Delta t$ is the time step [S1]. The new direction is normalized [S1].
*   $V'(t) = s(\lambda)(T(P) \cdot V - \frac{V^T \cdot T(P) \cdot V}{V^T \cdot V} V)$ [S1]. Where $V(t) = P'(t)$ is the normalized velocity [S1]. This expresses the bending idea in differential form [S1].
*   $s(\lambda) = a + b\lambda$ [S1]. Where $s(\lambda)$ is the scaling parameter (flexibility) as a function of wavelength $\lambda$, and $a$ and $b$ are user-specified constants [S1].

**Parameters:**
*   $\Delta t$: Time step increment used in the direction update formula [S1].
*   $a, b$: User-specified constants for the linear scaling parameter $s(\lambda) = a + b\lambda$ [S1].
*   $\lambda$: Wavelength of the ray [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tensor_field_ray_bending(tensor_field, initial_rays, a, b, delta_t):
    """
    Simulates ray bending through a tensor field.
    
    Args:
        tensor_field: A callable T(P) returning a 3x3 matrix as list of lists.
        initial_rays: List of dicts with 'position' (3-list), 'direction' (3-list), 'wavelength' (float).
        a, b: Constants for scaling parameter s(lambda) = a + b*lambda.
        delta_t: Time step for integration.
        
    Returns:
        List of ray trajectories (list of 3-lists).
    """
    trajectories = []
    
    for ray in initial_rays:
        P = list(ray['position'])
        D = list(ray['direction'])
        # Normalize initial direction
        norm_D = math.sqrt(sum(v**2 for v in D))
        D = [v / norm_D for v in D]
        V = list(D)
        trajectory = [P]
        wavelength = ray['wavelength']
        s_lambda = a + b * wavelength
        
        # Number of integration steps not given in the sources [G]
        while True:
            T_P = tensor_field(P)
            
            # 1. Calculate bending force: Delta D_t = T(P) * D_t
            delta_D_t = [sum(T_P[i][j] * D[j] for j in range(3)) for i in range(3)]
            
            # 2. Update direction: D_{t+1} = normalize(D_t + s(lambda) * Delta D_t * delta_t)
            new_D = [D[i] + s_lambda * delta_D_t[i] * delta_t for i in range(3)]
            norm_new_D = math.sqrt(sum(v**2 for v in new_D))
            if norm_new_D == 0:
                break
            D = [v / norm_new_D for v in new_D]
            
            # 3. Update velocity (differential form): V'(t) = s(lambda) * (T(P)*V - (V^T*T(P)*V / V^T*V) * V)
            Tv = [sum(T_P[i][j] * V[j] for j in range(3)) for i in range(3)]
            VtTv = sum(V[i] * Tv[i] for i in range(3))
            VtV = sum(v**2 for v in V)
            projection = [VtTv / VtV * V[i] for i in range(3)]
            V_prime = [s_lambda * (Tv[i] - projection[i]) * delta_t for i in range(3)]
            
            # Discrete integration for V
            V = [V[i] + V_prime[i] for i in range(3)]
            # Normalize V to maintain it as a unit velocity vector [G]
            norm_V = math.sqrt(sum(v**2 for v in V))
            if norm_V > 0:
                V = [v / norm_V for v in V]
            
            # 4. Update position: P_{t+1} = P_t + V * delta_t
            P = [P[i] + V[i] * delta_t for i in range(3)]
            trajectory.append(P)
            
        trajectories.append(trajectory)
        
    return trajectories
```

**Edge Cases and Pitfalls:**
*   **Sensitivity to Wavelength:** A slight change in $\lambda$ may cause noticeable variations in the result [S1]. Results must be interpreted in conjunction with the choice of $\lambda$ [S1].
*   **Visual Clutter:** Bent rays may cross each other (intersect themselves or one another) with no inherent guarantee against intersection [S1]. Clutter increases with the number of rays, requiring experimentation to find a balance [S1].
*   **Symmetry:** The method does not require symmetric tensors [S1]. It can handle shearing, converging, and rotating properties directly [S1].

## Subtopics

### [Tensor Field Ray Bending (Visualization Method)](23820-tensor-field-ray-bending-visualization-method.md)
A rendering technique that visualizes the internal convergent and divergent properties of a tensor volume by treating the volume as an optical element that distorts light rays. It sets itself apart from path tracing by projecting the integrated effects of the tensor field onto a 2D receiving plane to avoid the visual clutter of intersecting bent rays. Choose this method when continuous 2D deformation patterns are preferred over explicit ray tubes.

## Operating characteristics
*   **Time Complexity:** Linear in the number of integration steps per ray [G].
*   **Memory Complexity:** Linear in trajectory length per ray [G].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** The bending strength scales linearly with wavelength via $s(\lambda) = a + b\lambda$ [S1]. Algorithmic scaling with resolution is not given [S1].
*   **Strengths:** Does not require symmetric tensors [S1]. Shows shearing, converging, and rotating properties [S1]. Provides flexibility to control path traces via $s(\lambda)$ [S1]. When $s(\lambda) \rightarrow \infty$, the normalized version of $P^t(t)$ is the principle eigenvector of $T(P(t))$, making major hyperstreamlines a special case [S1].
*   **Limitations:** Rays may intersect, causing visual clutter [S1]. Sensitive to the choice of $\lambda$ [S1].
*   **When to use:** When analyzing tensor fields with non-symmetric components or when exploring how different "wavelengths" (flexibility) affect ray paths to reveal different tensor properties [S1].
*   **When not to use:** When visual clutter from intersecting rays is unacceptable and alternative methods like photon distribution are not suitable [S1].

## Background
*   **Origin:** The method was introduced in "Interaction of Light and Tensor Fields" [S1].
*   **History:** It is based on the idea of treating the tensor field as a transforming force that bends simulated light rays [S1]. It extends the concept of hyperstreamlines by allowing non-symmetric tensors and variable flexibility [S1].
*   **Usage:** Used in scientific visualization to understand the underlying nature of tensor volumes by observing the effects on bent rays [S1].

## Sources
[S1] Interaction of Light and Tensor Fields, https://doi.org/10.2312/vissym/vissym03/157-166, fetched 2026-10-26
