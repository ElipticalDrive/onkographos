# Canonical Neural Radiance Field for X-ray Tomography

Also called: Canonical volume fitting, NeRF for X-ray

## Overview
Canonical Neural Radiance Field (NeRF) for X-ray Tomography reconstructs the 3D density field of a static object using a neural network trained on rich projection data, serving as a canonical prior for dynamic reconstruction tasks [S1, unofficial]. It differs from full spatio-temporal networks by decoupling the static canonical volume representation from the time-dependent deformation field, addressing the poor performance observed when simply adding time as an input to conventional NeRFs [S1, unofficial].

## How it works
The method relies on the physical principles of X-ray attenuation and the Radon transform to map 2D projections to a 3D implicit representation [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A set of 2D X-ray projections $p_\theta(r)$ acquired at specific time points (typically $t=0$ and $t=1$ for dynamic scenes, or a single static scan) [S1, unofficial]. Each projection corresponds to a rotation angle $\theta$ and a radial coordinate $r$ [S1, unofficial].
*   **Output:** A neural network $f_\omega$ that maps 3D spatial coordinates $\mathbf{x} = (x, y, z)$ to the attenuation coefficient $\mu$ (and optionally color $c$) [S1, unofficial].

**Data Structures:**
The core data structure is the neural network $f_\omega$, which implements the implicit representation [S1, unofficial].
*   **Network:** A Multi-Layer Perceptron (MLP) or similar architecture [G].
*   **Input:** 3D coordinates $\mathbf{x} \in \mathbb{R}^3$ [G].
*   **Output:** Scalar attenuation coefficient $\mu \in \mathbb{R}^+$ (and potentially color $c \in \mathbb{R}^3$) [G].
*   **Parameters:** Weights $\omega$ of the network [G].
*   **Layout:** Exact field layouts, sizes, and bit packing are not given in the sources.

**Mathematical Formulation:**
The forward model is governed by the Beer-Lambert law [S1, unofficial]. The differential attenuation of intensity $I$ along a path $x$ is:
$$ \frac{dI}{dx} = -I\mu(x) $$
Integrating along a ray $\mathbf{r}(t)$ from near plane $t_n$ to far plane $t_f$, the transmitted intensity $I$ is:
$$ I = I_0 \exp \left( - \int_{t_n}^{t_f} \mu(\mathbf{r}(t)) dt \right) $$
where $I_0$ is the initial intensity and $\mu(x)$ is the attenuation coefficient at position $x$ [S1, unofficial].

The projection $p_\theta(r)$ at angle $\theta$ is modeled as the Radon transform of the density function $\mu(x,y)$:
$$ p_\theta(r) = \int_{x,y} \mu(x,y) \delta(x \cos \theta + y \sin \theta - r) dx dy $$
where $\delta$ is the Dirac delta function [S1, unofficial].

**Algorithm Steps:**
1.  **Data Acquisition:** Acquire rich, many-projection X-ray data for the target object [S1, unofficial]. For dynamic scenes, this is done at keyframes (e.g., $t=0$ and $t=1$) [S1, unofficial]. The number of projections $N_{proj}$ is typically set to 3000 to ensure the maximum displacement of sample points between projections remains within one voxel [S1, unofficial].
2.  **Network Initialization:** Initialize the neural network $f_\omega$ to map 3D coordinates to attenuation coefficients [G].
3.  **Ray Sampling:** For each training projection at angle $\theta$: define rays $\mathbf{r}(t)$ passing through the camera center and each pixel $(u,v)$ in the projection image [G]; sample $N$ points $t_i$ along each ray within the bounding volume of the object [G]; query the network for the attenuation coefficient at each sample point: $\mu_i = f_\omega(\mathbf{r}(t_i))$ [G].
4.  **Volume Rendering:** Compute the rendered intensity $I_{rendered}$ for each pixel by discretizing the integral in the Beer-Lambert law:
    $$ I_{rendered} \approx I_0 \exp \left( - \sum_{i=1}^{N} \mu_i \Delta t_i \right) $$
    where $\Delta t_i$ is the distance between adjacent sample points [G].
5.  **Loss Calculation:** Compute the loss $\mathcal{L}$ between the rendered intensity $I_{rendered}$ and the measured projection intensity $I_{measured}$ (often Mean Squared Error or similar) [G].
6.  **Optimization:** Update network parameters $\omega$ using gradient descent (e.g., Adam) to minimize $\mathcal{L}$ [G]. Gradients flow through the volume rendering operator to the network weights [G].
7.  **Canonical Volume Extraction:** After convergence, the network $f_\omega$ represents the canonical static volume [S1, unofficial]. This volume serves as the prior for subsequent dynamic reconstruction steps involving deformation fields [S1, unofficial].

**Parameters:**
*   **Number of Projections:** Typically 3000 for conventional CT to satisfy sampling criteria [S1, unofficial].
*   **Number of Samples per Ray ($N$):** Not given in the sources.
*   **Learning Rate:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Sparse Data:** The method requires "rich" projection data for the canonical volume [S1, unofficial]. Performance degrades if the number of projections is insufficient to resolve the object's features within the voxel constraint [S1, unofficial].
*   **Dynamic Scenes:** Simply adding time $t$ as an input to the network $(x,y,z,t) \rightarrow (\mu, c)$ does not achieve good performance [S1, unofficial]. The decoupling of canonical volume and deformation is critical [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Depends on the number of projections, samples per ray, and network depth [G].
*   **Memory Complexity:** Not given in the sources. Depends on the number of network parameters [G].
*   **Strengths:** Efficiently reconstructs static or keyframe volumes; provides a robust prior for dynamic reconstruction by decoupling geometry from deformation [S1, unofficial].
*   **Limitations:** Requires a large number of projections (e.g., 3000) for high-quality canonical reconstruction; not suitable for direct reconstruction from sparse dynamic data without the deformation field component [S1, unofficial].
*   **When to use:** When reconstructing a static object or establishing a baseline canonical volume for dynamic tomography [S1, unofficial].
*   **When not to use:** When only sparse projections are available for the entire dynamic sequence without keyframe rich data [S1, unofficial].

## Background
The method originates from the application of Neural Radiance Fields (NeRF) to X-ray computed tomography (X-CT) [S1, unofficial]. It was introduced in the paper "Neural rendering enables dynamic tomography" [S1, unofficial]. The work highlights that conventional NeRFs, which treat time as a direct input, perform poorly for dynamic scenes [S1, unofficial]. Instead, it proposes a spatio-temporal model that decouples the canonical volume from a spline-based deformation field, enabling real-world reconstruction of dynamic events like lattice deformation [S1, unofficial].

## Sources
[S1] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
