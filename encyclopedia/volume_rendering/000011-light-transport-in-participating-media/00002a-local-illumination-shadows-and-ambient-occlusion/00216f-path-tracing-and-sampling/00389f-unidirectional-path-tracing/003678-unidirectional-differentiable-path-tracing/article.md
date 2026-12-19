# Unidirectional Differentiable Path Tracing

Also called: Estimating the interior integral

## Overview
Unidirectional Differentiable Path Tracing is an algorithm to estimate the interior integral of the differential path integral using unidirectional path tracing, computing both the radiometric measurement $L$ and its scene derivative $\dot{L}$ [S1, unofficial]. It builds on [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md) by propagating derivatives alongside throughput values, enabling gradient-based optimization of scene parameters [S1, unofficial]. Unlike [Bidirectional Differentiable Path Tracing](23801-bidirectional-differentiable-path-tracing.md), which combines camera and light subpaths, this method traces rays solely from a fixed boundary segment to the light source [S1, unofficial].

## How it works
**Inputs and Outputs:**
* **Input:** Two spatial points $\mathbf{x}_1, \mathbf{x}_2$ representing the endpoints of the boundary segment [S1, unofficial].
* **Output:** The radiometric measurement $L(\mathbf{x}_1 \to \mathbf{x}_2)$ and its scene derivative $\dot{L}$ [S1, unofficial].

**Data Structures:**
The algorithm maintains four scalar accumulators:
* $L$: Radiometric measurement accumulator.
* $\dot{L}$: Scene derivative accumulator.
* $T$: Path throughput (value).
* $\dot{T}$: Path throughput derivative.

**Definitions:**
* $\mathbf{p}_n$: Material point (parameter space coordinate).
* $\mathbf{x}_n = X(\mathbf{p}_n, \pi)$: Spatial point (world coordinate) derived from material point $\mathbf{p}_n$ and scene parameters $\pi$ [S1, unofficial].
* $L_e$: Source emission.
* $f_s$: Surface BSDF.
* $G$: Geometric term (including visibility and distance factors).
* $J(\mathbf{p}_0)$: Jacobian determinant of the transformation from area measure to parameter space [S1, unofficial].
* $P_{\text{light}}$: Probability density of sampling the light source (area measure) [S1, unofficial].
* $P_{\text{bsdf}}$: Probability density of sampling the BSDF direction (solid-angle measure) [S1, unofficial].
* $\alpha_{\text{direct}}$: Value of the direct illumination contribution term.
* $\dot{\alpha}_{\text{direct}}$: Scene derivative of the direct illumination contribution term.
* $\alpha_{\text{indirect}}$: Value of the indirect illumination contribution term.
* $\dot{\alpha}_{\text{indirect}}$: Scene derivative of the indirect illumination contribution term.

**Steps:**
1. Initialize the measurement accumulators with the direct emission term between $\mathbf{x}_1$ and $\mathbf{x}_2$: $L \leftarrow L_e(\mathbf{x}_1 \to \mathbf{x}_2)$ and $\dot{L} \leftarrow \frac{\partial L_e(\mathbf{x}_1 \to \mathbf{x}_2)}{\partial \pi}$ [S1, unofficial].
2. Initialize the path throughput and its derivative: $T \leftarrow 1$ and $\dot{T} \leftarrow 0$ [S1, unofficial].
3. Loop indefinitely (terminated by ray miss):
   a. **Direct Illumination (Light Sampling):**
      i. Draw a point $\mathbf{p}_0$ from the light distribution: $\mathbf{p}_0 \sim P_{\text{light}}(\mathbf{p}_0)$ [S1, unofficial].
      ii. Convert to spatial point: $\mathbf{x}_0 \leftarrow X(\mathbf{p}_0, \pi)$ [S1, unofficial].
      iii. Compute the value $\alpha_{\text{direct}}$ and its derivative $\dot{\alpha}_{\text{direct}}$ for the term: $L_e(\mathbf{x}_0 \to \mathbf{x}_1) f_s(\mathbf{x}_0 \to \mathbf{x}_1 \to \mathbf{x}_2) G(\mathbf{x}_0 \leftrightarrow \mathbf{x}_1) J(\mathbf{p}_0)$ [S1, unofficial].
      iv. Update the measurement accumulators: $L \leftarrow L + \frac{T \alpha_{\text{direct}}}{P_{\text{light}}(\mathbf{p}_0)}$ and $\dot{L} \leftarrow \dot{L} + \frac{T \dot{\alpha}_{\text{direct}} + \dot{T} \alpha_{\text{direct}}}{P_{\text{light}}(\mathbf{p}_0)}$ [S1, unofficial].
   b. **Indirect Illumination (BSDF Sampling):**
      i. Draw a direction $\boldsymbol{\omega}_i$ from the BSDF distribution: $\boldsymbol{\omega}_i \sim P_{\text{bsdf}}(\boldsymbol{\omega}_i)$ [S1, unofficial].
      ii. Trace the ray from $\mathbf{x}_1$ in direction $\boldsymbol{\omega}_i$: $\mathbf{x}_0 \leftarrow \text{rayTrace}(\mathbf{x}_1, \boldsymbol{\omega}_i)$ [S1, unofficial].
      iii. If the ray hits a surface (valid $\mathbf{x}_0$):
          1. Get the material point: $\mathbf{p}_0 \leftarrow P(\mathbf{x}_0, \pi)$ [S1, unofficial].
          2. Compute the value $\alpha_{\text{indirect}}$ and its derivative $\dot{\alpha}_{\text{indirect}}$ for the term: $f_s(\mathbf{x}_0 \to \mathbf{x}_1 \to \mathbf{x}_2) G(\mathbf{x}_0 \leftrightarrow \mathbf{x}_1) J(\mathbf{p}_0)$ [S1, unofficial].
          3. Convert the BSDF PDF to an area measure probability $q$: $q \leftarrow \frac{P_{\text{bsdf}}(\boldsymbol{\omega}_i) |\mathbf{n}(\mathbf{x}_0, \pi) \cdot -\boldsymbol{\omega}_i|}{\|\mathbf{x}_0 - \mathbf{x}_1\|^2}$ [S1, unofficial].
          4. Update the throughput and its derivative: $T \leftarrow \frac{T \alpha_{\text{indirect}}}{q}$ and $\dot{T} \leftarrow \frac{T \dot{\alpha}_{\text{indirect}} + \dot{T} \alpha_{\text{indirect}}}{q}$ [S1, unofficial].
          5. Shift path vertices for the next iteration: $\mathbf{x}_2 \leftarrow \mathbf{x}_1$, $\mathbf{x}_1 \leftarrow \mathbf{x}_0$ [S1, unofficial].
      iv. If the ray misses, break the loop [S1, unofficial].
4. Return $(L, \dot{L})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MaterialDifferentiablePathTracing(x1, x2, pi):
    # Initialize measurement and derivative
    L = Le(x1 -> x2)
    L_dot = dLe(x1 -> x2) / dpi
    # Initialize throughput and derivative
    T = 1.0
    T_dot = 0.0

    while True:
        # Direct illumination (light sampling)
        p0 = sample_light() # p0 ~ P_light(p0)
        x0 = X(p0, pi)
        # Compute direct term value and derivative
        alpha_direct = Le(x0 -> x1) * fs(x0 -> x1 -> x2) * G(x0 <-> x1) * J(p0)
        alpha_dot_direct = d_alpha_direct / dpi
        # Update measurement
        L += T * alpha_direct / P_light(p0)
        L_dot += (T * alpha_dot_direct + T_dot * alpha_direct) / P_light(p0)

        # Indirect illumination (BSDF sampling)
        w_i = sample_bsdf() # w_i ~ P_bsdf(w_i)
        x0 = ray_trace(x1, w_i)
        if x0 is valid:
            p0 = spatial_to_material(x0, pi)
            # Compute indirect term value and derivative
            alpha_indirect = fs(x0 -> x1 -> x2) * G(x0 <-> x1) * J(p0)
            alpha_dot_indirect = d_alpha_indirect / dpi
            # Convert BSDF PDF to area measure
            n = normal(x0, pi)
            dist_sq = norm(x0 - x1)**2
            q = P_bsdf(w_i) * abs(dot(n, -w_i)) / dist_sq
            # Update throughput
            T = T * alpha_indirect / q
            T_dot = (T * alpha_dot_indirect + T_dot * alpha_indirect) / q
            # Shift vertices
            x2 = x1
            x1 = x0
        else:
            break
    return L, L_dot
```

**Pitfalls:**
* **Autodiff Implementation:** When using automatic differentiation, ensure the full representation of source emission $L_e$, BSDF $f_s$, and geometric term $G$ is differentiated [S1, unofficial]. Traditional path tracers often omit cosine factors from $G$ because they cancel with PDFs; differentiating these simplified implementations yields incorrect derivatives [S1, unofficial].
* **PDF Detachment:** To avoid autodiff errors, design differentiable renderers to completely separate measurement contribution and PDF terms, detaching the latter from the autodiff process [S1, unofficial].

## Subtopics

### [Bidirectional Differentiable Path Tracing](23801-bidirectional-differentiable-path-tracing.md)
Bidirectional Differentiable Path Tracing is an algorithm to estimate the rendered temporal histogram and its scene derivative for a specific pixel by combining camera and light subpaths and connecting them via time-gated ellipsoidal sampling.

## Operating characteristics
* **Complexity:** Not given in the sources.
* **Performance:** Not given in the sources.
* **Strengths:** Provides unbiased estimates of the interior integral and its derivative jointly by reusing path samples [S1, unofficial].
* **Limitations:** The algorithm omits Multiple Importance Sampling (MIS) for notational clarity, which may affect variance in complex scenes [S1, unofficial].

## Background
The algorithm was introduced in "Path-Space Differentiable Rendering" [S1, unofficial]. It is part of a framework that decouples the boundary integral from the interior integral, allowing for flexible estimation of both [S1, unofficial]. The method calculates scene derivatives based on the relation between spatial and material points $\mathbf{x}_n = X(\mathbf{p}_n, \pi)$ [S1, unofficial].

## Sources
[S1] Path-Space Differentiable Rendering, https://core.ac.uk/download/541724175.pdf, fetched 2026-10-29 (unofficial)
