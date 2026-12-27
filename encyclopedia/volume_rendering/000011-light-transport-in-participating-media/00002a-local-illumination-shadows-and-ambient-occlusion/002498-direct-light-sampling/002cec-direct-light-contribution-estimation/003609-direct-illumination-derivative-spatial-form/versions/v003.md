# Direct Illumination Derivative (Spatial Form)
Also called: Differential Direct Illumination, Spatial-form direct-illumination integral derivative [S1, unofficial]

## Overview
This method computes the derivative of the direct illumination integral $I_{direct}$ with respect to scene parameters $\pi$ by applying a transport relation to the surface integral over the physical domain $L(\pi)$ [S1, unofficial]. It differs from the Material-Form variant by retaining the parameter-dependent integration domain, which introduces a boundary term in the derivative that must be evaluated along $\partial L(\pi)$ [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene parameter $\pi$; fixed observer points $\boldsymbol{y}, \boldsymbol{y}' \in M_{obj}$; surface $L(\pi)$ emitting/reflecting light [S1, unofficial].
*   **Output:** $\frac{\partial I_{direct}}{\partial \pi}$, the derivative of direct illumination [S1, unofficial].

**Data Structures:**
*   Surface points $\boldsymbol{x}$ on $L(\pi)$ [S1, unofficial].
*   Geometric term $G(\boldsymbol{x} \leftrightarrow \boldsymbol{y})$ [S1, unofficial].
*   Visibility function $V(\boldsymbol{x}, \boldsymbol{y})$ [S1, unofficial].

**Steps:**
1.  Evaluate the integrand $f_{direct}(\boldsymbol{x})$ at each point $\boldsymbol{x}$ on the surface $L(\pi)$ [S1, unofficial].
2.  Compute the partial derivative of the integrand with respect to $\pi$, $\frac{\partial f_{direct}}{\partial \pi}$, assuming fixed spatial coordinates consistent with Assumption A.1 [S1, unofficial].
3.  Integrate $\frac{\partial f_{direct}}{\partial \pi}$ over the surface area $L(\pi)$ [S1, unofficial].
4.  Evaluate the boundary integral $\int_{\partial L(\pi)} f_{direct} \, V_{\partial L} \, d\ell$ along the domain edge [S1, unofficial].
5.  Sum the interior and boundary integrals to obtain the total derivative [S1, unofficial].

**Formulas:**
The direct illumination integral in spatial form is defined as [S1, unofficial]:
$$I_{direct} = \int_{L(\pi)} f_{direct}(\boldsymbol{x}) \, dA(\boldsymbol{x})$$
where
$$f_{direct}(\boldsymbol{x}) := L_e(\boldsymbol{x} \to \boldsymbol{y}) f_s(\boldsymbol{x} \to \boldsymbol{y} \to \boldsymbol{y}') G(\boldsymbol{x} \leftrightarrow \boldsymbol{y})$$
and $G$ is the geometric term [S1, unofficial].

Applying the transport relation to the surface integral yields a derivative composed of an interior term and a boundary term [S1, unofficial]:
$$\frac{\partial I_{direct}}{\partial \pi} = \int_{L(\pi)} \frac{\partial f_{direct}}{\partial \pi} \, dA + \int_{\partial L(\pi)} f_{direct} \, V_{\partial L} \, d\ell$$
where the first term is the interior derivative, the second term is the boundary integral over $\partial L(\pi)$, and $V_{\partial L}$ is the velocity of the boundary $\partial L(\pi)$ in the direction normal to the boundary within the surface [S1, unofficial].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
*   Discontinuities in $f_{direct}$ arise from the geometric term $G$ due to discontinuous surface normals (sharp edges) and visibility boundaries (silhouette edges) [S1, unofficial].
*   The boundary term estimation can be very costly in complex scenes [S1, unofficial].

## Subtopics

### Material-Form Direct Illumination Integral
This variant reformulates the integral over a reference configuration $B$ independent of $\pi$, using a Jacobian $J(\boldsymbol{p}) = |dA(\boldsymbol{x})/dA(\boldsymbol{p})|$ to map to the physical surface [S1, unofficial]. It allows differentiation via the Reynolds transport relation without estimating the costly boundary term of the spatial form, as the domain $B$ remains static [S1, unofficial]. Choose it when the spatial-form boundary term is prohibitive to compute [S1, unofficial].

## Operating characteristics
*   **Complexity:** Requires evaluating a boundary integral over $\partial L(\pi)$ [S1, unofficial]. In complex scenes, identifying and integrating over this boundary is computationally expensive [S1, unofficial].
*   **Strengths:** Directly differentiates the physical surface integral; conceptually straightforward for simple geometries [S1, unofficial].
*   **Limitations:** The boundary term is difficult to estimate accurately and efficiently for complex, evolving surfaces with sharp edges or silhouette changes [S1, unofficial].
*   **When to use:** Scenes where the boundary $\partial L(\pi)$ is simple or easily parameterized [S1, unofficial].
*   **When not to use:** Complex scenes where boundary term estimation cost is prohibitive; use the Material-Form variant instead [S1, unofficial].

## Background
Originated in path-space differentiable rendering by Zhang, Miller, Yan, Gkioulekas, and Zhao (2020) [S1, unofficial]. It builds upon transport relations for surface integrals and addresses differentiating integrals over parameter-dependent domains [S1, unofficial].

## Sources
[S1] Path-Space Differentiable Rendering, https://core.ac.uk/download/541724175.pdf, fetched 2026-10-29 (unofficial)
