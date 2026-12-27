# Neural Pre-integrated Emitters (NEF)

## Overview
Neural Pre-integrated Emitters (NEF) is a method for real-time direct illumination that learns the full pre-integrated direct illumination around an emitter as a neural field [S1, unofficial]. It solves the problem of expensive emitter integration by replacing per-shading-point sampling or analytical integration with a single network evaluation [S1, unofficial]. Unlike analytical methods or Linearly Transformed Cosines (LTC) which scale linearly with emitter vertex count, NEF runtime cost is independent of emitter complexity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** World-space shading point $\mathbf{x}$, surface normal $\mathbf{n}$, outgoing view direction $\boldsymbol{\omega}_o$, and GGX roughness parameter $\alpha \in [0.1, 1]$ [S1, unofficial]. Diffuse albedo $\rho_d(\mathbf{x})$ and specular albedo $\rho_g(\mathbf{x})$ are factored out as textures [S1, unofficial].
*   **Outputs:** Outgoing radiance contribution pre-integrated with respect to the emitter geometry [S1, unofficial].

**Data Structures:**
The method uses a neural field $D_\theta$ composed of two heads [S1, unofficial].
1.  **Diffuse Head ($f_{d\theta}$):** A 4-layer Multi-Layer Perceptron (MLP) with width 128 and ReLU activations [S1, unofficial].
2.  **Glossy Head ($f_{g\theta}$):** A 4-layer MLP with width 128 and ReLU activations [S1, unofficial].
Inputs to the MLPs are processed using a learned multiresolution hash encoding [S1, unofficial].

**Numbered Steps:**
1.  **Emitter-Local Transformation:** Transform world-space inputs $(\mathbf{x}, \mathbf{n}, \boldsymbol{\omega}_o)$ to emitter-local space $(\tilde{\mathbf{x}}, \tilde{\mathbf{n}}, \tilde{\boldsymbol{\omega}}_o)$ using the emitter's inverse world transform $M^{-1}$ [S1, unofficial]. Position is transformed as $\tilde{\mathbf{x}} = M^{-1} \mathbf{x}$ [S1, unofficial]. Normal and direction are transformed by applying the rotational part of $M^{-1}$ to $\mathbf{n}$ and $\boldsymbol{\omega}_o$ [S1, unofficial].
2.  **Reflected Direction Calculation:** Compute the reflected direction $\mathbf{r}(\tilde{\boldsymbol{\omega}}_o, \tilde{\mathbf{n}})$ around the normal $\tilde{\mathbf{n}}$ [S1, unofficial].
3.  **Encoding:** Normalize all network inputs to $[0, 1]$ [S1, unofficial]. Apply the multiresolution hash encoding to the local position $\tilde{\mathbf{x}}$ and the reflected direction $\mathbf{r}(\tilde{\boldsymbol{\omega}}_o, \tilde{\mathbf{n}})$ [S1, unofficial].
4.  **Network Evaluation:** Evaluate the diffuse head as $f_{d\theta}(\tilde{\mathbf{x}}, \tilde{\mathbf{n}})$ [S1, unofficial]. Evaluate the glossy head as $f_{g\theta}(\tilde{\mathbf{x}}, \tilde{\mathbf{n}}, \mathbf{r}(\tilde{\boldsymbol{\omega}}_o, \tilde{\mathbf{n}}), \alpha)$ [S1, unofficial]. If the receiver is known to be diffuse, the glossy head can be omitted [S1, unofficial].
5.  **Boundary Handling:** If $\tilde{\mathbf{x}}$ is outside the emitter-space bounding box, clamp the query to the nearest boundary point and scale the result by $(d_{boundary} / d_{actual})^2$, where $d_{boundary}$ is the distance from the emitter center to the clamped boundary point and $d_{actual}$ is the true distance from the emitter center to the shading point [S1, unofficial].
6.  **Final Radiance:** Combine the network outputs with the albedo textures: $L_{out} = \rho_d(\mathbf{x}) \cdot \mathbf{f}_d + \rho_g(\mathbf{x}) \cdot \mathbf{f}_g$ [S1, unofficial].

**Formulas:**
*   Local position: $\tilde{\mathbf{x}} = M^{-1} \mathbf{x}$ [S1, unofficial].
*   Boundary scaling factor: $(d_{boundary} / d_{actual})^2$ [S1, unofficial].
*   Final radiance: $L_{out} = \rho_d(\mathbf{x}) \cdot \mathbf{f}_d + \rho_g(\mathbf{x}) \cdot \mathbf{f}_g$ [S1, unofficial].

**Parameters:**
*   $\alpha$: GGX roughness parameter, input to the network, range $[0.1, 1]$ [S1, unofficial].
*   Emitter-space extent: Axis-aligned bounding region in the local frame, sized to extend $20\times$ the emitter’s largest extent on each axis [S1, unofficial].
*   Optimizer: Adam with learning rate $10^{-3}$, batch size $2^{16}$, cosine annealing decay [S1, unofficial].

**Edge Cases and Pitfalls:**
*   NEF does not inherently capture occlusions by surrounding scene geometry; shadow rays must be handled separately [S1, unofficial].
*   Points outside the emitter-space require clamping and inverse-square scaling heuristics [S1, unofficial].

**Training:**
1.  **Sample Generation:** Draw queries uniformly from the emitter-space [S1, unofficial]. For the glossy head, sample $\tilde{\mathbf{x}}$ uniformly in the local bbox, $\tilde{\mathbf{n}}$ such that the emitter is visible, $\tilde{\boldsymbol{\omega}}_o$ uniformly on the upper hemisphere of $\tilde{\mathbf{n}}$, and $\alpha$ uniformly in $[0.1, 1]$ [S1, unofficial]. For the diffuse head, use the same procedure restricted to $(\tilde{\mathbf{x}}, \tilde{\mathbf{n}})$ [S1, unofficial].
2.  **Target Generation:** Generate target radiance via offline path tracing using 64 samples per estimate [S1, unofficial]. For self-occluding emitters, use full path tracing inside the emitter assembly to capture self-occlusion and internal interreflections [S1, unofficial].
3.  **Optimization:** Minimize a relative L2 loss between the network prediction and the path-traced target [S1, unofficial].

## Operating characteristics
*   **Runtime Complexity:** Independent of emitter vertex count [S1, unofficial].
*   **Performance:** At 1920x1080 on an RTX 4090, runtime is 1.2ms for a Quad (4 verts) and 1.2ms for a Dragon (436k verts) [S1, unofficial]. Analytical methods take 0.03ms for Quad and 1951.4ms for Dragon [S1, unofficial].
*   **Training Time:** Ranges from 1 minute (diffuse receiver, planar emitters) to 3 hours (complex emissive effects) on an RTX 4090 [S1, unofficial].
*   **Strengths:** Constant runtime regardless of emitter complexity; supports complex emissive meshes and deformable emitters; bakes in self-occlusion and internal interreflections [S1, unofficial].
*   **Limitations:** Does not handle external occlusions (shadows) natively; requires offline path tracing for training data generation [S1, unofficial].

## Background
NEF was introduced in "Real-time Rendering of Pre-integrated Neural Emitters" [S1, unofficial]. It extends the idea of neural radiance fields to emitter transport, closing the gap left by proxy methods that still require receiver-side integration [S1, unofficial]. It builds on [Standard Multi-resolution Hash Encoding](13152-standard-multi-resolution-hash-encoding.md) for efficient spatial encoding [S1, unofficial].

## Sources
[S1] Real-time Rendering of Pre-integrated Neural Emitters, https://arxiv.org/abs/2610.06762, fetched 2026-10-30 (unofficial)
