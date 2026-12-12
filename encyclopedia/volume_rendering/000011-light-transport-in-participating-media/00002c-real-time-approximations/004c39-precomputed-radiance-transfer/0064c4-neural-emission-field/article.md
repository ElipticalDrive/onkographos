# Neural Emission Field

Also called: GlossyNEF

## Overview
Neural Emission Field (NEF) is a precomputed neural representation that eliminates runtime integration for direct illumination from complex, non-trivial emitters by absorbing the receiver-side shading integral into an offline training phase [S1, unofficial]. Unlike proxy methods like [Modular Transfer](1249-modular-transfer.md) or [Precomputed Lighting (Baking)](2169-precomputed-lighting-baking.md) that require runtime integration, and sampling-based approaches like [Real-time PRT Reconstruction via ZH Rotation](14304-real-time-prt-reconstruction-via-zh-rotation.md) or [ReSTIR](21183-ros-gs.md) that incur per-frame sampling costs, NEF reduces shading to a single neural network evaluation per pixel with a cost independent of emitter geometric complexity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** World-space receiver position $x$, surface normal $n$, outgoing view direction $\omega_o$, and material roughness parameter $\alpha$ [S1, unofficial].
*   **Output:** Pre-integrated direct illumination $L_o$ (radiance) at the shading point [S1, unofficial].

**Data Structures:**
*   **Neural Network $D_\theta$:** A feedforward network (two-headed architecture for diffuse and glossy variants) parameterized by weights $\theta$ [S1, unofficial].
*   **Storage:** Trained network weights stored as a portable asset: 15 MB per emitter for the diffuse variant, 30 MB for the glossy variant (GlossyNEF) [S1, unofficial].

**Numbered Steps:**
1.  **Coordinate Transformation:** Map world-space receiver coordinates $(x, n, \omega_o)$ into the emitter’s local coordinate frame to obtain $(\tilde{x}, \tilde{n}, \tilde{\omega}_o)$ [S1, unofficial].
2.  **Network Query:** Query the neural network $D_\theta$ with inputs: local position $\tilde{x}$, local normal $\tilde{n}$, local outgoing direction $\tilde{\omega}_o$, and material parameter $\alpha$ [S1, unofficial].
3.  **Return Result:** Return the output as the pre-integrated direct illumination $L_o$ for the shading point [S1, unofficial].
4.  **Training Target Generation:** Generate training targets by path tracing the emitter assembly with next-event estimation [S1, unofficial].
5.  **Higher-Order Integration:** For multi-bounce contributions, replace direct light-source sampling with path tracing during training to integrate internal interreflections [S1, unofficial].
6.  **Sparse Signal Mitigation:** For heavily enclosing geometry where most paths fail to reach the emitter, use light tracing [Arv86] or adaptive sampling the training loss [DPD22] to reduce zero-radiance contributions [S1, unofficial].
7.  **Network Optimization:** Train $D_\theta$ to minimize the difference between the network output and the generated training targets [S1, unofficial].

**Formulas:**
The network approximates the following pre-integrated direct illumination equation:
$$ L_o (x, \omega_o ) = \int_{\Omega} P(t(x, \omega_i ), -\omega_i ) f_r (x, \omega_i , \omega_o ) (\omega_i \cdot n) \, d\omega_i \approx D_\theta (\tilde{x}, \tilde{n}, \tilde{\omega}_o , \alpha) $$
*   $\Omega$: Hemispherical integration domain.
*   $P$: Pre-computed internal transport/radiance of the emitter (reference or proxy).
*   $t(x, \omega_i)$: Intersection point of the ray from $x$ in direction $\omega_i$ with the emitter's proxy surface.
*   $f_r$: Bidirectional Reflectance Distribution Function (BRDF).
*   $\alpha$: Material roughness parameter.
*   $(\omega_i \cdot n)$: Cosine foreshortening term.
*   $(x, n, \omega_o)$: World-space position, normal, and outgoing direction at an intersection point.
*   $(\tilde{x}, \tilde{n}, \tilde{\omega}_o)$: Counterparts expressed in the emitter’s local frame.

**Parameters:**
*   **Material Roughness $\alpha$:** Input to the network representing the BRDF roughness. Instantiated using the GGX microfacet model over a range of $\alpha \in [0.1, 1]$ [S1, unofficial].
*   **Time Parameter $t$:** For dynamic or deformable emitters, a time parameter $t$ can be added to the network inputs to support time-varying emission states [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **BRDF Dependency:** The pre-integrated quantity depends on the receiver's BRDF; different receivers observe different values at the same position/normal. The approach is generic but currently restricted to GGX in the source work [S1, unofficial].
*   **Near-Mirror Regime:** Roughness $\alpha \to 0$ remains challenging for finite neural representation, showing increased error at lower roughness [S1, unofficial].
*   **Sparse Training Signal:** For heavily enclosing geometry, most paths fail to reach the emitter. Mitigation requires light tracing or adaptive sampling during training [S1, unofficial].
*   **Fixed Configuration:** NEF requires the emitter configuration to be fixed at training time. Arbitrary per-light motion at runtime requires retraining, though rigid transforms and pre-arranged relative motion (via time parameter) are supported [S1, unofficial].
*   **Visibility:** NEF only captures the unoccluded emission field; in practice, this is addressed by combining NEF shading with standard real-time visibility pipelines at minimal additional cost [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def normalize(v):
    mag = math.sqrt(sum(vi * vi for vi in v))
    return [vi / mag for vi in v] if mag > 0 else v

def mat_vec_mul(M, v):
    return [dot(row, v) for row in M]

class NeuralEmissionField:
    def __init__(self, weights):
        """Initialize NEF with pre-trained network weights.
        weights: List of [W, b] pairs for each MLP layer."""
        self.weights = weights

    def transform_to_local(self, x, n, omega_o, inv_transform):
        """Transform world-space coordinates to the emitter's local frame.
        inv_transform: 4x4 inverse transformation matrix."""
        local_x = [
            inv_transform[0][0]*x[0] + inv_transform[0][1]*x[1] + inv_transform[0][2]*x[2] + inv_transform[0][3],
            inv_transform[1][0]*x[0] + inv_transform[1][1]*x[1] + inv_transform[1][2]*x[2] + inv_transform[1][3],
            inv_transform[2][0]*x[0] + inv_transform[2][1]*x[1] + inv_transform[2][2]*x[2] + inv_transform[2][3]
        ]
        local_n = [
            inv_transform[0][0]*n[0] + inv_transform[0][1]*n[1] + inv_transform[0][2]*n[2],
            inv_transform[1][0]*n[0] + inv_transform[1][1]*n[1] + inv_transform[1][2]*n[2],
            inv_transform[2][0]*n[0] + inv_transform[2][1]*n[1] + inv_transform[2][2]*n[2]
        ]
        local_omega_o = [
            inv_transform[0][0]*omega_o[0] + inv_transform[0][1]*omega_o[1] + inv_transform[0][2]*omega_o[2],
            inv_transform[1][0]*omega_o[0] + inv_transform[1][1]*omega_o[1] + inv_transform[1][2]*omega_o[2],
            inv_transform[2][0]*omega_o[0] + inv_transform[2][1]*omega_o[1] + inv_transform[2][2]*omega_o[2]
        ]
        return local_x, normalize(local_n), normalize(local_omega_o)

    def evaluate(self, x, n, omega_o, alpha, inv_transform):
        """Evaluate the pre-integrated direct illumination."""
        local_x, local_n, local_omega_o = self.transform_to_local(x, n, omega_o, inv_transform)
        input_vec = local_x + local_n + local_omega_o + [alpha]
        h = input_vec
        for W, b in self.weights:
            h = [sum(W[i][j]*h[j] for j in range(len(h))) + b[i] for i in range(len(b))]
            h = [max(0.0, v) for v in h]
        return h
```

## Operating characteristics
*   **Inference Cost:** Decoupled from emitter geometry; determined by network size rather than polygon count. Querying in full-HD takes 1.2 ms for tested scenes [S1, unofficial].
*   **Training Time:** Ranges from approximately one minute for simple planar emitters to three hours for emitters with internal interreflections [S1, unofficial].
*   **Storage:** 15 MB per emitter for diffuse, 30 MB for glossy [S1, unofficial].
*   **Strengths:** Noise-free unoccluded direct illumination from a single network evaluation; handles complex emitters with occluding housing, high-polygon meshes, spatially varying emission, and internal interreflections; portable lighting asset reusable across scenes under rigid transforms [S1, unofficial].
*   **Limitations:** Requires offline training; emitter configuration must be fixed at training time (no arbitrary per-light motion); restricted to GGX BRDF in current implementation; near-mirror regime has higher error; only captures unoccluded emission [S1, unofficial].
*   **When to Use:** Complex emitters with occluding housing, high-polygon emissive meshes, spatially varying emission, or deformable assemblies where runtime integration is too expensive [S1, unofficial].
*   **When Not to Use:** Scenes with arbitrary per-light motion at runtime; emitters with near-mirror roughness ($\alpha \approx 0$) where high fidelity is critical; scenes where offline training time is prohibitive [S1, unofficial].

## Background
Neural Emission Field (NEF) was introduced in the paper "Real-time Rendering of Pre-integrated Neural Emitters" [S1, unofficial]. It builds on the concept of proxy emitters [HKSS98, VADWG15, ZBX*21] which precompute internal transport into a function $P$ defined on a bounding surface, but extends this by absorbing the receiver's shading integral into the learned field $D_\theta$ [S1, unofficial]. This eliminates the need for runtime integration against the proxy, which was a bottleneck in previous methods [S1, unofficial]. The method amortizes the computational cost into a one-time training phase, allowing for constant-time per-pixel inference [S1, unofficial]. It is used for complex emitters with occluding housing, high-polygon emissive meshes, spatially varying emission, or deformable assemblies, and serves as a component in real-time rendering pipelines combined with denoised visibility [S1, unofficial].

## Sources

[S1] Real-time Rendering of Pre-integrated Neural Emitters, https://arxiv.org/abs/2610.06762, fetched 2026-10-30 (unofficial)
