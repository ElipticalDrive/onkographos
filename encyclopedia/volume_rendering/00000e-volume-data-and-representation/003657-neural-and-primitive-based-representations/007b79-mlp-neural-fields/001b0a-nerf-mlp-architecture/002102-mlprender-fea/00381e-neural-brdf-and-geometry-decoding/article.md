# Neural BRDF and Geometry Decoding

Also called: Appearance Feature Decoding

## Overview
Neural BRDF and Geometry Decoding maps learned scene appearance features to RGB colors, surface normals, and BRDF values using distinct Multi-Layer Perceptrons (MLPs) [S1, unofficial]. It solves the problem of predicting physically plausible material properties and geometry alongside color in neural radiance fields, enabling accurate relighting and normal estimation [S1, unofficial]. It differs from sibling methods like [NeRF with Per-Image Embeddings](2484-nerf-with-per-image-embeddings.md) by focusing on per-point material decoding rather than global image-level biases, and from [Linear Feature Decoder with Learned Color Basis](3352-linear-feature-decoder-with-learned-color-basis.md) by using non-linear MLPs for explicit BRDF and normal outputs rather than linear basis mixing.

## How it works
**Inputs and Outputs:**
The method takes a scene feature vector $a(x)$ at a 3D point $x$, the 3D coordinate $x$, and the view direction $d$ as primary inputs [S1, unofficial]. Optional physical parameters $p^*$ (such as albedo and roughness) may also be provided if available [S1, unofficial]. The outputs are RGB color values ($rgb$), a 3-channel surface normal vector ($nval$) [S1, unofficial], and BRDF values ($bval$), which are typically 3-channel [S1, unofficial].

**Data Structures:**
The core data structure is the appearance feature vector $a(x)$, which is defined as $a(x) = F[1, L]$, where $F$ is the total scene feature vector and $L$ denotes its length [S1, unofficial]. The remaining portion of $F$ is regarded as the appearance feature of the scene [S1, unofficial]. The coordinate $x$ is a 3D spatial vector, the view direction $d$ is a 3D vector, and $p^*$ represents optional scalar or vector physical properties [S1, unofficial].

**Numbered Steps:**
1. **Feature Extraction:** Compute or retrieve the scene feature vector $F$ for the query point $x$ [S1, unofficial]. Extract the appearance feature subset $a(x)$ from $F$ [S1, unofficial].
2. **Color Decoding:** Pass $a(x)$, $x$, and $d$ into the color MLP $C_{fuc}$ to produce the RGB output [S1, unofficial].
3. **Normal Decoding:** Pass $a(x)$ and $x$ into the normal MLP $n_{fuc}$ to produce the 3-channel surface normal $nval$ [S1, unofficial].
4. **BRDF Decoding:** Pass $a(x)$, $x$, $d$, and optional $p^*$ into the BRDF decoder $B_{dec}$ to produce the BRDF value $bval$ [S1, unofficial].

**Formulas:**
The decoding functions are defined as follows [S1, unofficial]:
$$B_{dec}: \{ a(x), x, d, p^* \} \rightarrow bval$$
$$C_{fuc}: \{ a(x), x, d \} \rightarrow rgb$$
$$n_{fuc}: \{ a(x), x \} \rightarrow nval$$
Where $bval$ is the output BRDF value, $rgb$ is the output RGB color values, $nval$ is the output 3-channel surface normal vector, and $p^*$ represents optional physical parameters like albedo and roughness [S1, unofficial].

**Parameters:**
$bval$ is a 3-channel BRDF output [S1, unofficial]. $p^*$ represents optional physical parameters such as albedo and roughness [S1, unofficial]. Specific layer counts and hidden dimensions for $C_{fuc}$, $n_{fuc}$, and $B_{dec}$ are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
If $p^*$ is not available, the BRDF decoder $B_{dec}$ must handle the absence of these inputs, potentially relying solely on $a(x)$, $x$, and $d$ [S1, unofficial]. The split between geometry features and appearance features within $F$ is not explicitly defined beyond the "remaining portion" [S1, unofficial]. Implementers must ensure $a(x)$ contains sufficient information for all three decoders [G]. The output $nval$ from $n_{fuc}$ is described as a "3-channel surface normal," implying it may need normalization to unit length before use in shading calculations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class NeuralBRDFGeometryDecoder(nn.Module):
    """
    Decodes appearance features into BRDF values, normals, and colors.
    Based on [S1, unofficial].
    """
    def __init__(self, feature_dim, hidden_dim=256, num_hidden_layers=8):
        super().__init__()
        # MLP for Color: inputs a(x), x, d
        self.color_mlp = self._build_mlp(feature_dim + 6, 3, hidden_dim, num_hidden_layers)
        # MLP for Normal: inputs a(x), x
        self.normal_mlp = self._build_mlp(feature_dim + 3, 3, hidden_dim, num_hidden_layers)
        # MLP for BRDF: inputs a(x), x, d, p*
        # p* is optional. Dimension is not specified in sources [S1, unofficial].
        self.brdf_mlp = self._build_mlp(feature_dim + 6, 3, hidden_dim, num_hidden_layers)

    def _build_mlp(self, input_dim, output_dim, hidden_dim, num_layers):
        layers = []
        current_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU()) # Standard activation [G]
            current_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, a_x, x, d, p_star=None):
        """
        Args:
            a_x: Appearance feature vector, shape (..., K)
            x: 3D coordinates, shape (..., 3)
            d: View direction, shape (..., 3)
            p_star: Optional physical parameters, shape (..., P)
        Returns:
            rgb: RGB values, shape (..., 3)
            nval: Surface normal, shape (..., 3)
            bval: BRDF values, shape (..., 3)
        """
        color_input = torch.cat([a_x, x, d], dim=-1)
        rgb = self.color_mlp(color_input)
        
        normal_input = torch.cat([a_x, x], dim=-1)
        nval = self.normal_mlp(normal_input)
        
        if p_star is not None:
            brdf_input = torch.cat([a_x, x, d, p_star], dim=-1)
        else:
            brdf_input = torch.cat([a_x, x, d], dim=-1)
        bval = self.brdf_mlp(brdf_input)
        
        return rgb, nval, bval
```

## Subtopics

### [TensoRF Feature Decoding Architecture](8181-tensorf-feature-decoding-architecture.md)
The TensoRF Feature Decoding Architecture maps compressed feature vectors to final radiance values in the TensoRF framework. It solves the problem of efficiently decoding appearance information from low-rank tensor factors without the computational overhead of large MLPs. It is distinguished from its parent, Neural BRDF and Geometry Decoding, by decoding standard radiance field outputs (color) rather than explicit BRDF or normal estimation. The architecture uses a minimal depth of 3 linear layers, which ablation studies show balances reconstruction quality with training speed.

### [Neural Surface Rendering](9960-neural-surface-rendering.md)
Neural Surface Rendering approximates physics-based rendering (PBR) by conditioning a coordinate-based neural shader on geometric attributes to predict pixel radiance. It differs from traditional PBR by learning complex view-dependent shading directly from multi-view observations rather than relying on predefined material parameters. It builds on [Neural BRDF and Geometry Decoding](8139-neural-brdf-and-geometry-decoding.md) by explicitly feeding the intersection point, surface normal, and view direction into the appearance network [G].

### [Neural SDF and Material MLPs](10268-neural-sdf-and-material-mlps.md)
This method defines the multi-layer perceptron (MLP) architectures and training schedules used to decode signed distance functions (SDF) and spatially-varying material properties (diffuse albedo, specular albedo, roughness) in neural implicit surface reconstruction pipelines, notably the IRON framework. It separates geometry and material decoding into distinct networks, allowing the material decoder to access high-level geometric context via latent feature vectors. Sinusoidal positional encoding is applied to inputs to compensate for the spectral bias of MLPs. It is distinguished from sibling methods like [TensoRF Feature Decoding Architecture](8181-tensorf-feature-decoding-architecture.md) by its explicit feature vector passing and tailored positional encoding frequencies.

### [Reflectance NeRF](14040-reflectance-nerf.md)
Reflectance NeRF is a neural network that predicts per-channel reflectance modification factors for a surface point, conditioned on its 3D position, viewing direction, lighting direction, and base albedo color. It extends standard neural rendering by explicitly modeling view-dependent and light-dependent reflectance properties to synthesize appearances under varying illumination. It builds on [Neural BRDF and Geometry Decoding](8139-neural-brdf-and-geometry-decoding.md) by providing a specific implementation for decoding appearance features into reflectance multipliers.

### [Rusinkiewicz Coordinate BRDF Evaluation](18916-rusinkiewicz-coordinate-brdf-evaluation.md)
This method evaluates a learned Bidirectional Reflectance Distribution Function (BRDF) by transforming view and light directions into a local coordinate frame aligned with the surface normal, converting them to Rusinkiewicz coordinates, and querying a neural network. It solves the problem of efficiently parameterizing complex anisotropic or isotropic reflectance properties in neural inverse rendering by leveraging the geometric symmetries of the half-vector and difference vector parameterization. It sets itself apart from siblings like [TensoRF Feature Decoding Architecture](8181-tensorf-feature-decoding-architecture.md) by explicitly using the Rusinkiewicz parameterization ($\hat{\mathbf{h}}, \hat{\mathbf{d}}$) rather than raw directions or spherical harmonics of raw directions, and from [Reflectance NeRF](14040-reflectance-nerf.md) by integrating this specific local-frame transformation into the neural decoding step.

### Volumetric Appearance Architectures
Volumetric Appearance Architectures model RGB and transparency using two identical neural network architectures that encode 3D points with trainable positional encoding and spherical harmonics for view direction [S2]. They differ from the main method by explicitly modeling transparency alongside RGB and using geometric features from k-SDF [S2]. They are used within the Volumetric Surfaces framework for representing fuzzy geometries with layered meshes [S2].

### BRDF Parameterization with Simplified Disney Model
This variant assigns BRDF properties (albedo $b \in [0, 1]^3$, roughness $r \in [0, 1]$) to each 3D Gaussian using a simplified Disney BRDF model to enable relighting [S3]. The specular term is calculated as $f_{s}(\boldsymbol {\omega }_{o}, \boldsymbol {\omega }_{i})=\frac {D(\boldsymbol {h};r) \cdot F(\boldsymbol {\omega }_{o},\boldsymbol {h}) \cdot G(\boldsymbol {\omega }_{i},\boldsymbol {\omega }_{o}, h; r)}{(\boldsymbol {n} \cdot \boldsymbol {\omega }_{i}) \cdot (\boldsymbol {n} \cdot \boldsymbol {\omega }_{o})}$, where $h = (\omega_i + \omega_o)/2$ [S3]. It differs from the main method by using discrete Gaussian attributes rather than continuous neural fields [S3]. Choose it when real-time point cloud relighting with explicit BRDF decomposition is needed [S3].

### Neural Material MLPs
Neural Material MLPs extend the TensoIR representation to explicitly model metallicness by adding it as an additional decoded parameter alongside albedo and roughness [S4]. Appearance features are interpolated from the appearance tensor $G_a$ and decoded using three separate networks: a radiance network $D_c$, a shading normal network $D_n$, and a material network $D_\beta$ [S4]. Metallicness scales the diffuse component of the Cook-Torrance reflectance model during physically-based rendering [S4]. It differs from base TensoIR by explicitly modeling metallicness, which the original architecture does not support [S4]. Choose it within the MaterialFusion pipeline for 3D physical properties reconstruction and relighting [S4].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Specific performance metrics (PSNR, SSIM, FPS) for this exact configuration are not provided in the sources [S1, unofficial].

**Scaling:**
Scaling to larger scenes requires efficient feature storage (e.g., voxel grids or hash tables) to retrieve $a(x)$, as the MLPs themselves are point-wise [S1, unofficial].

**Strengths and Limitations:**
Explicit prediction of normals and BRDF parameters enables physically plausible relighting and normal estimation [S1, unofficial]. The split between geometry features and appearance features within $F$ is not explicitly defined beyond the "remaining portion" [S1, unofficial].

**When to Use:**
Use when explicit material properties and normals are required for relighting or normal estimation tasks [S1, unofficial].

**When Not to Use:**
Avoid when only color output is needed or when explicit BRDF parameterization is not required [G].

## Background
The method originates from the STensoRRF paper, which proposes a tensorial relighting radiance field for single-tensor scene representation [S1, unofficial]. It was developed to address the need for accurate relighting by approximating incident light fields, including direct and indirect lighting [S1, unofficial]. The approach imitates incident light simulation methods using spherical Gaussians for global illumination [S1, unofficial].

## Sources
[S1] STensoRRF:Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation, https://doi.org/10.20944/preprints202401.1085.v1, fetched 2026-10-30 (unofficial)
[S2] Volumetric Surfaces: Representing Fuzzy Geometries with Layered Meshes, https://doi.org/10.1109/cvpr52734.2025.01991, fetched 2026-10-26
[S3] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S4] MaterialFusion: Enhancing Inverse Rendering with Material Diffusion Priors, https://doi.org/10.1109/3dv66043.2025.00079, fetched 2026-10-29
