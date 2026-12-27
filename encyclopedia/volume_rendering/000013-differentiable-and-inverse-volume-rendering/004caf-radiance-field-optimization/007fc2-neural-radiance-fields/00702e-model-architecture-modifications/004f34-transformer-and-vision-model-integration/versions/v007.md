# Transformer and Vision Model Integration


## Overview
This family integrates Vision Transformers (ViT) and other vision models into NeRF architectures to replace or augment the standard coordinate-based MLP, enabling generalizable novel view synthesis and cross-scene appearance transfer [G]. It addresses the computational cost of per-scene optimization by conditioning the radiance field on 2D image features extracted from pre-trained backbones [G]. Unlike sibling methods that rely solely on latent codes or explicit voxel grids, this approach directly maps 2D vision features to 3D spatial queries via attention or interpolation mechanisms [G].

## Shared principles
The baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) defines a continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma$ is the volume density, and $\mathbf{c} \in \mathbb{R}^3$ is the view-dependent color [G]. The rendering process integrates these outputs along rays using standard volume rendering equations [G].

Most modifications in this family retain the core volume rendering equation but alter one or more of the following components:
1.  **Input Space:** Augmenting $\mathbf{x}$ and $\mathbf{d}$ with external feature vectors $\mathbf{f}$ from vision models, or with conditioning signals for dynamic and generative modeling [G].
2.  **Network Topology:** Replacing the monolithic MLP with specialized branches, modular experts, or hybrid structures combining MLPs with convolutional or transformer backbones [G].
3.  **Output Space:** Extending the output tuple $(\sigma, \mathbf{c})$ to include additional fields such as uncertainty, semantic labels, or physical properties [G].

## Subtopics

### [ViT-NeRF](13878-vit-nerf.md)
ViT-NeRF combines a Vision Transformer (ViT) to encode global shape information and a 2D CNN to extract local appearance features, conditioning volume rendering on hybrid per-pixel features. It addresses the limitation of pure global feature methods, which compromise rendering quality for views close to the input view, by fusing long-range dependencies with local appearance consistency. Unlike CodeNeRF and DISN, it does not require a canonical coordinate system to utilize global features, and compared to SRN and PixelNeRF, it produces sharper edges and clearer structures on invisible parts. Choose this method when single-image synthesis requires both global structural coherence and local texture fidelity. See [ViT-NeRF](13878-vit-nerf.md).

### [VisionNeRF](13885-visionnerf.md)
VisionNeRF infers a 3D radiance field from a single unposed input image by combining global features learned from a ViT and local appearance features extracted from a 2D CNN. It solves the degradation of rendering quality in occluded regions by using self-attention to retrieve relevant features from distant parts of the source view, rather than querying features along the ray corresponding to the visible surface. It differs from TransNeRF by adopting a radiance field representation with per-pixel information from feature maps, providing an explicit mapping between the input image and 3D point queries. Choose this method when camera poses are unavailable and occlusion handling is critical. See [VisionNeRF](13885-visionnerf.md).

### [TransNeRF](13907-transnerf.md)
TransNeRF is a generalizable neural radiance field method that learns a generic scene representation for novel view synthesis using an encoder-decoder Transformer framework, eliminating the need for per-scene optimization. Unlike standard NeRF which optimizes a scene-specific MLP, TransNeRF aggregates multi-view information from a set of source images into a coordinate-based representation via attention mechanisms, allowing it to generalize to unseen scenes without fine-tuning. It differs from previous pooling-based multi-view methods by exploring deep relationships among multiple views and preserving local consistency of the 5D radiance field through ray-cast space processing. Choose this method when generalizing across diverse scenes without per-scene training is required. See [TransNeRF](13907-transnerf.md).

### [NeRF Analogies](18133-nerf-analogies.md)
NeRF Analogies transfers visual appearance attributes from a source NeRF to a target NeRF by establishing dense semantic correspondences using Vision Transformer (ViT) features. It solves the problem of style or texture transfer in 3D scenes by mapping semantically similar regions between two distinct objects, creating a "NeRF analogy" where the target object adopts the appearance of the source. Unlike sibling methods that modify architecture for general feature integration, this method specifically leverages the semantic depth of DiNO-ViT features to guide the optimization of the target NeRF's color output, distinguishing itself from simpler feature-matching approaches like SIFT which fail to capture semantic similarity. Choose this method when cross-scene appearance editing or style transfer is the primary goal. See [NeRF Analogies](18133-nerf-analogies.md).

#### Mixture of View Experts (MoE) in GNT
- **Definition:** A modification to the GNT view transformer where dense MLP layers are replaced with sparsely activated Mixture-of-Experts (MoE) layers to specialize different components for specific rendering properties (e.g., diffuse vs. specular reflection) [S1].
- **Step:** Replace the dense MLP layer in the view transformer with a sparsely activated MoE layer composed of a set of half-sized MLP experts $\{f_e\}_{e=1}^E$ [S1].
- **Formula:** The routing weights are computed as $R(x) = \text{softmax}(\text{TopK}(G(x), K))$, where $G$ is the learnable network within the router [S1]. The output is the weighted summation of the selected experts. A diversity regularizer $L_{div} = \text{CV}(\mathbb{E}_{r \sim R} \mathbb{E}_{x \in r} R(x))$ is applied, where $\text{CV}(g) = \text{mean}(g)/\text{var}(g)$, to encourage different views to exploit the expert space and different experts to capture nuances [S1].
- **Parameters:** $K=2$ (number of top experts selected), $E=4$ (total expert candidates), Expert Size is half the dense MLP size, and $\lambda_{div} = 1 \times 10^{-3}$ [S1].

## Background
The integration of vision transformers into NeRFs emerged to enable generalizable novel view synthesis and cross-scene appearance transfer without per-scene optimization [G]. Early methods like ViT-NeRF and VisionNeRF demonstrated that pre-trained vision backbones could provide robust global and local features for single-image synthesis [G]. TransNeRF extended this paradigm by using transformer decoders to aggregate multi-view information into a coordinate-based representation, eliminating per-scene tuning [G]. NeRF Analogies later applied these semantic features for cross-scene appearance transfer by optimizing target NeRFs to match source appearance via semantic correspondences [G]. The use of Mixture-of-Experts in generalizable NeRFs (GNT) further refined this approach by replacing dense MLP layers with sparsely activated experts to specialize different components for specific rendering properties like diffuse and specular reflection [S1].

## Sources
[S1] Enhancing NeRF akin to Enhancing LLMs: Generalizable NeRF Transformer with Mixture-of-View-Experts, https://doi.org/10.1109/iccv51070.2023.00296, fetched 2026-10-26
