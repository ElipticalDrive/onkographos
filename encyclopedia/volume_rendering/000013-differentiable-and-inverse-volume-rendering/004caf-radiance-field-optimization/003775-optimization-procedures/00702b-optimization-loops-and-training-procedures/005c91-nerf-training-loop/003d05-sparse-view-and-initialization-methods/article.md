# Sparse View and Initialization Methods
## Overview
This family of methods addresses training Neural Radiance Fields (NeRF) with a limited number of input views by incorporating external priors or frame selection strategies [S1, S2, unofficial]. It differs from [Training Ray Marching and Integration](2199-training-ray-marching-and-integration.md) by focusing on *what* to supervise (geometry/visibility) rather than *how* to sample, and from [Progressive and Dynamic Scene Growth](8869-progressive-and-dynamic-scene-growth.md) by initializing or constraining the field from the start rather than growing it over time [G].

## Shared principles
This family incorporates external geometric, visibility, or semantic priors, or selects sparse frames, to guide NeRF optimization [S1, S2, unofficial]. Priors are computed from off-the-shelf tools (e.g., COLMAP, Mask R-CNN) or multi-view geometric consistency checks (e.g., warping) before or during training [S1, S2, unofficial]. The core mechanism involves mapping these external signals into the NeRF's optimization loop to constrain density $\sigma(\mathbf{x})$ and color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [G].

## Subtopics

### [NeRFVS](8667-nerfvs.md)
NeRFVS uses a geometry scaffold (pseudo depth maps) from off-the-shelf neural reconstruction to guide optimization. It differs from [ViP-NeRF](8690-vip-nerf.md) by using a pre-generated scaffold rather than computing visibility from warping, and from [Sparse NeRF Reconstruction with Geometric and Semantic Initialization](8779-sparse-nerf-reconstruction-with-geometric-and-semantic-initi.md) by not using semantic masks. It is chosen when a rough 3D scaffold is available but standard NeRF extrapolation fails.

### [ViP-NeRF](8690-vip-nerf.md)
ViP-NeRF introduces a visibility prior derived from Planar Scanning Volumes (PSV) to supervise the density field. It differs from [NeRFVS](8667-nerfvs.md) and [Sparse NeRF Reconstruction with Geometric and Semantic Initialization](8779-sparse-nerf-reconstruction-with-geometric-and-semantic-initi.md) by computing visibility directly from warped depth planes without auxiliary networks or pre-training. It is chosen for limited input scenarios (fewer than 50–100 views) where multi-view consistency can be explicitly enforced.

### [Sparse NeRF Reconstruction with Geometric and Semantic Initialization](8779-sparse-nerf-reconstruction-with-geometric-and-semantic-initi.md)
This method combines COLMAP-derived geometric priors with Mask R-CNN semantic segmentation to initialize the implicit radiation field. It differs from [NeRFVS](8667-nerfvs.md) and [ViP-NeRF](8690-vip-nerf.md) by using semantic weights to accelerate convergence and improve fidelity in structured scenes. It is chosen for sparse input (15–20 images) where semantic structure is known and can guide initialization.

### [SAX-NeRF](10031-sax-nerf.md)
SAX-NeRF is a method for sparse-view Cone-Beam CT (CBCT) reconstruction that models a view-independent radiodensity field $\rho(\mathbf{x})$ using a Line Segment-based Transformer (Lineformer). It differs from RGB NeRF methods by predicting radiodensity rather than color and using a Masked Local-Global (MLG) ray sampling strategy. It is chosen for medical imaging applications requiring high-quality 3D volumes from limited 2D X-ray projections.

### VISAR-Guided Sparse Frame Selection
A frame selection strategy that identifies maximally informative, non-redundant viewpoints from raw video footage to serve as input for NeRF training, addressing the challenge of sparse acquisition in field phenotyping [S1, unofficial]. It uses a weighted sum of sharpness (Laplacian variance $\psi_{sharp}$), motion (optical-flow magnitude $\psi_{motion}$), and coverage (inter-frame homography difference $\|\Delta H\|_F$) metrics [S1, unofficial]. Frames are scored as $s(v_t) = 0.4 \psi_{sharp}(v_t) + 0.3 \psi_{motion}(v_t) + 0.3 \psi_{coverage}(v_t)$ and selected via temporal non-maximum suppression with window size $\omega = 5$ [S1, unofficial].

### Subset of Frames (SOF)
A technique that renders every N-th frame from a camera animation to create a sparse subset of frames for NeRF training, while the testing data spans all frames of the same animation [S2, unofficial]. It registers training data by capturing every N-th frame from the active camera's animation path, and registers testing data using all frames of the same animation, including the training frames [S2, unofficial]. The NeRF model is trained on the sparse training subset and then used to render the full camera animation, suitable for interpolation or large static scene animations [S2, unofficial]. The active camera is used for registering both training and testing data [S2, unofficial].

## Background
This family addresses sparse-view reconstruction by selecting frames or injecting priors [S1, S2, unofficial]. VISAR and SOF address the data acquisition phase, selecting or subsampling frames to optimize the input set for sparse training [S1, S2, unofficial]. NeRFVS, ViP-NeRF, and the geometric-semantic initialization method incorporate geometric or visibility priors to stabilize training [S1, S2, unofficial]. SAX-NeRF extends these concepts to Cone-Beam CT (CBCT) reconstruction [S2, unofficial].

## Sources
[S1] Uncertainty-Aware 3D Plant Reconstruction from Sparse Video Frames Using Neural Radiance Fields, https://doi.org/10.21203/rs.3.rs-9904108/v1, fetched 2026-10-26 (unofficial)
[S2] maximeraafat/BlenderNeRF, https://github.com/maximeraafat/BlenderNeRF, fetched 2026-10-26 (unofficial)
