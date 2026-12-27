# Glyph-based Vector/Tensor Visualization

Also called: Glyphs, Hedgehogs, Point Icons

## Overview
Glyph-based visualization maps vector or tensor data at sample points to geometric primitives (glyphs) to convey direction, magnitude, and shape [S3, unofficial][S4, book]. It solves the problem of interpreting high-dimensional field data by providing local, intuitive geometric cues, distinguishing itself from integral curve methods (like stream lines) by focusing on point-wise representation rather than connectivity [S3, unofficial].

## Shared principles
All methods evaluate a mapping function $M(\mathbf{x})$ at sample points $\mathbf{x}$ within the volume to produce visual attributes [G]. The core mechanism involves sampling the multi-component data field at $\mathbf{x}$, decomposing or normalizing the value (e.g., extracting magnitude, direction, eigenvalues, or phase), and applying a transfer function or geometric construction to map these features to rendering parameters such as color, opacity, or primitive geometry [G].

## Subtopics

### [Line Glyphs for Vector Field Visualization](2569-line-glyphs-for-vector-field-visualization.md)
Line Glyphs represent a 3D vector field as a grid of line segments, encoding orientation and magnitude geometrically and chromatically. Unlike Arrow Glyphs, which use directional markers to resolve orientation ambiguity, Line Glyphs rely on color coding and interactive camera rotation to convey direction, offering significantly higher performance and memory efficiency for dense visualizations. It is chosen when performance is critical or when the user can interactively rotate the view to resolve direction. See [Line Glyphs for Vector Field Visualization](2569-line-glyphs-for-vector-field-visualization.md).

### [Uncertainty Visualization Using Glyphs](11143-uncertainty-visualization-using-glyphs.md)
This method visualizes data uncertainty by mapping error values to visual properties of triangular facets generated during surface extraction. It solves the problem of conveying reliability information alongside geometry, allowing users to distinguish authentic data from noisy or interpolated regions. It differs from sibling methods like [Line Glyphs](2569-line-glyphs-for-vector-field-visualization.md) or [Arrow Glyphs](2663-arrow-glyphs-for-vector-field-visualization.md), which encode vector direction and magnitude, by focusing exclusively on scalar error metrics. It differs from [Uncertainty Visualization Using Blurring Texture](#uncertainty-visualization-using-blurring-texture) and [Uncertainty Visualization Using Transparency](#uncertainty-visualization-using-transparency) by using distinct geometric shapes or sizes rather than texture distortion or alpha blending, providing categorical or magnitude-based visual cues that are distinct from the underlying surface color. See [Uncertainty Visualization Using Glyphs](11143-uncertainty-visualization-using-glyphs.md).

### [Diffusion Tensor Principal Eigenvector Display](12145-diffusion-tensor-principal-eigenvector-display.md)
This method simplifies the diffusion tensor model to display only the principal eigenvector for each voxel, representing local connectivity and anisotropy. It reduces full tensor information to a dominant directional component suitable for direct rendering or tracking, differing from full tensor glyphs like [Tensor Glyphs](12146-tensor-glyphs.md) by focusing exclusively on the primary diffusion direction. See [Diffusion Tensor Principal Eigenvector Display](12145-diffusion-tensor-principal-eigenvector-display.md).

### [Tensor Glyphs](12146-tensor-glyphs.md)
Tensor glyphs are point-icon visualization techniques that represent symmetric second-order tensors at specific spatial locations by mapping their eigenvalues and eigenvectors to the geometry and orientation of a base primitive. They solve the limitation of colormaps, which can display at most three distinct metrics or one direction per point, by providing a direct geometric encoding of scalar, vectorial, and tensorial information (eigenvalues/eigenvectors) simultaneously. Builds on [Multi-field, vector and tensor volume visualization](39-multi-field-vector-and-tensor-volume-visualization.md) shared principles [G]. Unlike standard ellipsoids, which suffer from visual ambiguity where different tensor shapes appear similar from certain viewpoints, or cuboids, which fail to convey rotational symmetry, advanced tensor glyphs (such as superquadrics) provide a continuous shape space that satisfies continuity, uniqueness, and unambiguity requirements. See [Tensor Glyphs](12146-tensor-glyphs.md).

### [Arrow Glyphs](22466-arrow-glyphs.md)
Arrow Glyphs resolve the direction ambiguity inherent in line-based vector field representations by rendering explicit arrow-shaped glyphs [G]. It sets itself apart from [Line Glyphs for Vector Field Visualization](2569-line-glyphs-for-vector-field-visualization.md) by providing unambiguous orientation cues through triangular faces that support shading, and from [Glyph-based Vector/Tensor Visualization](10535-glyph-based-vector-tensor-visualization.md) by focusing specifically on the geometric construction of directional arrows rather than general glyph placement strategies [G]. See [Arrow Glyphs](22466-arrow-glyphs.md).

### B-Field Vector Display
**Definition:** Display B-field direction vectors over the splat field with a local 'Directional Pulse' animation for direction reading [S1, unofficial].
**Steps:** Render B-field direction vectors [S1, unofficial]. Apply 'Directional Pulse' local animation as a visual cue for direction [S1, unofficial].
**Pitfall:** Directional Pulse is a visual cue only, not a time-evolution simulation [S1, unofficial].

### Local Arrows
**Definition:** A dynamic visualization method for vector fields that displays tens of arrows in a spherical region around the wand tip, where arrow size and angle indicate vector magnitude and direction [S2].
**Steps:** User selects 'Local Arrows' and presses wand button [S2]. Tens of arrows appear in a spherical region around the wand beam tip [S2]. As the user moves the wand, the bunch of arrows follows the hand motion in real time [S2]. Perform real-time spatial interpolation from the target grid data for each arrow to update its direction and magnitude [S2].

### Glyphs
**Definition:** A technique to visualize vector fields using geometric primitives other than simple line segments [S3, unofficial].

### Tensor Splatting
**Definition:** A direct splat-based technique for visualizing tensor fields (higher-dimensional fiber space). It utilizes orientation, scaling, color, and texture. The appearance is based on three shape factors: linearity, planarity, and sphericity, derived from eigenvalues [S4, book].
**Steps:** Compute shape factors (linearity, planarity, sphericity) from eigenvalues [S4, book]. If one dominant eigenvector exists, render as high linearity (green lines) [S4, book]. If two dominant eigenvectors exist, render as high planarity (red plane) [S4, book]. If three dominant eigenvectors exist, render as high sphericity (increased transparency) [S4, book].
**Formula:** The point distribution tensor at point $i$ with position $P_i$ is: $T_{dist}(i) = \sum_{k=0}^{N-1} (P_k - P_i) \otimes (P_k - P_i)^t$, where $N$ is the number of points to consider [S4, book].
**Parameter:** Neighborhood size: The neighborhood for computing the tensor was chosen four times the SPH particle radius [S4, book].
**History:** Shape factors based on Westin et al. (1997). Technique presented in Benger & Hege (2003) [S4, book].

### Point Distribution Tensor Visualization
**Definition:** A tensorial visualization technique that computes and visualizes the point distribution tensor to immediately identify regions of predominantly linear, planar, and isotropic distributions [S4, book].
**Usage:** Used in cosmological evolution simulations to depict the anisotropy of dark matter distribution (voids, filaments, clusters) which is not clearly visible in intensity distribution alone [S4, book].

## Background
Glyph-based visualization has roots in early vector field visualization, with "Hedgehogs" (3D directed line segments) and general "Glyphs" (cones, etc.) being standard techniques for visualizing velocity and magnetic fields [S3, unofficial]. The method was applied to various domains including blood flow, tornadoes, and plasma disruption [S3, unofficial]. In astrophysics and cosmology, tensor splatting and point distribution tensors were introduced to visualize the geometric properties of point clouds and dark matter distributions, leveraging shape factors derived from eigenvalues [S4, book]. The technique evolved to address limitations of ellipsoids and cylinders, leading to superquadric glyphs for better shape representation [S4, book].

## Sources
[S1] VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, https://github.com/VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, fetched 2026-10-26 (unofficial)
[S2] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
[S3] Visualization, https://www.cs.cmu.edu/~jkh/462_s07/24_visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
