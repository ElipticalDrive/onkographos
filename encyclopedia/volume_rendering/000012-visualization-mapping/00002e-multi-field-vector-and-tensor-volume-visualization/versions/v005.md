# Multi-field, vector and tensor volume visualization


## Overview
This family of methods extends standard scalar volume rendering to handle multi-component data, including vector fields (e.g., fluid velocity), tensor fields (e.g., diffusion tensors, stress tensors), and combinations of multiple scalar fields [G]. It solves the problem of visualizing high-dimensional or directional data by mapping complex field properties—such as magnitude, direction, anisotropy, or topological features—to visual attributes like color, opacity, and geometric primitives [G]. Unlike [Classification and transfer functions](38-classification-and-transfer-functions.md), which primarily map scalar values to opacity and color, this family explicitly handles multi-component inputs, often requiring decomposition (e.g., eigen-decomposition) or integration (e.g., streamlines) to extract perceptible features [G]. It differs from [Illustrative and non-photorealistic volume rendering](40-illustrative-and-non-photorealistic-volume-rendering.md) by focusing on the geometric and physical accuracy of the field representation rather than artistic style, and from [Interaction](41-interaction.md) by defining the static or dynamic mapping logic itself [G].

## Shared principles
All methods in this family evaluate a mapping function $M(\mathbf{x})$ at sample points $\mathbf{x}$ within the volume to produce visual attributes [G]. The core mechanism involves:
1.  **Input Evaluation**: Sampling the multi-component data field (vector $\mathbf{v}$, tensor $\mathbf{T}$, or multivariate scalar $\mathbf{s}$) at position $\mathbf{x}$ [G].
2.  **Feature Extraction**: Decomposing or normalizing the value to extract perceptible features [G]. For vectors, this may involve computing magnitude, curl, or divergence [G]. For tensors, this typically involves eigen-decomposition to find eigenvalues $\lambda_i$ and eigenvectors $\mathbf{v}_i$ [G]. For multivariate data, this may involve computing local correlations or invariants [G].
3.  **Mapping**: Applying a transfer function or geometric construction to map these features to rendering parameters [G]. This can yield:
    *   **Scalar attributes**: Opacity $\alpha$ and color $\mathbf{c}$ derived from invariants (e.g., anisotropy, stress magnitude) [G].
    *   **Geometric primitives**: Glyphs, streamlines, or tensorlines constructed from directional data [G].
    *   **Composite attributes**: Coupling different fields to different visual channels (e.g., one field for opacity, another for color) [G].
4.  **Integration**: These parameters modulate the contribution of each sample during the rendering pass, either via ray-marching integration for scalar attributes or rasterization/compositing for geometric primitives [G].

## Subtopics

### [Stream Lines](4796-stream-lines.md)
Stream lines are a visualization method for vector fields that trace the trajectories of massless particles, solving the problem of revealing flow direction and structure in continuous data. Unlike static glyphs which only show local orientation, stream lines trace continuous trajectories through the field. They are distinct from path lines (time-varying particle tracks) and streak lines (continuous release from a point) by being tangential to the flow field at a specific instant in time, assuming steady-state conditions.

### [Diffusion Tensor Imaging (DTI) Visualization](5713-diffusion-tensor-imaging-dti-visualization.md)
Diffusion Tensor Imaging (DTI) Visualization is the rendering of 3x3 symmetric diffusion tensors, native to MRI-based acquisition, to reveal microstructural properties of biological tissues. It visualizes anisotropic water diffusion to infer neural connectivity and tissue integrity. The method employs continuous representations like fiber tract trajectories or direct volume rendering of DTI data.

### [Multi-field Visualization Combination](7061-multi-field-visualization-combination.md)
Multi-field Visualization Combination synthesizes dynamic visualizations by combining volumetric scalar fields (representing object location or intensity) with vector field geometry (representing motion or flow). It solves the problem of interpreting large video streams by simultaneously conveying static object structure and dynamic motion status in a single view. It differs from [Simultaneous Visualization](8143-simultaneous-visualization.md) by focusing on the specific combination of object volume with optical flow glyphs/streamlines, whereas the sibling category broadly covers multidimensional strategies including non-photorealistic strokes.

### [Error Metric for Vector Fields](7084-error-metric-for-vector-fields.md)
This method quantifies the reconstruction or approximation error of a vector field to guide adaptive sampling or compression. Unlike scalar fields where a single isovalue defines the feature of interest, vector fields require multiple parameters (magnitude, gradient, curl, divergence) to characterize their structure. The method computes a weighted sum of individual error metrics for these derived quantities. A variant for regular grids uses the maximum relative $L_\infty$ error across velocity components to evaluate compression accuracy.

### [Vector Topology Analysis](7694-vector-topology-analysis.md)
Vector Topology Analysis is a technique for analyzing vector field topology based on critical point classification to capture global features of a flow field. It identifies critical points (where the vector magnitude is zero) and classifies them using the eigenvalues of the Jacobian matrix, then constructs a topology skeleton by tracing streamlines along eigenvectors. It differs from advection techniques like [Stream Lines](4796-stream-lines.md) by focusing on the structural skeleton and singularities rather than continuous trajectories [G], and from [Scalarization of Vector Fields](15218-scalarization-of-vector-fields.md) by preserving directional information through eigenvector-based tracing [G].

### [Multivalued Volume Error Metric](7816-multivalued-volume-error-metric.md)
The Multivalued Volume Error Metric is a view-dependent aggregation function used to evaluate the geometric approximation error of multi-valued volume datasets, where multiple scalar and/or vector fields are stored per mesh vertex. It combines individual error metrics for scalar and vector components into a single scalar value $E_m(T)$, enabling unified view-dependent visualization decisions such as adaptive mesh refinement or level-of-detail selection. It differs from single-field error metrics by explicitly weighting and normalizing heterogeneous field types to ensure equal influence.

### [Candy Cane Visualization](8029-candy-cane-visualization.md)
Candy Cane Visualization is a multi-field direct volume rendering technique that simultaneously visualizes two distinct fields by assigning one field to control opacity and the other to control color. It specifically addresses the challenge of revealing the internal structure of vortical flow regions while preserving the directional information of the vorticity field. Unlike standard two-field visualization which may use independent transfer functions for both color and opacity for each field, Candy Cane Visualization couples the fields such that enstrophy defines the volumetric presence and a Line Integral Convolution texture of the vorticity field defines the surface appearance. This creates vortex tube structures that resemble "candy canes" or "polkagris".

### [Continuous Indexed Points for Multivariate Volume Visualization](8878-continuous-indexed-points-for-multivariate-volume-visualizat.md)
Continuous Indexed Points is a technique for visualizing local linear correlations in multivariate volume data by encoding spatial neighborhood information into a density representation within parallel coordinates. It transforms spatial data points into a 2D image domain using point-line duality, allowing users to identify correlations between two or three variables via 1-flat and 2-flat indexed points. Unlike standard indexed points which are unbounded and asymmetric, this method uses an angle-uniform transformation and Kernel Density Estimation (KDE) to create a continuous, bounded density model that facilitates interactive exploration and occlusion shading.

### [Interactive Glyph Placement for Tensor Fields](10455-interactive-glyph-placement-for-tensor-fields.md)
Interactive Glyph Placement for Tensor Fields is an iterative particle-system algorithm that densely distributes tensor glyphs throughout a volume or slice to minimize overlap while preserving local tensor information. It solves the problem of visual clutter and regular-grid artifacts in tensor visualization by using a force-based repulsion model accelerated by a Delaunay triangulation. Unlike previous methods that require manual tuning of bin sizes or force parameters, this approach uses a parameter-less acceleration structure and intuitive visual parameters (glyph scaling and inter-glyph distance). It is specifically designed for interactive exploration, allowing planes to move through a volume without recomputing the acceleration structure.

### [Glyph-based Vector/Tensor Visualization](10535-glyph-based-vector-tensor-visualization.md)
Glyph-based visualization maps vector or tensor data at sample points to geometric primitives (glyphs) to convey direction, magnitude, and shape. It solves the problem of interpreting high-dimensional field data by providing local, intuitive geometric cues, distinguishing itself from integral curve methods (like stream lines) by focusing on point-wise representation rather than connectivity.

### [Stress Analysis Visualization](13937-stress-analysis-visualization.md)
Stress Analysis Visualization renders the internal mechanical state of a deformed object, typically within the context of linear elasticity isogeometric analysis, by mapping computed stress invariants to visual attributes. It solves the problem of making invisible internal forces (stress and strain) perceptible to an observer by calculating these fields on the fly from displacement data during volume rendering. Unlike sibling methods that visualize pre-computed scalar fields or vector directions directly, this method requires the simultaneous evaluation of tensor calculus operations (strain derivation and invariant calculation) at every sample point, distinguishing it from simpler scalarization techniques.

### [Combined DTI/MRI Volume Rendering](14416-combined-dti-mri-volume-rendering.md)
Combined DTI/MRI Volume Rendering is a technique that integrates the visualization of conventional scalar-valued MRI (providing high-resolution gyral structure and blood vessels) with Diffusion Tensor Imaging (DTI) data in a single volume rendering pass to aid surgical planning and navigation. It sets itself apart from sibling methods by restricting the diffusion tensor color map to the standard RGB model to avoid misleading color mixing, while using MRI data solely to highlight object boundaries via a grayscale transfer function. Unlike methods that apply different transfer functions to a single dataset, this approach selects different transfer functions on different modalities to build a combined image without distorting geometry.

### [Scalarization of Vector Fields](15218-scalarization-of-vector-fields.md)
Scalarization of Vector Fields converts multi-component vector data into single-value scalar fields to enable standard scalar rendering techniques like volume raymarching or isosurface extraction [G], as detailed in [Metric Scalar Field Rendering from Vector Fields](14065-metric-scalar-field-rendering-from-vector-fields.md). It sets itself apart from direct vector visualization methods (e.g., arrow glyphs or particle advection) by projecting vector data into metrics such as velocity magnitude, divergence, or curl, thereby discarding directional information to simplify the visual mapping [G].

### [Transfer Function and Color Mapping](15647-transfer-function-and-color-mapping.md)
Transfer Function and Color Mapping defines the mechanism by which scalar, vector, tensor, or multivariate data values are mapped to visual attributes such as color, opacity, and lighting parameters during volume rendering [G]. It solves the problem of perceptual ambiguity in volumetric data by allowing the user to selectively highlight specific features (e.g., high-density regions, specific flow directions, or conserved genomic sequences) while suppressing irrelevant background noise. Unlike sibling methods that focus on geometric construction (e.g., [Stream Lines](4796-stream-lines.md)) or topological analysis (e.g., [Vector Topology Analysis](7694-vector-topology-analysis.md)), this family focuses on value-to-attribute mapping logic, leveraging statistical distributions, complex number properties, or multi-channel similarity metrics to drive the visual output.

### [Multivariate Volume Rendering](21566-multivariate-volume-rendering.md)
Multivariate Volume Rendering is a visualization approach that handles multiple data fields (e.g., temperature and density) simultaneously, often using multi-variate transfer functions. It maps joint field values to rendering parameters such as color and opacity [G].

### [Dual Volume Rendering](22318-dual-volume-rendering.md)
Dual Volume Rendering is a visualization technique for displaying two scalar fields simultaneously within a volume to investigate their correlations. It extends standard texture-based volume rendering by using the transparency values from a second scalar field to define the isocontours (isobars) onto which the first scalar field is color-mapped. Unlike overlaid rendering, which conceals features in regions of rapid value changes or high concentrations, Dual Volume Rendering allows the viewer to follow steep gradients of both quantities simultaneously.

### [Tensor Shape and Invariant Analysis](22844-tensor-shape-and-invariant-analysis.md)
Tensor Shape and Invariant Analysis is a family of visualization mapping techniques that decompose second-order tensor fields into scalar invariants (such as eigenvalues, norms, or directional distributions) to reveal structural properties like anisotropy, stress type, or dominant orientation [G]. It distinguishes itself from sibling methods like [Glyph-based Vector/Tensor Visualization](10535-glyph-based-vector-tensor-visualization.md) by abstracting the tensor into statistical or geometric descriptors rather than rendering local geometric primitives [G], and from [Diffusion Tensor Imaging (DTI) Visualization](5713-diffusion-tensor-imaging-dti-visualization.md) by offering robust Cartesian-based representations (Shape Space) that remain stable for indefinite tensors where spherical coordinates fail.

### Level Set Visualization
- **Definition**: Visualizes level sets of large CT scans (e.g., $1024^3$) using slicemaps, which are small enough to fit in GPU memory and can be created by one slicing pass on the GPU [S1, unofficial].
- **Steps**: Estimate normals to compensate for the lack of binary information and reflect surface appearance. Keep several level sets at the same time and blend them together for interactive display [S1, unofficial].
- **Comparison**: Avoids texture transfer stalls associated with slicing and the infeasibility of Marching Cubes at $1024^3$ resolution [S1, unofficial].

### Hybrid Spatial Rendering
- **Definition**: A rendering approach combining volume rendering with glyphs and tensorlines, steered by a mask volume created from diagram view selections [S2, book].
- **Steps**: Create and update a mask volume through user selections (brushing) in the diagram views. Evaluate the mask volume to map selected features to geometrical tensor representations (glyphs, tensorlines) for focus regions [S2, book]. Visualize context regions using volume rendering [S2, book].

### Multi-dimensional Volume Summation
- **Definition**: Reduces 4D or 5D NIfTI datasets to 3D scalar volumes by summing along the first extra dimension [S3, unofficial].
- **Steps**: Check data shape length. If 4D, initialize `alldata` with first slice [S3, unofficial]. Loop over remaining dimensions and sum arrays [S3, unofficial]. For 5D tensor fields, sum first component [S3, unofficial].
- **Code**:
  ```python
  def sum_multidimensional_data(nim):
      if len(nim.data.shape) == 4: # multiple volume
          alldata = numpy.array(nim.data[0])
          for i in range(1, len(nim.data)):
              alldata = numpy.add(alldata, nim.data[i])
          return alldata
  ```

### Renzogram
- **Definition**: A visualization that displays kinematic and spatial information in a single contour plot [S4].
- **Steps**: Generate a contour plot that combines spatial coordinates with velocity/wavelength data. Assign one colour-coded contour per spectral channel to reveal multiple peaks or substructures in the velocity profile [S4].

### VTK Multi-Volume
- **Definition**: A volume rendering method that uses graphics hardware for rendering. It can render multiple overlapping volumes but is experimental and has limitations [S5].

### Volume Component Splitting
- **Definition**: Separates a multi-component volume into individual single-component volumes, one per scalar channel [S6, unofficial].
- **Steps**: Initialize empty vector. For each component index `i` from 0 to `GetNumberOfScalarComponents()-1`, create new `vtkImageData`, copy extent/spacing/origin, allocate scalars with original type and 1 component [S6, unofficial]. Iterate over volume extent `[extent[0]..extent[1]]`, `[extent[2]..extent[3]]`, `[extent[4]..extent[5]]` [S6, unofficial]. Cast source pointer to appropriate type based on `GetScalarType()` [S6, unofficial]. For each component `l`, copy `imgpoint[l]` to `vectimg[l]->GetScalarPointer(i, j, k)` [S6, unofficial].
- **Parameters**: `img` (vtkImageData*): Input multi-component volume. `vectimg` (vector<vtkImageData*>&): Output vector of single-component volumes [S6, unofficial].
- **Code**:
  ```python
  for l in range(len(vectimg)):
      # Cast source pointer to appropriate type based on GetScalarType()
      source_ptr = img.get_scalar_pointer(i, j, k, l)
      dest_ptr = vectimg[l].get_scalar_pointer(i, j, k)
      dest_ptr[0] = source_ptr[0]
  ```

### Data Component Structuring (Mark/Unmark)
- **Definition**: A mechanism to switch which Field component (e.g., 'wind', 'temperature') is treated as the active 'data' component for modules like Compute, while preserving other components [S7].
- **Steps**: Use the Mark module on a target component (e.g., 'wind') to make it the active data component. The previous 'data' component (if any) is automatically moved to a safe place called 'saved data' [S7]. The values from the marked component are copied into the 'data' component [S7]. Perform operations on the new data component using modules like Compute [S7]. Use the Unmark module to restore the previous state. Unmark places the modified values back into the component they were marked from (e.g., 'wind') and copies all values from 'saved data' back into the 'data' component [S7].
- **Pitfall**: The old unscaled values remain in memory in their original component, allowing access to both original and modified data simultaneously [S7].

## Background
The visualization of vector and tensor fields has evolved from simple glyph-based representations to complex, multi-field integration techniques [G]. Early work focused on glyph placement and topology analysis to understand flow structures [G]. With the advent of MRI, Diffusion Tensor Imaging (DTI) became a major driver for tensor visualization, leading to methods like Candy Cane Visualization and combined DTI/MRI rendering for medical applications [G]. The rise of GPU computing enabled real-time rendering of large-scale vector fields via stream lines and slicemaps, overcoming memory and bandwidth limitations [G]. More recently, methods have focused on multivariate error metrics and interactive glyph placement to handle the complexity of high-dimensional data in scientific and engineering contexts [G].

## Sources
[S1] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)
[S2] A Visual Approach to Analysis of Stress Tensor Fields, https://doi.org/10.4230/dfu.vol2.sciviz.2011.188, fetched 2026-10-26 (book)
[S3] chapering/PyVolRender, https://github.com/chapering/PyVolRender, fetched 2026-10-27 (unofficial)
[S4] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
[S5] Volume rendering — 3D Slicer documentation, https://slicer.readthedocs.io/en/5.0/user_guide/modules/volumerendering.html, fetched 2026-10-27
[S6] juanprietob/QtVTKViewer, https://github.com/juanprietob/QtVTKViewer, fetched 2026-10-27 (unofficial)
[S7] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
