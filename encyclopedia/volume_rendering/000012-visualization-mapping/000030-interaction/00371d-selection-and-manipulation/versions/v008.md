# Selection and Manipulation


## Overview
Selection and Manipulation provides mechanisms for users to identify, isolate, and modify specific subsets of volumetric data or scene objects during the rendering process [G]. It translates abstract user intent into concrete parameter changes within the rendering pipeline, such as modifying transfer functions, hiding geometry, or altering instance states [G]. It is distinguished from [Clipping](1444-clipping.md) and [Cropping](1648-cropping.md) by focusing on semantic or data-driven subsets rather than purely geometric boundaries, and from [Focus+Context Visualization via Deformation](3001-focus-context-visualization-via-deformation.md) by directly modifying data state rather than visually distorting the scene [G].

## Shared principles
Builds on [Interaction](41-interaction.md), which covers the shared feedback loop mechanism, parameter categories, and mathematical modeling for this family [G].

## Subtopics

### [Brushing and Linking with Hilbert Codes](10912-brushing-and-linking-with-hilbert-codes.md)
This method connects 1D visualization views with 3D volume rendering by using Hilbert space-filling curve codes to define selection ranges. When a user selects a Region of Interest (ROI) in the 1D plot, the corresponding cells in the 3D view are highlighted. It differs from standard spatial selection by mapping the selection criterion to a 1D range of Hilbert codes rather than a 3D bounding box, allowing for a compact representation of non-contiguous spatial regions.

### [RemoveInstancesOp](19370-removeinstancesop.md)
`RemoveInstancesOp` is an interaction primitive that removes selected Gaussian instances from the live rendering list while preserving their underlying data to enable strict Last-In-First-Out (LIFO) undo operations. It differs from standard undo mechanisms by enforcing a rigid edit history where older operations cannot be undone until the current operation is reversed, ensuring that selection ranges remain meaningful for subsequent actions.

### [Ray-based Picking](19665-ray-based-picking.md)
Ray-based picking constructs a selection ray from user input to identify target objects in volume rendering [G]. It is distinguished from [Object Manipulation](22032-object-manipulation.md) and [Brush-based Interaction](22851-brush-based-interaction.md) by its reliance on discrete ray-object intersection tests [G], and from [Brushing and Linking with Hilbert Codes](10912-brushing-and-linking-with-hilbert-codes.md) by its focus on single-point selection [G].

### [Object Manipulation](22032-object-manipulation.md)
Object manipulation allows users to alter 3D data geometry or orientation, such as changing a model's curvature, to support inter-user understanding in collaborative settings. It differs from [Ray-based Picking](19665-ray-based-picking.md) by directly modifying scene state via face dragging rather than merely selecting data, and from tangible interaction methods by using depth rays and standard input devices instead of physical reference objects [G].

### [Brush-based Interaction](22851-brush-based-interaction.md)
Brush-based interaction allows users to select, modify, or inspect subsets of volumetric or splat-based data by defining a spatial region (the "brush") and applying operations to elements within it [G]. It solves the problem of intuitively targeting specific data structures without requiring precise geometric modeling or manual indexing [G]. Unlike [Ray-based Picking](19665-ray-based-picking.md) which targets single objects or points, this family supports continuous, multi-point selection and modification [G]. It differs from [Brushing and Linking with Hilbert Codes](10912-brushing-and-linking-with-hilbert-codes.md) by focusing on spatial manipulation of the volume/splats themselves rather than encoding selection states for linked views, and from [Object Manipulation](22032-object-manipulation.md) by operating on raw data samples rather than abstracted scene objects [G].

#### Selection Interaction States
- **Integrated:** Selection acts as fully belonging to the 3D scene. Movement depends on distance to origin; can move out of viewport or be occluded [S1].
- **Decoupled:** Selection fully decoupled from scene. Independently manipulated, not affected by viewing transformation [S1].
- **Pinned:** Hybrid mode. Object pinned to current image space position. On-screen location static, but affected by rotations (same relative rotation as viewpoint) [S1].

#### Hybrid Selection for Editing
- Generate selection masks from both hard selection and soft selection methods [S2].
- Apply a bitwise OR operation between the two masks to obtain the final selected region [S2].

#### Lasso Selection
- Paint regions in the attribute space view to select data points for TF inclusion [S3].
- Remove selected points to create voids or isolate structures in the volume visualization [S3].
- Apply across multiple dynamic projection views to sculpt TF regions in high-dimensional space unreachable by static 2D views [S3].

#### Geometric Region Selection
- **Definition:** A mechanism that allows users to select geometric regions (spheres, ellipsoids, cylinders) without manually handling grid patches. It abstracts the underlying AMR grid structure [S4].
- **Steps:** 1. User specifies geometric parameters (e.g., center and radius for a sphere) [S4]. 2. yt machinery identifies grid patches intersecting the region [S4]. 3. yt identifies the most highly-refined grid patches within the region [S4]. 4. yt locates appropriate data on disk [S4]. 5. yt reads the data [S4]. 6. yt returns the data to the user [S4].
- **Pitfall:** Astrophysical phenomena are not rectangular prisms, making them ill-suited for analysis as rectangular prisms. Standard grid-based selection requires substantial overhead [S4].

#### 3D Volume Cursor
- **Definition:** A cursor represented as a small 3D object within the scene, leveraging the display's enhanced depth perception to mitigate occlusion and depth ambiguity issues found in conventional displays. A cursor represented as a volume rather than a point, allowing semitransparent visibility of objects behind it and enabling multi-object selection [S5].
- **Steps:** Implement smart cursor shrinking and wrapping algorithms to alleviate selection challenges in crowded scenes [S5].
- **Pitfall:** Selecting specific objects within an object crowd can be challenging [S5].

## Background
Not given in the sources.

## Sources
[S1] VolumeShop: An Interactive System for Direct Volume Illustration, https://doi.org/10.1109/vis.2005.135, fetched 2026-10-26
[S2] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
[S3] Multivariate volume visualization through dynamic projections, https://doi.org/10.1109/ldav.2014.7013202, fetched 2026-10-26
[S4] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
[S5] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
