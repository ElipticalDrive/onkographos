# Implicit Surface Primitives

Also called: Blobbies

## Overview
Implicit Surface Primitives represent 3D geometry as the zero-level set of a scalar field function $f(\vec{x})$ [S1, unofficial]. This method solves the problem of representing complex, continuous geometry without storing discrete topological data (meshes or voxels) by evaluating an analytical filter function $f$ at arbitrary points in space [S1, unofficial]. What sets it apart from explicit surface definitions is that the geometry is defined analytically through this filter function, allowing for smooth morphing and organic blending of shapes [S1, unofficial].

## Shared principles
All methods in this family rely on the evaluation of a scalar field function $f$ over a domain $\Omega \subseteq \mathbb{R}^3$ [S1, unofficial]. The core mechanism identifies the surface as the locus of points where the function output equals a specific constant, typically zero [S1, unofficial].

**Mathematical Definition:**
The implicit surface is defined as the set of points $\vec{x}$ satisfying:
$$ \{\vec{x} \in \mathbb{R}^3 \mid f(\vec{x}) = 0\} $$
[S1, unofficial]

More generally, an isosurface at isovalue $v$ is defined by:
$$ f(\vec{x}) - v = 0 $$
[S1, unofficial]

**Function Properties:**
1. **Mapping:** The function maps any point in N-dimensional space to a real number:
   $$ \forall \vec{x} \in \mathbb{R}^3, f(\vec{x}) \in \mathbb{R} $$
   [S1, unofficial]
2. **Filter/Kernel:** The function $f$ acts as a filter or form [S2]. It can be algebraic or transcendental, and defined globally or as piecewise kernels [G].
3. **Support:** The function can be defined globally over the entire domain or as piecewise kernels with local support [G].
4. **Sign Convention:** While the zero set defines the surface, the sign of $f(\vec{x})$ often carries semantic meaning [G]. In Signed Distance Functions (SDFs), $f(\vec{x}) > 0$ indicates outside, $f(\vec{x}) < 0$ indicates inside, and $f(\vec{x}) = 0$ is on the surface [G].

**Evaluation:**
The geometry is not stored as a discrete structure but is computed on-demand [G]. For volume rendering, this means evaluating $f(\vec{x})$ at sample points along rays or within voxels [Implicit Surface Primitives](1800-implicit-surface-primitives.md) [G].

**Field Composition:**
Surfaces can be easily and smoothly morphed and deformed by slowly changing the attributes of the control primitives [S1, unofficial]. Geometric primitives don't need to only add to the field; making the coefficient 'a' in the field functions negative turns that primitive into a subtractive contributor [S1, unofficial].

## Subtopics

### [Metaball Field Evaluation](1017-metaball-field-evaluation.md)
Metaball Field Evaluation generates and updates a 3D scalar density volume representing dynamic metaballs using a CPU-GPU pipeline, typically via compute or fragment shaders. It solves the problem of converting discrete, moving atomic positions into a continuous volumetric representation suitable for surface extraction or raymarching. Unlike [Implicit Field Composition](2652-implicit-field-composition.md), which composes general implicit primitives, this method specifically sums inverse-distance or Gaussian contributions from moving spheres to create organic, merging blob shapes.

### [Distance to Hypertextures](1555-distance-to-hypertextures.md)
Distance to Hypertextures adds procedural detail to a surface object by treating it as having a finite thickness (a 'fuzzy' region) rather than a zero-thickness boundary. It uses a characteristic function to define the object's interior, exterior, and transition zone, allowing procedural noise to be evaluated within a volumetric region around the object rather than only on the surface. This method enables sphere tracing with distance bounds by deforming implicit surfaces via procedural noise added to the function's range instead of the domain.

### [Superelliptic Blends](2051-superelliptic-blends.md)
Superelliptic blends (also known as pseudonorm blends) are a local geometric deformation technique for implicitly defining the union of two or more signed distance functions (SDFs). This method computes a $p$-norm distance to the blended union, allowing for smooth transitions between surfaces controlled by a tightness parameter $p$. It differs from global additive field methods by operating directly on distance values and maintaining local support.

### [Soft Metablobby SDF](2753-soft-metablobby-sdf.md)
Soft Metablobby SDF is a procedural implicit surface method that approximates Gaussian blobby fields using piecewise cubic polynomials to avoid expensive exponentiation and iterative root finding. It defines a smooth, blended volume from a set of key points, where the surface is the zero-crossing of the summed field. Unlike standard metaballs that use Gaussian kernels, this method localizes the influence of each point to a finite radius, providing a bounded support that simplifies culling and distance estimation.

### [Implicit Surface Definition](2798-implicit-surface-definition.md)
Implicit Surface Definition represents 3D geometry as the zero-level set of a scalar field function $f(\vec{x})$. It defines surfaces by evaluating a function at arbitrary points in space rather than storing discrete topological data. What sets it apart from explicit surface definitions is that the geometry is defined analytically through a filter function $f$.

### [Half-Space Field Generation](4006-half-space-field-generation.md)
Half-Space Field Generation creates a binary volume mask by assigning values to voxels based on a spatial or level-set condition, effectively gating simulation or rendering computations. It differs from continuous implicit primitives by discretizing the domain boundary into a hard binary mask rather than evaluating a smooth scalar field for isosurface extraction [G]. This method restricts physical simulation (such as pressure solving or force application) to active regions, ignoring empty space like air.

### [Implicit Geometry Sampling](6685-implicit-geometry-sampling.md)
Implicit Geometry Sampling is a technique for generating volume data from mathematical implicit functions, providing value and gradient at any point in space without discrete voxel grids. It solves the problem of defining complex, continuous geometry for volume rendering by evaluating a scalar field function $f(\vec{x})$ on-demand [G]. Unlike sibling methods that may rely on precomputed grids or specific primitive compositions, this method provides an abstract interface for sampling arbitrary implicit geometries, returning position, scalar value, and gradient. It builds on [Implicit Surface Primitives](1800-implicit-surface-primitives.md) by implementing the core evaluation mechanism for specific algebraic and transcendental functions [G].

### [Specific Implicit Primitives](8499-specific-implicit-primitives.md)
Specific Implicit Primitives are concrete mathematical functions used to define scalar fields for procedural volume rendering and ray marching [G]. They solve the problem of generating complex geometry without storing discrete mesh or voxel data by evaluating a signed distance or field function $f(\vec{x})$ on demand [G]. This family is distinguished from its siblings by providing closed-form, analytically defined primitives (such as tori, soft objects, and gyroids) rather than composite fields or generic sampling routines [G].

### [Metaball-based Envelope Painting](8803-metaball-based-envelope-painting.md)
Metaball-based Envelope Painting is an interaction model for defining a Volume of Interest (VOI) or Region of Interest (ROI) within unsegmented volumetric data by "painting" an implicit envelope around features of interest. It solves the problem of intuitive, context-preserving volume exploration by replacing complex transfer function tuning with a direct spatial marking metaphor. Unlike techniques using independent surface-bound brushes or fixed-depth peeling regions, this method uses a higher-level shape representation (Metaballs) to create organic, merging envelopes that allow for real-time previewing of the visualization effect before final deposition.

### [Implicit Function Evaluation](14250-implicit-function-evaluation.md)
Implicit Function Evaluation generates voxel coordinates or scalar field values defined by a custom mathematical function $f(x, y, z)$. It solves the problem of defining geometry procedurally rather than storing discrete mesh or voxel data, allowing for infinite resolution and easy parameterization. It differs from [Metaball Field Evaluation](1017-metaball-field-evaluation.md) by evaluating a single global function per point rather than summing contributions from multiple localized sources, and from [Implicit Surface Primitives](1800-implicit-surface-primitives.md) by focusing on the general mechanism of assigning scalar values to a grid rather than specific primitive shapes.

### Compact Polynomial Kernel
A kernel family used to define skeleton-based implicit surfaces, characterized by local support required for efficient field evaluation on large skeletons and efficient closed-form evaluation of the integral field equation for line segment primitives with linearly interpolated prescribed thickness [S2]. The support of an individual primitive is a sphere-cone defined by scaling the two primitive endpoints' radius by a factor $\sigma$ [S2]. It is parametrized by a degree parameter $i$ and a scale parameter $\sigma$ [S2].

## Background
The concept of implicit surfaces as contours through a scalar field in 3D space has been increasingly popular [S1, unofficial]. The field value at any point is determined by underlying primitive geometric objects, normally points, line segments, and polygonally bounded planes [S1, unofficial]. An increasingly popular approach has been the use of field functions in 3D, where surfaces are isosurfaces through the field [S1, unofficial].

Perhaps the earlier widely used field function is attributed to Jim Blinn and modelled after electron density fields [S1, unofficial]. The van der Waals surfaces of molecules (roughly speaking, iso-potentials of the electron density) are described in this context [S1, unofficial]. People have known for a long time that if one has two implicit surfaces $f(x,y,z)=0$ and $g(x,y,z)=0$ that are fairly continuous, with a common sign convention (f and g positive on the inside, negative on the outside, say), then the implicit surface defined by $f+g=0$ is a blend of the shapes [S1, unofficial].

Implicit surfaces can most readily be viewed in traditional rendering packages by polygonisation with for example the marching cubes algorithm [S1, unofficial]. Alternatively various researchers have written raytracers that trace implicit surfaces directly [S1, unofficial].

## Sources
[S1] Implicit surfaces - Paul Bourke, https://paulbourke.net/geometry/implicitsurf/, fetched 2026-10-28 (unofficial)
[S2] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
