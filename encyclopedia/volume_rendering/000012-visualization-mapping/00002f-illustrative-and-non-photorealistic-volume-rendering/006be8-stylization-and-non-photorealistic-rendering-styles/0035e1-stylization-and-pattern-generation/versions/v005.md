# Stylization and Pattern Generation
## Overview
Stylization and Pattern Generation is a family of Non-Photorealistic Rendering (NPR) techniques for volume visualization [G]. It solves the problem of conveying complex 3D structure, curvature, and spatial relationships in continuous volumetric data, which lacks the well-defined surfaces of polygonal meshes [G]. Unlike siblings like [Stipple Volume Rendering](6321-stipple-volume-rendering.md) which uses point primitives, or [Example-Based Volume Illustration](6614-example-based-volume-illustration.md) which uses texture stamps, this family encompasses methods that generate explicit geometric lines, procedural patterns, or empirical media appearances to simulate artistic styles like engraving, stippling, or watercolor [G].

## Shared principles
See [Stylization and Non-Photorealistic Rendering Styles](20977-stylization-and-non-photorealistic-rendering-styles.md) for shared family principles [G].

## Subtopics

### [Stipple Volume Rendering](6321-stipple-volume-rendering.md)
Stipple Volume Rendering is an object-space NPR technique that represents volumetric data as a collection of point primitives (stipples) to create an illustrative, sketch-like appearance. It solves the problem of conveying complex 3D structure and features in a concise, communicative manner by abstracting unimportant details and emphasizing boundaries and silhouettes. Unlike image-space stippling which computes grey levels and generates points via Poisson distribution in the final image, this method determines the number and position of stipples per geometric primitive (voxel) directly in object space, allowing for specific feature enhancements such as silhouette curves and boundary detection. It builds on [Stylization and Pattern Generation](7612-stylization-and-pattern-generation.md) by applying point-based stylization to volumetric scalar fields [G].

### [Example-Based Volume Illustration](6614-example-based-volume-illustration.md)
Example-Based Volume Illustration is a technique that generates multiple illustrative styles (e.g., pen and ink, watercolor) by combining 3D pattern textures with color transfer from example images. It solves the problem of simulating professional illustrator styles while simplifying user interaction, which previously required manual assignment of textured cubes per object. It sets itself apart from siblings like [Stipple Volume Rendering](6321-stipple-volume-rendering.md) by using Wang Cubes for pattern synthesis and explicit color transfer algorithms rather than procedural stippling or curve generation.

### [Fake Media Methods](12347-fake-media-methods.md)
Fake media methods are rendering techniques that do not account for the physical phenomena of light transport but instead generate visually pleasant, realistic appearances suitable for applications where physical accuracy is not required. They differ from physically based volume rendering by decoupling illumination from the radiative transfer equation, relying on empirical models, texture synthesis, or simplified analytical solutions to achieve specific aesthetic goals. Unlike surface-based non-photorealistic rendering, these methods must determine volumetric features through local property analysis, as features vary continuously in three-dimensional space [G].

### [Hatching and Stroke-based Rendering](14156-hatching-and-stroke-based-rendering.md)
Hatching and Stroke-based Rendering is a family of NPR techniques that represent volumetric data using line primitives (strokes) rather than solid color or opacity [G]. It solves the problem of conveying 3D shape, curvature, and spatial relationships in continuous volumetric data, which lacks the well-defined surfaces of polygonal meshes [G]. Unlike siblings like [Stipple Volume Rendering](6321-stipple-volume-rendering.md) which uses point primitives, or [Example-Based Volume Illustration](6614-example-based-volume-illustration.md) which uses texture stamps, this family generates explicit geometric lines or curves aligned with local feature directions (such as principal curvatures or flow fields) to simulate artistic styles like engraving, etching, or pen-and-ink drawing.

### Procedural Pattern Coloring
- **Definition**: Procedural coloring for butterfly wings using polar coordinates in wing space to generate veins, margins, bands, and apex patterns [S1, unofficial].
- **Steps**:
    1. Convert wing coordinates to polar: `root = w - (0.04, 0.02)`, `ang = atan(root.y, root.x)`, `rad = length(root)` [S1, unofficial].
    2. Calculate base field color: mix `AMBER_DEEP` and `AMBER_BRIGHT` based on radius, then apply tint [S1, unofficial].
    3. Calculate vein pattern: combine three sine waves with different frequencies and powers, scaled by radius [S1, unofficial].
    4. Calculate margin, band, inner, and outer patterns using smoothsteps on outline and angle [S1, unofficial].
    5. Mix colors: start with field, mix in `INK` for veins, margin, and apex, mix in `CREAM` for inner and outer bands [S1, unofficial].

### Distance-based Non-Photorealistic Rendering
- **Definition**: A non-photorealistic technique improving depth perception by varying color temperature and intensity based on distance from the viewer [S2].
- **Steps**:
    1. Modulate each textured polygon drawn in the rendering process with a color selected based on the distance from the viewpoint [S2].
    2. Allow the user to interactively specify the mapping from distance to color and opacity using a transfer function styled interface [S2].
    3. During rendering, for each textured polygon, select a color from the distance-to-color map based on the polygon's distance from the viewpoint [S2].
- **Parameters**:
    - Color mapping: Closer objects mapped to warmer colors, distant objects to cooler colors [S2].
    - Transfer Function: A user-defined mapping from distance values to color and opacity values, implemented as an interface for interactive specification [S2].

### Stylization Controls
- **Definition**: A system providing user control over line rendering style and omission based on specific geometric and visibility attributes [S3].
- **Parameters**:
    - Line attributes controllable: width and color [S3].
    - Conditions for styling/omission: type of line (contour, suggestive contour, or cutting plane) [S3].
    - Conditions for styling/omission: originating isosurface (primary or secondary) [S3].
    - Conditions for styling/omission: result of the $s < 0$ test for finding 'inside' contours [S3].
    - Conditions for styling/omission: result of visibility testing [S3].
    - Conditions for styling/omission: side of a cutting plane on which the segment lies [S3].
    - Conditions for styling/omission: length of the loop from which a segment originates (used for detail elision) [S3].

### Prompt Augmentation Strategy
- **Definition**: A text expansion technique that replaces short style names with descriptive phrases to reduce linguistic ambiguity and improve stylization consistency [S4].
- **Parameters**:
    - Style prompt expansion: 'Fauvism' → 'painting, oil on canvas, Fauvism style'; 'Vincent van Gogh' → 'painting, oil on canvas, Vincent van Gogh self-portrait style' [S4].
- **Pitfalls**:
    - Linguistic ambiguity or semantically meaningless words may lead to unexpected or degraded stylization results [S4].

### PNeSM
- **Steps**:
    1. Utilizes a voxel-grid UV mapping network for 3D-to-2D projection and an appearance mapping for reconstructing radiance colors [S5].
    2. Employs a pretrained 2D stylization network for stylization mapping, enhanced with visual prompts, allowing 2D style patterns to be effectively adapted to unique 3D scenes [S5].

### Fast Painterly Method
- **Definition**: A rendering method to simulate a painting-like quality with visible brush strokes appearing three-dimensional, using height and opacity maps [S6, unofficial].
- **Steps**:
    1. Render particles using this method, adjusting the color of each particle according to the color properties of its neighbors to allow flame elements to visually merge [S6, unofficial].

### GS-Ada
- **Definition**: A baseline method that applies 2D stylization to rendered novel views independently [S7].
- **Steps**:
    1. Render novel views, then stylize each view independently using AdaIN [S7].
- **Comparison**:
    - Produces distorted geometry and lacks consistency compared to Ada-GS and GSS, as independent 2D stylization breaks spatial coherence [S7].

## Background
The family of stylization and pattern generation techniques in volume rendering has evolved from surface-based NPR methods, adapting them to the continuous nature of volumetric data [G]. Early work focused on stippling and hatching to convey structure [S2, S3]. Example-based methods introduced texture synthesis via Wang Cubes to simulate artistic styles like watercolor [S1, unofficial][S2]. Fake media methods provide real-time empirical approximations of light transport for specific media [S1, unofficial]. More recently, text-driven approaches have expanded the family to include prompt-augmented stylization [S4], while neural methods have introduced 3D Gaussian Splatting adaptations [S5, S7]. These methods are used in scientific visualization, medical imaging, and artistic rendering where physical accuracy is secondary to communicative clarity or aesthetic appeal [G].

## Sources
[S1] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S2] Interactive Multi-volume Visualization, https://doi.org/10.1007/3-540-46080-2_11, fetched 2026-10-26
[S3] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
[S4] NeRF-Art: Text-Driven Neural Radiance Fields Stylization, https://doi.org/10.1109/tvcg.2023.3283400, fetched 2026-10-26
[S5] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S6] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
[S7] Gaussian Splatting in Style, https://doi.org/10.1007/978-3-031-85187-2_15, fetched 2026-10-26
