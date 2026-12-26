# Rendering and Post-Processing
## Overview
Rendering and Post-Processing rasterizes blocky meshes extracted from volumetric data, handling transparency, visual quality enhancement, and specialized geometry types like vegetation [G]. It differs from sibling methods like [Blocky Mesh Alpha Rendering](3569-block-mesh-alpha-rendering.md) and [Crossed Vegetation Rendering](18924-crossed-vegetation-rendering.md) by encompassing a broader pipeline that includes smoothing, tessellation, and specific texturing strategies, rather than focusing solely on alpha blending or specific geometry culling [G].
## Shared principles

## Subtopics

### [Block Mesh Alpha Rendering](3569-block-mesh-alpha-rendering.md)
Sorts transparent chunk meshes back-to-front relative to the camera's primary viewing axis to enable correct alpha blending without full scene depth sorting [G]. Choose this for voxel chunks requiring efficient transparent rendering [G].

### [Quality Enhancement (Smoothing and Tessellation)](10395-quality-enhancement-smoothing-and-tessellation.md)
Applies smoothing operators and detail tessellation to block-like meshes to improve visual quality [G]. Choose this for high-fidelity rendering of blocky meshes, especially for liquids or soft surfaces [G].

### [Crossed Vegetation Rendering](18924-crossed-vegetation-rendering.md)
Renders vegetation as two intersecting, double-sided alpha-cutout planes instead of solid cubes [G]. Choose this for rendering grass, ferns, bushes, flowers, and vines to avoid visual artifacts from solid occluders [G].

### Ocean Mesh Rendering
Extends grid content to a flat area fitting the camera's view, typically used with displacement textures like Phoenix FD Ocean Texture [S1]. Choose this for rendering liquid surfaces that require camera-resolution-dependent subdivision [S1]. The ocean surface generates only when the liquid touches the sides and bottom of the grid, which act as a container [S1]. Mesh detail depends on camera resolution: one or several polygons per pixel are generated based on the Ocean Subdivisions option [S1].

## Background
Originating from volumetric simulation software like Phoenix for 3ds Max, this family addresses the need to render complex volumetric data (liquids, smoke, fire) as efficient mesh-based geometry [S1]. It includes options for rendering upper liquid surfaces (Cap Mesh) and extending grid content to flat areas fitting the camera's view (Ocean Mesh) [S1]. Volumetric shader settings control emissive fire color, diffuse smoke color, and smoke opacity [S1].
## Sources
[S1] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
