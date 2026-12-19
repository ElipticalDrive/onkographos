# Field Function and Value Modifications

Also called: Scalar Field Modification, Field Function Modification

## Overview
This family modifies the scalar field function $f(x,y,z)$ or its evaluation logic prior to or during the Marching Cubes traversal to inject geometric features, interactive edits, or topological constraints directly into the data domain [G]. It solves the problem of standard linear interpolation smoothing sharp features or failing on ambiguous cases without rebuilding global noise or altering lookup tables [G]. It differs from siblings like [Snap Marching Cubes](2181-snap-marching-cubes.md) (which snaps vertices to grid lines) or [Edge Groups](14157-edge-groups.md) (which groups edges for simplification) by operating on the input field rather than the geometric output domain [G].

## Shared principles
All variants in this family accept a 3D scalar field defined on a structured grid and produce a triangle mesh [G]. They build on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G]. The shared mechanism is evaluating an augmented scalar field function $f(x,y,z)$ during traversal, where the base grid values are modified by gradients, additive functions, or bilinear coefficients before the isovalue comparison [G].

## Subtopics

### [Extended Marching Cubes](1630-extended-marching-cubes.md)
Enhances standard MC by preserving sharp geometric features. It detects sharp angles between surface normals at edge intersections and uses Quadratic Error Functions (QEFs) to place new vertices at feature locations, forming triangle fans. Choose this when sharp edges/corners must be preserved without smoothing.

### [Additive Metaball Modification for Marching Cubes](16595-additive-metaball-modification-for-marching-cubes.md)
Enables dynamic, local terrain editing (digging/placing) by superimposing user-defined metaball density functions onto a base noise field. It avoids global artifacts by not altering the base noise sequence. Choose this for interactive voxel-based editing where the base terrain must remain stable.

### [Enhanced Marching Cubes](22926-enhanced-marching-cubes.md)
Modifies the lookup logic to resolve topological ambiguities and cover large holes by replacing linear edge interpolation with midpoint selection and applying 20 new rules based on bilinear interpolation conditions. Choose this when standard MC produces holes or incorrect topology in curved surfaces.

## Background
The concept of modifying field functions to improve surface extraction quality emerged as standard linear interpolation in Marching Cubes was found to smooth out sharp features and fail on ambiguous topological cases [G]. Extended Marching Cubes introduced QEF-based feature preservation to address the smoothing issue [Extended Marching Cubes](1630-extended-marching-cubes.md). Additive Metaball methods were developed to support interactive editing in voxel games without regenerating global noise [Additive Metaball Modification for Marching Cubes](16595-additive-metaball-modification-for-marching-cubes.md). Enhanced Marching Cubes addressed the ambiguity problem by introducing bilinear interpolation assumptions on cube faces to determine connectivity, expanding the rule set from 15 to 35 [Enhanced Marching Cubes](22926-enhanced-marching-cubes.md).

## Sources
