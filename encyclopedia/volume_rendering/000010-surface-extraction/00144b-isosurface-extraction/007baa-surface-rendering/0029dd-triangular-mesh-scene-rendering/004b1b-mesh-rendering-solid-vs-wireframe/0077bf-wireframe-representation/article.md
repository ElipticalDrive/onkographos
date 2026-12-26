# Wireframe Representation
Also called: Wireframe

## Overview
Wireframe representation renders a dataset by extracting its surface mesh and displaying only the cell boundaries as lines, omitting solid face fill [S1, S2]. It is distinguished from [Surface With Edges](12916-surface-with-edges.md) by rendering cell boundaries only, without the solid surface geometry [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: A dataset containing cell topology and optional scalar/vector arrays [S1, S2].
- Output: A wireframe visualization consisting of line primitives representing the boundaries of the extracted surface cells [S1, S2].

**Data Structures:**
Not given in the sources.

**Steps:**
1. **Extract Surface Mesh:** Extract the surface mesh from the dataset [S1, S2].
2. **Identify Cell Boundaries:** Determine the edges that form the perimeter of the extracted surface cells [S1, S2].
3. **Render Edges:** Draw these boundaries as a wireframe of cell boundaries only [S1, S2].
4. **Coloring (Optional):** Apply coloring to the wireframe [S1, S2]. The user can either set a single solid color, as with [Outline](12915-outline.md), or select a data array to use for scalar coloring (pseudocoloring) [S1, S2].

**Parameters:**
- **Color Mode:** Single solid color or scalar array [S1, S2].
- **Scalar Array:** The name of the data array to use for pseudocoloring [S1, S2].

**Edge Cases and Pitfalls:**
- **Translucency:** The sources advise leaving opacities less than 1.0 to the very end of the visualization setup to avoid translucent geometries during exploration [S1, S2].
- **Feature Edges:** A subset called "Feature Edges" exists, which renders only prominent edges on the surface, such as edges between cells that form a sharp angle or edges with only one adjacent cell [S1, S2]. This is distinct from the full wireframe representation, which renders all cell boundaries [S1, S2].

## Operating characteristics
Not given in the sources.

## Background
The wireframe representation is documented in the ParaView user guide [S1, S2]. It is used during visualization setup to avoid translucent geometries during exploration [S1, S2].

## Sources
[S1] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
