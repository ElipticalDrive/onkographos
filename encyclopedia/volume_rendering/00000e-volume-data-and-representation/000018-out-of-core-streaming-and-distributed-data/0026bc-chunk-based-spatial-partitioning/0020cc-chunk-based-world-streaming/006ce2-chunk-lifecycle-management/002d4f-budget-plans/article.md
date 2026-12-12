# Budget Plans

Also called: chunk budget policies

## Overview
Budget Plans replace the single, crosshair-focused octree loading policy with configurable presets for exploration, whole-volume visualization, and frame-rate stability [S1, unofficial]. This system allows mid-session switching of loading strategies without undoing explicit detail limits or kernel widths, solving the problem of rigid streaming behavior that is suboptimal for non-exploration use cases [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A `BudgetPlan` configuration object or preset name alongside current scene state (`minLevel`, `halo`, `radius`) [S1, unofficial].
- Output: A resolved loading policy dictating chunk selection priority and detail levels [S1, unofficial].

**Data Structures:**
- `BudgetPlan`: Contains fields for `preset` (enum: 'focus', 'uniform', 'interactive'), `radius` (number or 'volume'), `minLevel` (integer), `halo` (integer), and optional `gridDims` (array of integers) [S1, unofficial].
- Precedence for resolution (lowest to highest): focus baseline, named preset, explicit plan object, individual options [S1, unofficial].

**Steps:**
1. **Resolve Preset:** Determine the base policy from the input; if a named preset is provided, it overrides the focus baseline [S1, unofficial].
2. **Apply Radius:** If `radius` is set to 'volume', enable a uniform detail shrink pass that only affects chunks beyond the radius, allowing the budget to converge on the finest uniform level that fits [S1, unofficial].
3. **Enforce State Constraints:** Retrieve `minLevel` and `halo` from the current scene state to ensure switching plans does not undo a previously set `setMaxDetail` or undercut a wider kernel already streamed [S1, unofficial].
4. **Fold Load Options:** Re-evaluate load options based on the resolved plan so that app-pinned knobs take precedence over the preset [S1, unofficial].
5. **Handle Exact Lattice (Optional):** If `gridDims` is specified, replace the octree-based brick sizing with an exact lattice [S1, unofficial]. Set `gridDims[a]` bricks per axis, all drawn from `minLevel` [S1, unofficial]. Update the plan's `gridDims` and `stride` so `chunkAtVoxel` can index it correctly [S1, unofficial]. For each axis, if a brick would exceed `deviceLimit`, grow the axis count and clamp the oversize texture via `emitBrick` to prevent sampling squash [S1, unofficial]. Return the built plan's actual `gridDims` to the caller [S1, unofficial].

**Parameters:**
- `preset`: Accepts 'focus', 'uniform', or 'interactive' [S1, unofficial].
- `radius`: Acts as a threshold for the detail shrink pass; `radius: 'volume'` triggers the uniform shrink pass [S1, unofficial].
- `minLevel`: Minimum LOD level [S1, unofficial].
- `halo`: Halo size [S1, unofficial].
- `targetFrameMs`: Resolved and readable but currently inert [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Chunk 0 Eviction:** In WebGL2, if chunk 0 is evicted, `volumeTexture` and `volumeGradientTexture` become null, causing `draw()` to early-return and blank the volume because these textures are best-effort aliases of chunk 0 [S1, unofficial]. WebGPU handles this by branching on chunked volume status and falling back to `vol.pickSampler` (mm-space, backed by coarse floor) [S1, unofficial].
- **Unreachable Block Counts:** With scalar `cellEdge` sizing, block counts stepped irregularly (e.g., 2, 8, 12, 16, 27, 4 on `hoa_heart` L5), making counts like 4 or 9 unreachable, while `maxBricks` only coarsened by raising the level floor, conflicting with level control [S1, unofficial].

## Subtopics

### Exact Lattice Grid
Replaces octree-based brick sizing with an exact lattice defined by `gridDims`, allowing specific block counts that were previously unreachable due to scalar `cellEdge` sizing [S1, unofficial]. It sets itself apart by enabling precise control over block counts (e.g., 4, 9, 16) and handling axis growth when bricks exceed `deviceLimit` [S1, unofficial]. Choose it when exact block counts are required for UI controls or specific visualization needs [S1, unofficial].

### [Block Loading Badges](6011-block-loading-badges.md)
Block loading badges track the status of GPU upload queues for volume chunks, providing a visual or logical indicator of streaming progress. Unlike traditional progress bars that measure completion against a static plan total, this method keys on the movement of the resident count, ensuring the indicator reflects actual data residency changes rather than requested work. It solves the problem of misleading progress feedback in dynamic streaming scenarios where absent or empty bricks are skipped and eviction occurs.

### [Capacity Handling](14405-capacity-handling.md)
Capacity Handling is the procedure that determines the retention quota $K_b$ for each block based on diagonal scores $D_i$, smoothed to reduce disparity. It converts continuous block quotas from Equation (5) into integer budgets $K_b$ that sum exactly to $K$ while respecting block capacities $n_b$. It sets itself apart from simple rounding or stochastic sampling by using a multi-pass largest-remainder algorithm that explicitly handles capacity clipping.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Measured Performance:** Not given in the sources. [S1, unofficial]
- **Scaling:** Not given in the sources. [S1, unofficial]
- **Strengths:** Allows mid-session switching of loading policies; prevents undoing explicit detail limits; supports exact lattice configurations for precise block counts [S1, unofficial].
- **Limitations:** `targetFrameMs` is currently inert; WebGL2 has a pitfall where evicting chunk 0 can blank the volume; previous octree-based sizing led to unreachable block counts [S1, unofficial].
- **When to Use:** Use 'focus' for exploration, 'uniform' for whole-volume figures, and 'interactive' for frame-rate holding [S1, unofficial]. Use Exact Lattice Grid when specific block counts are required [S1, unofficial].
- **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
Originated in the niivue project, specifically in the `budgetPlans.ts` module, as part of a series of fixes for streamed multi-LOD rendering, LOD compensation, and budget plans [S1, unofficial]. The design doc is located at `docs/budget-plans.md`, with remaining streaming work tracked in `docs/streaming-todos.md` [S1, unofficial]. The motivation was to replace the single, crosshair-focused octree policy with presets for different use cases, improving the user experience for non-exploration scenarios [S1, unofficial].

## Sources
[S1] feat(niivue): streamed multi-LOD rendering fixes, LOD compensation, budget plans, and block inspection, https://github.com/niivue/mono/pull/138, fetched 2026-10-27 (unofficial)
