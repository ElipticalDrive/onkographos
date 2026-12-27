# hyper-splat-engine

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Lightweight TypeScript library for CPU-side 3D Gaussian Splatting math, depth sorting, LRU VRAM paging, and a starter WGSL billboard shader.

## Exported API

- `SplatScene` — Holds `SplatVertex` records, owns a `VRAMVirtualizer` and `ScratchMemoryPool`, and runs back-to-front depth sorting in `prepareFrame(camera)`.
- `ScratchMemoryPool` — Reusable typed-array pool (`depths`, `indices`, `tempKeys`, `tempIndices`) with 1.5x geometric growth via `ensureCapacity()`.
- `VRAMVirtualizer` — Tracks resident and reserved chunk bytes under a configurable VRAM budget with LRU eviction planning (`registerChunk`, `touchChunk`, `planEviction`, `reserveMemory`, `commitReservation`, `rollbackReservation`, `markResident`, `markEvicted`, `getAllocatedBytes`, `getReservedBytes`, `getMaxVramBytes`).
- `compute3DCovariance(scale, rotation)` — Builds the symmetric 3x3 3D Gaussian covariance (6 floats) from scale and unit quaternion `(x, y, z, w)`.
- `project2DCovariance(cov3D, viewPos, focalX, focalY)` — Projects 3D covariance into 2D screen space `[xx, xy, yy]` with a `0.3` low-pass anti-aliasing term and guards for non-finite or behind-camera inputs.
- `sortSplatsByDepth(depths, indices, ascending?, scratchKeys?, scratchIndices?)` — 2-pass 16-bit radix sort over non-negative IEEE 754 depths (`NaN` / `-Infinity` / negatives clamped to `0`, `+Infinity` clamped to `1e9`).
- `SPLAT_RENDER_WGSL` — WGSL vertex/fragment shader string (`vs_main`, `fs_main`) for instanced billboard splat expansion and radial Gaussian alpha decay.
- Types: `SplatVertex`, `EngineConfig`, `SplatChunkDescriptor`, `CameraUniforms`.

## Usage

```typescript
import {
  SplatScene,
  VRAMVirtualizer,
  compute3DCovariance,
  project2DCovariance,
  sortSplatsByDepth,
  SPLAT_RENDER_WGSL,
} from 'hyper-splat-engine';

const cov3D = compute3DCovariance([1, 1, 1], [0, 0, 0, 1]);
const cov2D = project2DCovariance(cov3D, [0, 0, 5], 800, 800);

const virtualizer = new VRAMVirtualizer(512 * 1024 * 1024);
const scene = new SplatScene({ maxVramBytes: 256 * 1024 * 1024 });
scene.addSplats([
  { position: [0, 0, 5], scale: [1, 1, 1], rotation: [0, 0, 0, 1], color: [1, 0, 0, 1] },
]);
```

## Development

```bash
npm ci --ignore-scripts
npm run build
npm test
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
