# PBR Channel Packer

**[Live demo →](https://pbr-channel-packer.vercel.app)**

A browser-based tool for game artists and technical artists who need to pack PBR texture channels into engine-specific layouts, verify each channel visually, and preview the result on a 3D model — without leaving the browser. Upload separate grayscale maps (AO, roughness, metallic, etc.), pick an engine preset (Unreal ORM, Unity metallic-smoothness, glTF metallic-roughness), invert channels where needed, export a PNG, and see the material update live under image-based lighting. Everything runs client-side; no backend, no uploads to a server.

![App screenshot showing texture slots, channel packing, and live 3D preview](docs/screenshot.png)

![Live PBR preview orbiting under HDRI lighting](docs/preview.gif)

## Try it

1. Open the **[live app](https://pbr-channel-packer.vercel.app)** (or run locally with `npm install && npm run dev`).
2. Choose an **engine target** at the top (Unreal, Unity, or glTF).
3. **Drop maps** into the source slots — Base Color, Normal, Metallic, Roughness, AO.
4. Inspect **per-channel grayscale previews** and tweak the packing mapping if needed.
5. **Export PNG** and watch the **live preview** update as you upload or repack.

Optional: upload a **GLB/GLTF** model instead of the default sphere.

## Tech stack

| Layer | Choice |
|-------|--------|
| UI | React 19, TypeScript (strict), Tailwind CSS v4 |
| Build | Vite 8 |
| 3D | three.js, React Three Fiber, drei (`Environment`, `OrbitControls`, GLTF loader) |
| Image processing | Canvas / `OffscreenCanvas`, `ImageData`, `createImageBitmap` |
| Deploy | Vercel (static SPA) |

## Local development

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # production build
npm run preview  # serve dist locally
```

## Notes / what I learned

- **Channel packing is really a data-layout problem.** The same physical texture can mean different things per engine (e.g. Unreal ORM vs glTF metallic-roughness). Modeling presets as explicit R/G/B/A source mappings kept the UI flexible without hard-coding every engine variant in the packer.
- **Preview needs unpacked channels.** Three.js reads metalness from R, roughness from G, and AO from R on separate maps — so a single packed ORM texture has to be split back into grayscale slices for the material, even though the export stays packed.
- **Live texture updates** are easiest with `CanvasTexture` + `putImageData` rather than reloading images from blob URLs; the preview stays in sync with packing edits with no extra network round-trips.
- **Client-only has limits** (file size, no batch processing), but for a portfolio tool the trade-off is worth it: zero infra, instant deploy, and a clear demo for hiring managers.

---

Built as a portfolio project. See [`CLAUDE.md`](CLAUDE.md) for maintainer conventions and milestone history.
