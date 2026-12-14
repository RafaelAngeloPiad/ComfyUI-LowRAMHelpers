# ComfyUI-LowRAMHelpers

Two nodes that keep big video workflows from running out of **system RAM**: Wan 2.2 High + Low
GGUF models, interpolation, then a model upscale, on a machine with around 12 GB of RAM.

## Install
- **ComfyUI Manager**: *Install via Git URL* → `https://github.com/RafaelAngeloPiad/ComfyUI-LowRAMHelpers`
- **or manually**:
  ```
  cd ComfyUI/custom_nodes
  git clone https://github.com/RafaelAngeloPiad/ComfyUI-LowRAMHelpers
  ```

Restart ComfyUI. No extra requirements.

## Nodes (category: Low RAM)
| Node | What it does |
|---|---|
| **Free model (delete from memory)** | Passes `anything` through (a latent, an image...), then deletes `model` and/or `clip` (text encoder) from VRAM **and** RAM. Put it right after the last node that uses them. Both inputs are optional. |
| **Upscale with model (chunked, low RAM)** | Upscale model + resize to `scale_by` (the final size, e.g. 1.5 = 1.5x the input, whatever the model's own scale), `frames_per_chunk` frames at a time. |

## Why
**Two big models.** When ComfyUI loads a second model it moves the first one off the GPU into system
RAM. With Wan 2.2 the High and Low GGUF models are 9.4 GB each at Q4, so RAM ends up holding the
first one while the second loads, and a 12 GB machine crashes right after the High sampler.
**Free model** deletes the High model instead of moving it, so it never lands in RAM.
A text encoder run on the CPU (umt5-xxl: about 6.4 GB) also stays in RAM for the whole run; connect it to
`clip` and it goes too.

**Free model needs ComfyUI started with `--cache-none`.** Then every run reloads every model, so
nothing ever reuses the deleted one. Without `--cache-none` the node only does a normal unload
(safe, but no RAM saved), because the cache would hand the deleted model to the next run.

**Upscaling a video.** The core *Upscale Image (using Model)* node builds every frame at the model's
full size (4x) before you can shrink it: about 7 GB for 110 frames at 432x768, plus a second copy.
The chunked node upscales and resizes 8 frames at a time, so only the final-size video is held.

## Wiring (Wan 2.2 High + Low)
1. High sampler output → **Free model** `anything`; the High model (the one the sampler used) → `model`;
   the text encoder (*Load CLIP*) → `clip`.
   **Free model** `output` → the Low sampler's latent input.
2. Last Low sampler output → a second **Free model** (`model` = the Low model) → *VAE Decode*. The decode then has the whole GPU.
3. *Load Upscale Model* + your frames → **Upscale with model (chunked)** → *Video Combine*.
   It replaces *Upscale Image (using Model)* + *Upscale Image By*.

## Don't unload between two samplers that share a model
A "clean VRAM" / *unload all models* node between two samplers that use the **same** model moves
that model into RAM and straight back. On a low-RAM machine that alone can crash it: bypass such nodes.

## License
MIT
