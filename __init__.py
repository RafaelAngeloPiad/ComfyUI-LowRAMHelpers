"""ComfyUI-LowRAMHelpers: run big two-model workflows (e.g. Wan 2.2 High + Low GGUF) on machines with
little system RAM.

Free model: once a sampler is done with a model (and/or the text encoder), deletes its weights outright.
  ComfyUI normally moves an unloaded model from the GPU back into system RAM (a 9.4 GB copy for a
  Wan 2.2 Q4 GGUF), so loading the Low model while the High one still sits in RAM can run out of RAM.
  Only deletes when ComfyUI runs with --cache-none: then every run reloads every model, so nothing
  ever reuses the deleted one. Without --cache-none it only does a normal unload.

Upscale with model (chunked): model upscale + resize to the final ratio a few frames at a time, so RAM
  only ever holds the final-size video, never all frames at the model's 4x size.
"""
import gc
import logging

import torch

import comfy.model_management as mm
import comfy.utils
from comfy.cli_args import args


class AnyType(str):
    def __ne__(self, other):
        return False


ANY = AnyType('*')


def _free_cuda():
    gc.collect()
    mm.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class RafFreeModel:
    CATEGORY = 'Low RAM'
    FUNCTION = 'run'
    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ('output',)
    DESCRIPTION = ('Passes "anything" through, then deletes the connected model and/or text encoder (CLIP) '
                   'from VRAM and RAM (needs --cache-none).')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'anything': (ANY, {})},
                'optional': {'model': ('MODEL', {}), 'clip': ('CLIP', {})}}

    def run(self, anything, model=None, clip=None):
        patchers = [p for p in (model, getattr(clip, 'patcher', None)) if p is not None]
        if not patchers:
            return (anything,)
        if not getattr(args, 'cache_none', False):
            logging.info('[Free model] no --cache-none: doing a normal unload instead of deleting')
            mm.unload_all_models()
            _free_cuda()
            return (anything,)

        freed = 0
        for patcher in patchers:
            module = patcher.model
            # forget it in ComfyUI's loaded list WITHOUT model_unload (that would copy it into RAM)
            for i in range(len(mm.current_loaded_models) - 1, -1, -1):
                lm = mm.current_loaded_models[i]
                p = lm.model
                if p is not None and getattr(p, 'model', None) is module:
                    if lm.model_finalizer is not None:
                        lm.model_finalizer.detach()
                        lm.model_finalizer = None
                    mm.current_loaded_models.pop(i)
            # drop the weights themselves (GPU and RAM); every clone shares this module
            for m in module.modules():
                for store in (m._parameters, m._buffers):
                    for k, t in list(store.items()):
                        if t is not None:
                            try:
                                freed += t.nelement() * t.element_size()
                            except Exception:
                                pass
                            store[k] = None
            for attr in ('backup', 'object_patches_backup'):
                d = getattr(patcher, attr, None)
                if isinstance(d, dict):
                    d.clear()
        _free_cuda()
        logging.info(f'[Free model] deleted {freed / 1024 ** 3:.1f} GB of weights')
        return (anything,)


class RafUpscaleWithModelChunked:
    CATEGORY = 'Low RAM'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE',)
    DESCRIPTION = 'Upscale model + resize to the final ratio, a few frames at a time (low RAM).'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'upscale_model': ('UPSCALE_MODEL', {}),
            'images': ('IMAGE', {}),
            'scale_by': ('FLOAT', {'default': 1.5, 'min': 0.1, 'max': 8.0, 'step': 0.05,
                                   'tooltip': 'final size vs the input (1.5 = 1.5x), whatever the model scale'}),
            'frames_per_chunk': ('INT', {'default': 8, 'min': 1, 'max': 256}),
            'resize_method': (['area', 'bicubic', 'bilinear', 'lanczos', 'nearest-exact'], {'default': 'area'}),
        }}

    def run(self, upscale_model, images, scale_by, frames_per_chunk, resize_method):
        n, h, w, c = images.shape
        images = images[..., :3]
        out_w = max(2, int(round(w * scale_by / 2)) * 2)  # even sizes for h264
        out_h = max(2, int(round(h * scale_by / 2)) * 2)
        device = upscale_model.patcher.load_device
        mem = (512 * 512 * 3) * 4 * max(upscale_model.scale, 1.0) * 384.0
        mm.load_models_gpu([upscale_model.patcher], memory_required=mem, force_full_load=True)

        result = torch.empty((n, out_h, out_w, 3), dtype=torch.float32, device='cpu')
        pbar = comfy.utils.ProgressBar(n)
        tile = 512
        for start in range(0, n, frames_per_chunk):
            chunk = images[start:start + frames_per_chunk].movedim(-1, -3).to(device)
            while True:
                try:
                    s = comfy.utils.tiled_scale(chunk, lambda a: upscale_model(a.float()), tile_x=tile, tile_y=tile,
                                                overlap=32, upscale_amount=upscale_model.scale, output_device=device)
                    break
                except Exception as e:
                    if hasattr(mm, 'raise_non_oom'):
                        mm.raise_non_oom(e)
                    elif not isinstance(e, mm.OOM_EXCEPTION):
                        raise
                    tile //= 2
                    if tile < 128:
                        raise
            s = comfy.utils.common_upscale(s.clamp(0, 1), out_w, out_h, resize_method, 'disabled')
            result[start:start + s.shape[0]] = s.movedim(-3, -1).float().cpu()
            del s, chunk
            pbar.update(min(frames_per_chunk, n - start))
        return (result,)


NODE_CLASS_MAPPINGS = {
    'RafFreeModel': RafFreeModel,
    'RafUpscaleWithModelChunked': RafUpscaleWithModelChunked,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'RafFreeModel': 'Free model (delete from memory)',
    'RafUpscaleWithModelChunked': 'Upscale with model (chunked, low RAM)',
}
