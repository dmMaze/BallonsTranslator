# Qwen-Image 2.1 Turbo inpaint

Koharu's cleanup model, ported: lettering is redrawn by Qwen-Image 2.1 Turbo
window by window, and the redraw is registered, tone-matched, and feathered
before it reaches the page, so a fill has neither a colour cast nor an offset.

## Ownership

| Concern | Owner |
| --- | --- |
| Window plan, mask, paste, registration, tone match | [`inpaint_qwen_image.py`](../../ballontranslator/modules/inpaint/inpaint_qwen_image.py) |
| stable-diffusion.cpp's C API, model lifecycle, cancellation | [`sd_cpp.py`](../../ballontranslator/modules/inpaint/sd_cpp.py) |
| Runtime and weight install | [`setup_qwen_inpaint.py`](../../scripts/setup_qwen_inpaint.py) |
| Drawing and pipeline scheduling | [`module_manager.py`](../../ballontranslator/ui/module_manager.py), [Draw panel](../ui/draw_panel.md) |

The pipeline passes a page, its mask and the text blocks; the draw panel passes
the brushed mask, or the drawn rectangle. Both reach the same `_inpaint`, which
plans windows from the text blocks, or from the mask's components when the
brush has no blocks.

## What a run repairs

| Where | What is repaired |
| --- | --- |
| Draw panel, brush | the painted mask, through its own window |
| Draw panel, rectangle tool | the whole drawn rectangle; the panel enlarges the crop for context and fills the rectangle as the area, so no lettering mask is needed |
| Pipeline, **Repair Area** = `text box` | each text block's own box, along its polygon when the detector reports one |
| Pipeline, **Repair Area** = `mask` | only the letters inside each block |

`InpainterBase.repair_area` carries this: `'mask'` (default) means a rectangle
narrows the work to masked pixels, `'box'` means the rectangle *is* the work.
`QwenImageTurboInpainter` declares `'box'`, so the rectangle tool calls the
enlarged-rectangle path in [`drawingpanel.py`](../../ballontranslator/ui/drawingpanel.py)
and the pipeline still runs when a page has blocks but no lettering mask.

A block's polygon is the convex hull of its `lines`: a rotated block from
`koharu-layout-highres` is repaired along its slant instead of through the
empty corners of its bounding rectangle, and a block the detector switched to
rectangular boxes takes its rectangle.

Repaired areas are composited the same way in every case — registered against
the seam, tone-matched to the artwork outside the area, and blended through a
feathered edge — so a box edge does not cut into the page.

## How a page is cleaned

1. Each lettering's window is its rect grown by 256 px of context, clamped to
   the page. Windows that overlap merge while the result stays under a
   megapixel, so each lettering is redrawn exactly once.
2. The window is drawn at `sqrt(width × height)` capped by **Max Resolution**,
   with the **Prompt**. Only the window image conditions the model; the mask
   decides where its answer is kept.
3. The answer is scaled back to the window and colour-matched to it, keeping
   the artwork away from the mask as the reference and spreading the remaining
   local difference across the mask.
4. Inside the mask the redraw is shifted by up to 4 px to where the seam
   measures it belongs — and not at all when moving it gains under 10% — then
   blended through a mask feathered by 1.5 px.

Pixels outside the mask change by the feather only, a pixel or two at the
contour.

## Using it

Pick **qwen-image-2-1-turbo** in the draw panel's inpainter (修复工具) or in the
run pipeline's inpainter, then:

- brush over lettering and press **Inpaint** — the painted mask is redrawn;
- drag a rectangle with the rectangle tool and press **Inpaint** (or leave
  **Auto** on) — the rectangle is redrawn whole, no mask needed;
- run the pipeline — each detected text block is redrawn along its box.

The model runs on stable-diffusion.cpp, so it needs no PyTorch and is not
affected by a Torch-based inpainter's install state.

## Runtime and weights

| Path | Contents |
| --- | --- |
| `data/models/sdcpp` | `stable-diffusion.dll` and `cuda/` with the DLLs it links |
| `data/models/qwen-image-2.1-turbo` | denoiser, VAE, Qwen3-VL text encoder, vision projector |

`python scripts/setup_qwen_inpaint.py` installs the runtime, linking it from a
Koharu install (`--koharu-root`) when there is one. The four weights download
through the usual module file list on selection; their URLs pin the revisions
Koharu ships. Both directories are module parameters, so an install elsewhere
needs no download.

The model runs on stable-diffusion.cpp's ggml backends, not PyTorch: **Device**
`auto` takes the first accelerator that build lists (`CUDA0`, `CPU`). Weights
are read in when a generation first needs them, as far as free memory holds;
the denoiser's linear layers run in INT8, as Koharu loads them.

## Verification

`tests/test_qwen_image_inpaint.py` covers the window plan, the mask a paste is
bounded by, seam registration, feathering, tone matching, and module metadata,
with no model loaded. A page needs the runtime: run the module's inpaint on one
and compare the seam energy against the original and the mean colour under the
mask against the artwork, which is what "no offset, no colour cast" means here.
