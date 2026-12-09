# Task 2: Image Generation with Pre-trained Models

Text-to-image generation pipeline built with **Hugging Face `diffusers`** and pre-trained **Stable Diffusion (`segmind/tiny-sd`)**, demonstrating prompt/negative-prompt engineering, scheduler selection, **varying aspect ratios** (`1:1`, `16:9`, `9:16`), and **Classifier-Free Guidance (CFG)** comparisons.

## Folder Structure

```text
Task 2/
├── src/
│   ├── __init__.py
│   ├── pipeline_utils.py              # Cache-first StableDiffusionPipeline loader, aspect ratios & grid builder
│   ├── generate_images.py             # CLI generator (prompt, negative prompt, aspect ratio, scheduler, CFG, seed)
│   └── showcase.py                    # Generates showcase gallery, aspect-ratio sheet, and CFG comparison
├── tests/
│   └── test_task2.py                  # Unit tests for dimensions, schedulers, and grid assembly
├── outputs/
│   ├── showcase_grid.png              # 2x2 gallery across 4 distinct prompts
│   ├── aspect_ratio_comparison.png    # 1:1 (512x512), 16:9 (640x360), 9:16 (360x640) comparison
│   ├── guidance_scale_comparison.png  # CFG guidance_scale sweep (3.0 vs 7.5 vs 12.0)
│   └── generation_metadata.json       # Prompts, dimensions, seeds, and run timings
├── Task_2_Image_Generation.ipynb      # Interactive notebook workflow
├── requirements.txt
└── README.md
```

## Key Features Implemented

1. **Pre-trained Diffusion Pipeline (`src/pipeline_utils.py`)**:
   - Uses `StableDiffusionPipeline` (`segmind/tiny-sd` by default, `323.4M` UNet parameters; configurable to any Hugging Face Stable Diffusion checkpoint via `--model`).
   - Supports **cache-first loading** (`local_files_only=True` with automatic Hub fallback) and automatic GPU `float16` / CPU `float32` precision with attention slicing.
   - Supports three diffusion schedulers: `dpm++` (`DPMSolverMultistepScheduler`), `euler` (`EulerDiscreteScheduler`), and `ddim` (`DDIMScheduler`).

2. **Varying Aspect Ratios (`1:1`, `16:9`, `9:16`, `4:3`, `3:4`)**:
   - Inspired by the E-DALL-E aspect-ratio exploration, `resolve_dimensions()` maps standard aspect ratios (or custom dimensions validated as multiples of 8 for the 8× VAE latent space) into `512×512`, `640×360`, `360×640`, `512×384`, and `384×512`.

3. **Classifier-Free Guidance (CFG) & Negative Prompts**:
   - Demonstrates how `guidance_scale` (`3.0` vs. `7.5` vs. `12.0`) and `negative_prompt` steer composition, saturation, and prompt adherence.

## Generated Outputs

- **Showcase Gallery (`outputs/showcase_grid.png`)**:
  ![Showcase Grid](outputs/showcase_grid.png)
- **Aspect Ratio Comparison (`outputs/aspect_ratio_comparison.png`)**:
  ![Aspect Ratio Comparison](outputs/aspect_ratio_comparison.png)
- **CFG Guidance Scale Comparison (`outputs/guidance_scale_comparison.png`)**:
  ![Guidance Scale Comparison](outputs/guidance_scale_comparison.png)

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r "Task 2/requirements.txt"
   ```

2. **Generate an image from a custom prompt:**
   ```bash
   python "Task 2/src/generate_images.py" \
     --prompt "A futuristic brass observatory perched on a misty mountain peak at sunset" \
     --aspect-ratio 16:9 \
     --scheduler dpm++ \
     --steps 15 \
     --guidance-scale 7.5 \
     --seed 42 \
     --name custom_observatory
   ```

3. **Regenerate the full showcase gallery and comparisons:**
   ```bash
   python "Task 2/src/showcase.py" --steps 15
   ```

4. **Run unit tests:**
   ```bash
   python -m unittest discover -s "Task 2/tests" -v
   ```
