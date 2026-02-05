# Enhanced LowLight-NeRF with Full Pipeline

This is an enhanced implementation of LowLight-NeRF that integrates:
1. **IAT (Illumination-Adaptive Transformer)** - Pre-processing for light normalization
2. **LowLight-NeRF Core** - Novel view synthesis with ALS + LAE + Contrast-Aware Loss
3. **Retinexformer** - Post-processing for final enhancement

## Pipeline Architecture

```
Input Low-Light Images
    ↓
[IAT Pre-processing] → Light-normalized images
    ↓
LowLight-NeRF Core (ALS + LAE + CA Loss) → Rendered Novel View
    ↓
[Retinexformer Post-processing] → Final Enhanced Output
```

## Paper References

1. **LowLight-NeRF**: "Aleth-NeRF: Illumination Adaptive NeRF with Concealing Field Assumption"
2. **IAT**: "You Only Need 90K Parameters to Adapt Light" (BMVC 2022)
3. **Retinexformer**: "One-stage Retinex-based Transformer for Low-light Image Enhancement" (ICCV 2023)

## Setup

### 1. Environment Setup

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r Requirements.txt
```

### 2. Dataset Preparation

Download the LOM dataset and organize it as follows:

```
data/
└── LOM_full/
    ├── chair/
    │   ├── high/           # Normal-light images
    │   ├── low/            # Low-light images
    │   ├── transforms_train.json
    │   └── transforms_test.json
    ├── sofa/
    ├── buu/
    ├── bike/
    └── shrub/
```

### 3. (Optional) Download Pre-trained Models

For best results, download pre-trained IAT and Retinexformer models:

```bash
mkdir -p pretrained
cd pretrained

# IAT model (if available)
# wget <IAT_MODEL_URL> -O iat_lol.pth

# Retinexformer model (if available)
# wget <RETINEXFORMER_MODEL_URL> -O retinexformer_lol.pth
```

**Note**: The pipeline works with randomly initialized models, but pre-trained weights will give better results.

### 4. Configure Paths

Edit `config.py` to set your paths:

```python
self.dataset_root = "./data/LOM_full"  # Path to your dataset
self.output_root = "./outputs"         # Where to save results
self.pretrained_root = "./pretrained"  # Pre-trained models

# Pipeline control
self.use_iat = True              # Enable IAT pre-processing
self.use_retinexformer = True    # Enable Retinexformer post-processing
```

## Usage

### Basic Training (Full Pipeline)

```bash
python train.py
```

This will:
1. Apply IAT pre-processing to normalize illumination
2. Train LowLight-NeRF for 40,000 iterations
3. Apply Retinexformer post-processing to rendered outputs
4. Evaluate on test set with PSNR/SSIM/LPIPS metrics

### Pipeline Modes

You can control which components are active by editing `config.py`:

```python
# Full pipeline (default)
self.use_iat = True
self.use_retinexformer = True

# NeRF only (no pre/post processing)
self.use_iat = False
self.use_retinexformer = False

# IAT + NeRF (no post-processing)
self.use_iat = True
self.use_retinexformer = False

# NeRF + Retinexformer (no pre-processing)
self.use_iat = False
self.use_retinexformer = True
```

### Changing Scenes

Edit `SCENE_NAME` in `train.py`:

```python
SCENE_NAME = "sofa"  # Options: chair, sofa, buu, bike, shrub
```

### Adjusting Hyperparameters

Modify `config.py`:

```python
class Config:
    # Training
    iters = 40000              # Total iterations
    rays_per_batch = 4096      # Batch size
    lr_max = 5e-4              # Max learning rate
    
    # LowLight-NeRF Core
    k_ambient = 0.03           # Ambient light coefficient
    beta = 0.5                 # Low-light threshold
    mu = 0.5                   # Enhancement factor
    
    # Loss weights
    lambda_1 = 1e-3            # Degree loss
    lambda_2 = 1e-3            # Contrast loss
    lambda_3 = 1e-8            # Color constancy
    lambda_4 = 1e-3            # Contrast-aware loss
    
    # Retinexformer settings
    retinex_patch_size = 256   # Patch size for large images
    retinex_overlap = 32       # Overlap to avoid seams
```

## Project Structure

```
.
├── train.py                    # Main training script with full pipeline
├── config.py                   # Configuration with pipeline settings
├── models.py                   # NeRF architecture with concealing fields
├── rendering.py                # Volume rendering functions
├── losses.py                   # All 5 loss components (Eq. 12-17)
├── Data_loader.py              # Dataset loading with IAT preprocessing
├── utils.py                    # LowLight-NeRF modules (ALS, LAE)
├── Metrics.py                  # Evaluation metrics (PSNR, SSIM, LPIPS)
│
├── iat_module.py               # IAT pre-processing implementation
├── retinexformer_module.py     # Retinexformer post-processing
│
├── Requirements.txt            # Dependencies
└── README.MD                   # This file
```

## Outputs

Training generates outputs in `outputs/<scene_name>/`:

```
outputs/chair/
├── checkpoints/
│   ├── ckpt_005000.pt         # Model checkpoints
│   ├── ckpt_010000.pt
│   └── ...
├── previews/
│   ├── iter_002000.png        # Rendered predictions
│   ├── comparison_002000.png  # [Low | Pred | GT]
│   └── test_XX_comparison.png # Test set comparisons
├── pipeline_outputs/           # Intermediate pipeline outputs
└── test_results.json           # Final metrics
```

## Expected Results

### With Full Pipeline (IAT + NeRF + Retinexformer)

For the "chair" scene, expected improvements:
- **PSNR**: ~24-26 dB (vs ~23.77 baseline)
- **SSIM**: ~0.85-0.88 (vs ~0.839 baseline)
- **LPIPS**: ~0.40-0.45 (vs ~0.455 baseline)

### Baseline (NeRF Only)

Without IAT and Retinexformer:
- **PSNR**: ~23.77 dB
- **SSIM**: ~0.839
- **LPIPS**: ~0.455

**Note**: Results may vary based on:
- Pre-trained model availability
- Downscaling factor (4x by default)
- GPU differences
- Random initialization

## Key Features

### 1. IAT Pre-processing (90K parameters)
- Lightweight illumination normalization
- Illumination-Guided Multi-head Self-Attention
- Helps NeRF focus on geometry rather than lighting variations

### 2. LowLight-NeRF Core
- **ALS (Ambient Light Simulation)**: Physics-based ambient illumination
- **LAE (Low-light Area Enhancement)**: Adaptive brightness enhancement
- **Contrast-Aware Loss**: Preserves details in dark regions
- **Concealing Fields**: Models occlusion in low-light

### 3. Retinexformer Post-processing
- Retinex decomposition (illumination + reflectance)
- Illumination-aware attention mechanism
- Patch-based processing for memory efficiency

## Hardware Requirements

- **GPU**: Recommended (CUDA-compatible)
  - Minimum: 8GB VRAM (e.g., RTX 3070, T4)
  - Optimal: 16GB+ VRAM (e.g., RTX 4090, A100)
- **RAM**: 16GB+ recommended
- **Storage**: ~15GB for dataset + models + outputs

## Training Time

Approximate training times (40,000 iterations):

| GPU           | VRAM  | Time (Full Pipeline) | Time (NeRF Only) |
|---------------|-------|----------------------|------------------|
| RTX 3070      | 8GB   | ~10-12 hours         | ~8-10 hours      |
| RTX 4090      | 24GB  | ~5-7 hours           | ~4-6 hours       |
| T4            | 16GB  | ~15-18 hours         | ~12-15 hours     |

## Troubleshooting

### Out of Memory (OOM)

**Symptoms**: CUDA out of memory errors

**Solutions**:
```python
# In config.py
self.rays_per_batch = 2048      # Reduce from 4096
self.netchunk = 8192            # Reduce from 16384
self.retinex_patch_size = 128   # Reduce from 256

# In train.py
DOWNSCALE = 8                   # Increase from 4
```

### Slow Training

**Solutions**:
- Enable TF32: Automatic on Ampere+ GPUs
- Reduce image resolution via `DOWNSCALE`
- Disable Retinexformer post-processing during training
- Use smaller IAT model

### IAT/Retinexformer Not Loading

**Symptoms**: "Using randomly initialized..." messages

**Solutions**:
```python
# This is expected without pre-trained weights
# The models will still work, just with lower quality
# To disable:
self.use_iat = False
self.use_retinexformer = False
```

### Import Errors

```bash
pip install -r Requirements.txt --upgrade
pip install einops timm  # Additional dependencies
```

### Dataset Not Found

- Verify `dataset_root` in `config.py` points to correct path
- Ensure scene folders contain `high/`, `low/`, and `transforms_*.json`
- Check file permissions

## Testing Individual Modules

Each module can be tested independently:

```bash
# Test NeRF architecture
python models.py

# Test loss functions
python losses.py

# Test LowLight-NeRF modules
python utils.py

# Test metrics
python Metrics.py

# Test data loading
python Data_loader.py <scene_path>

# Test IAT pre-processing
python iat_module.py

# Test Retinexformer post-processing
python retinexformer_module.py
```

## Pipeline Ablation Studies

To understand each component's contribution:

1. **Baseline (NeRF only)**:
```python
cfg.use_iat = False
cfg.use_retinexformer = False
```

2. **+ IAT**:
```python
cfg.use_iat = True
cfg.use_retinexformer = False
```

3. **+ Retinexformer**:
```python
cfg.use_iat = False
cfg.use_retinexformer = True
```

4. **Full Pipeline**:
```python
cfg.use_iat = True
cfg.use_retinexformer = True
```

Compare metrics to see individual contributions.

## Advanced Usage

### Custom Pre-trained Models

If you have pre-trained IAT or Retinexformer models:

```python
# In config.py
self.iat_model_path = "./pretrained/my_iat_model.pth"
self.retinex_model_path = "./pretrained/my_retinex_model.pth"
```

### Memory-Efficient Training

For GPUs with limited memory:

```python
# config.py
self.rays_per_batch = 1024        # Very conservative
self.N_samples = 24               # Reduce coarse samples
self.N_importance = 12            # Reduce fine samples
self.retinex_patch_size = 128     # Small patches

# train.py
DOWNSCALE = 8                     # Higher downscale
```

### High-Quality Mode

For maximum quality (requires 24GB+ VRAM):

```python
# config.py
self.rays_per_batch = 8192
self.N_samples = 64
self.N_importance = 32
self.retinex_patch_size = 512

# train.py
DOWNSCALE = 2                     # Minimal downscaling
```

## Citation

If you use this code, please cite the original papers:

```bibtex
@article{cui2023aleth,
  title={Aleth-NeRF: Illumination Adaptive NeRF with Concealing Field Assumption},
  author={Cui, Ziteng and others},
  journal={arXiv preprint},
  year={2023}
}

@inproceedings{iat2022,
  title={You Only Need 90K Parameters to Adapt Light},
  author={IAT Authors},
  booktitle={BMVC},
  year={2022}
}

@inproceedings{retinexformer2023,
  title={Retinexformer: One-stage Retinex-based Transformer},
  author={Retinexformer Authors},
  booktitle={ICCV},
  year={2023}
}
```

## License

This implementation is for research purposes. Please refer to the original papers for licensing details.

## Acknowledgments

- Original LowLight-NeRF/Aleth-NeRF authors
- IAT authors for the lightweight pre-processing approach
- Retinexformer authors for the one-stage enhancement method
- NeRF community for foundational work

## Contact

For issues or questions, please create an issue on the repository.
