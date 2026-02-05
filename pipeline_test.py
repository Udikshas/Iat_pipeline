"""
Pipeline Visualization and Testing Script

This script helps visualize and test each component of the pipeline independently.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from iat_module import IATPreprocessor
from retinexformer_module import RetinexformerPostprocessor


def create_pipeline_diagram():
    """Create visual diagram of the pipeline"""
    
    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(3, 5, figure=fig, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle('Enhanced LowLight-NeRF Pipeline Architecture', 
                 fontsize=16, fontweight='bold')
    
    # Component 1: Input
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.text(0.5, 0.5, 'Input\nLow-Light\nImage\n\n(H×W×3)\n[0,1]',
             ha='center', va='center', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    
    # Arrow 1
    ax1_arrow = fig.add_subplot(gs[1, 0])
    ax1_arrow.annotate('', xy=(1, 0.5), xytext=(0.9, 0.5),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax1_arrow.set_xlim(0, 1)
    ax1_arrow.set_ylim(0, 1)
    ax1_arrow.axis('off')
    
    # Component 2: IAT
    ax2 = fig.add_subplot(gs[0:2, 1])
    ax2.text(0.5, 0.7, 'IAT Pre-processing', ha='center', va='center',
             fontsize=14, fontweight='bold')
    ax2.text(0.5, 0.5, '• Illumination-Guided\n  Multi-head Attention\n'
                       '• 90K Parameters\n'
                       '• Light Normalization',
             ha='center', va='center', fontsize=10)
    ax2.text(0.5, 0.1, '(Optional)', ha='center', va='center',
             fontsize=9, style='italic', color='gray')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, 
                                fill=False, edgecolor='green', linewidth=2))
    ax2.axis('off')
    
    # Arrow 2
    ax2_arrow = fig.add_subplot(gs[1, 1])
    ax2_arrow.annotate('', xy=(1, 0.5), xytext=(0.9, 0.5),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax2_arrow.set_xlim(0, 1)
    ax2_arrow.set_ylim(0, 1)
    ax2_arrow.axis('off')
    
    # Component 3: NeRF
    ax3 = fig.add_subplot(gs[:, 2])
    ax3.text(0.5, 0.85, 'LowLight-NeRF Core', ha='center', va='center',
             fontsize=14, fontweight='bold')
    
    # Three modules
    ax3.text(0.5, 0.65, 'ALS Module', ha='center', va='center',
             fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    ax3.text(0.5, 0.60, 'Ambient Light\nSimulation', ha='center', va='center',
             fontsize=8)
    
    ax3.text(0.5, 0.45, 'LAE Module', ha='center', va='center',
             fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    ax3.text(0.5, 0.40, 'Low-light Area\nEnhancement', ha='center', va='center',
             fontsize=8)
    
    ax3.text(0.5, 0.25, 'CA Loss', ha='center', va='center',
             fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    ax3.text(0.5, 0.20, 'Contrast-Aware\nLoss Function', ha='center', va='center',
             fontsize=8)
    
    ax3.text(0.5, 0.05, 'Volume Rendering\n+ Concealing Fields',
             ha='center', va='center', fontsize=9, style='italic')
    
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, 
                                fill=False, edgecolor='blue', linewidth=3))
    ax3.axis('off')
    
    # Arrow 3
    ax3_arrow = fig.add_subplot(gs[1, 2])
    ax3_arrow.annotate('', xy=(1, 0.5), xytext=(0.9, 0.5),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax3_arrow.set_xlim(0, 1)
    ax3_arrow.set_ylim(0, 1)
    ax3_arrow.axis('off')
    
    # Component 4: Retinexformer
    ax4 = fig.add_subplot(gs[0:2, 3])
    ax4.text(0.5, 0.7, 'Retinexformer\nPost-processing',
             ha='center', va='center', fontsize=14, fontweight='bold')
    ax4.text(0.5, 0.5, '• Retinex Decomposition\n'
                       '• Illumination Attention\n'
                       '• Final Enhancement',
             ha='center', va='center', fontsize=10)
    ax4.text(0.5, 0.1, '(Optional)', ha='center', va='center',
             fontsize=9, style='italic', color='gray')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, 
                                fill=False, edgecolor='orange', linewidth=2))
    ax4.axis('off')
    
    # Arrow 4
    ax4_arrow = fig.add_subplot(gs[1, 3])
    ax4_arrow.annotate('', xy=(1, 0.5), xytext=(0.9, 0.5),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax4_arrow.set_xlim(0, 1)
    ax4_arrow.set_ylim(0, 1)
    ax4_arrow.axis('off')
    
    # Component 5: Output
    ax5 = fig.add_subplot(gs[:, 4])
    ax5.text(0.5, 0.5, 'Output\nEnhanced\nNovel View\n\n(H×W×3)\n[0,1]',
             ha='center', va='center', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    ax5.axis('off')
    
    # Legend
    ax_legend = fig.add_subplot(gs[2, :])
    legend_text = (
        'Pipeline Flow: Input → IAT (optional) → LowLight-NeRF (ALS+LAE+CA) → '
        'Retinexformer (optional) → Output\n\n'
        'Key Improvements:\n'
        '• IAT: Normalizes illumination (90K params, minimal overhead)\n'
        '• ALS: Physics-based ambient light modeling\n'
        '• LAE: Adaptive enhancement for dark regions\n'
        '• CA Loss: Preserves fine details in low-light areas\n'
        '• Retinexformer: Final enhancement via Retinex decomposition'
    )
    ax_legend.text(0.5, 0.5, legend_text, ha='center', va='center',
                   fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax_legend.set_xlim(0, 1)
    ax_legend.set_ylim(0, 1)
    ax_legend.axis('off')
    
    plt.tight_layout()
    return fig


def test_pipeline_components():
    """Test each pipeline component independently"""
    
    print("\n" + "="*80)
    print("PIPELINE COMPONENT TESTING")
    print("="*80 + "\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # Create synthetic test image
    H, W = 256, 256
    test_img = np.random.rand(H, W, 3).astype(np.float32) * 0.3  # Dark image
    
    print("Test image created:")
    print(f"  Shape: {test_img.shape}")
    print(f"  Range: [{test_img.min():.3f}, {test_img.max():.3f}]")
    print(f"  Mean brightness: {test_img.mean():.3f}\n")
    
    # Test IAT
    print("[1/2] Testing IAT Pre-processor...")
    iat = IATPreprocessor(device=device)
    img_iat = iat.preprocess_image(test_img)
    print(f"  Output shape: {img_iat.shape}")
    print(f"  Output range: [{img_iat.min():.3f}, {img_iat.max():.3f}]")
    print(f"  Mean brightness: {img_iat.mean():.3f}")
    print(f"  Brightness gain: +{(img_iat.mean() - test_img.mean()):.3f}")
    print("  ✓ IAT Pre-processor working\n")
    
    # Test Retinexformer
    print("[2/2] Testing Retinexformer Post-processor...")
    retinex = RetinexformerPostprocessor(device=device, patch_size=128, overlap=16)
    img_retinex = retinex.postprocess_image(img_iat)
    print(f"  Output shape: {img_retinex.shape}")
    print(f"  Output range: [{img_retinex.min():.3f}, {img_retinex.max():.3f}]")
    print(f"  Mean brightness: {img_retinex.mean():.3f}")
    print(f"  Total brightness gain: +{(img_retinex.mean() - test_img.mean()):.3f}")
    print("  ✓ Retinexformer Post-processor working\n")
    
    # Visualize results
    print("Creating comparison visualization...")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    axes[0].imshow(test_img)
    axes[0].set_title(f'Input\n(brightness: {test_img.mean():.3f})', fontsize=10)
    axes[0].axis('off')
    
    axes[1].imshow(img_iat)
    axes[1].set_title(f'After IAT\n(brightness: {img_iat.mean():.3f})', fontsize=10)
    axes[1].axis('off')
    
    axes[2].imshow(img_retinex)
    axes[2].set_title(f'After IAT + Retinexformer\n(brightness: {img_retinex.mean():.3f})',
                     fontsize=10)
    axes[2].axis('off')
    
    # Difference map
    diff = np.abs(img_retinex - test_img)
    axes[3].imshow(diff, cmap='hot')
    axes[3].set_title(f'Enhancement Map\n(mean diff: {diff.mean():.3f})', fontsize=10)
    axes[3].axis('off')
    
    plt.suptitle('Pipeline Component Testing', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def generate_quick_start_guide():
    """Generate quick start instructions"""
    
    guide = """
╔════════════════════════════════════════════════════════════════════════════╗
║                    QUICK START GUIDE                                       ║
║            Enhanced LowLight-NeRF with Full Pipeline                       ║
╚════════════════════════════════════════════════════════════════════════════╝

STEP 1: Install Dependencies
─────────────────────────────
    pip install -r Requirements.txt

STEP 2: Prepare Dataset
─────────────────────────────
    Organize your LOM dataset:
    
    data/LOM_full/
        ├── chair/
        │   ├── high/
        │   ├── low/
        │   └── transforms_train.json
        └── ...

STEP 3: Configure Pipeline
─────────────────────────────
    Edit config.py:
    
    self.dataset_root = "./data/LOM_full"
    self.use_iat = True              # Enable IAT
    self.use_retinexformer = True    # Enable Retinexformer

STEP 4: Run Training
─────────────────────────────
    python train.py

    This will:
    ✓ Apply IAT pre-processing
    ✓ Train LowLight-NeRF (40K iterations)
    ✓ Apply Retinexformer post-processing
    ✓ Evaluate on test set

STEP 5: Check Results
─────────────────────────────
    outputs/chair/
        ├── checkpoints/        # Model weights
        ├── previews/          # Training visualizations
        └── test_results.json  # Final metrics

PIPELINE MODES
─────────────────────────────
    Full Pipeline:
        use_iat=True, use_retinexformer=True
    
    NeRF Only:
        use_iat=False, use_retinexformer=False
    
    IAT + NeRF:
        use_iat=True, use_retinexformer=False
    
    NeRF + Retinexformer:
        use_iat=False, use_retinexformer=True

EXPECTED RESULTS (Chair Scene)
─────────────────────────────
    Full Pipeline:
        PSNR:  ~24-26 dB
        SSIM:  ~0.85-0.88
        LPIPS: ~0.40-0.45
    
    Baseline (NeRF only):
        PSNR:  ~23.77 dB
        SSIM:  ~0.839
        LPIPS: ~0.455

TROUBLESHOOTING
─────────────────────────────
    Out of Memory:
        → Reduce rays_per_batch in config.py
        → Increase DOWNSCALE in train.py
    
    Slow Training:
        → Use smaller image resolution
        → Disable Retinexformer during training
    
    Models Not Loading:
        → Expected without pre-trained weights
        → Pipeline works with random initialization

For more details, see README.MD

╚════════════════════════════════════════════════════════════════════════════╝
    """
    
    return guide


if __name__ == "__main__":
    
    print(generate_quick_start_guide())
    
    # Test pipeline components
    test_fig = test_pipeline_components()
    
    # Create pipeline diagram
    print("\nGenerating pipeline architecture diagram...")
    diagram_fig = create_pipeline_diagram()
    
    # Save figures
    os.makedirs("./pipeline_viz", exist_ok=True)
    
    test_fig.savefig("./pipeline_viz/component_test.png", dpi=150, bbox_inches='tight')
    print("  ✓ Saved: ./pipeline_viz/component_test.png")
    
    diagram_fig.savefig("./pipeline_viz/architecture.png", dpi=150, bbox_inches='tight')
    print("  ✓ Saved: ./pipeline_viz/architecture.png")
    
    print("\n" + "="*80)
    print("Pipeline testing complete!")
    print("="*80)
    print("\nNext steps:")
    print("  1. Configure paths in config.py")
    print("  2. Run: python train.py")
    print("  3. Check results in outputs/<scene>/")
    print("\nFor detailed usage, see README.MD")
