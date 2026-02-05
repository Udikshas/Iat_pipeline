"""
Evaluation Metrics for LowLight-NeRF
Calculates PSNR, SSIM, LPIPS on test set to match paper Table 2 results.
"""

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
import lpips


class MetricsCalculator:
    """
    Calculate PSNR, SSIM, LPIPS metrics
    """
    
    def __init__(self, device="cuda"):
        self.device = device
        
        # LPIPS uses VGG network (perceptual similarity)
        self.lpips_fn = lpips.LPIPS(net="vgg").to(device)
        self.lpips_fn.eval()
        
        print("LPIPS model loaded (VGG backbone)")
    
    def psnr(self, img1, img2):
        """
        Peak Signal-to-Noise Ratio
        PSNR = 10 × log10(MAX^2 / MSE)
        
        Higher is better. Paper reports ~23.77 for chair scene.
        
        Args:
            img1: (H, W, 3) predicted image
            img2: (H, W, 3) ground truth image
        
        Returns:
            psnr: scalar PSNR value in dB
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.cpu().numpy()
        
        mse = np.mean((img1 - img2) ** 2)
        if mse == 0:
            return 100.0
        
        return 10 * np.log10(1.0 / mse)
    
    def ssim(self, img1, img2):
        """
        Structural Similarity Index (SSIM)
        Measures structural similarity (luminance, contrast, structure)
        
        Range: [-1, 1], higher is better.
        Paper reports ~0.839 for chair scene.
        
        Args:
            img1: (H, W, 3) predicted image
            img2: (H, W, 3) ground truth image
        
        Returns:
            ssim: scalar SSIM value
        """
        if isinstance(img1, torch.Tensor):
            img1 = img1.cpu().numpy()
        if isinstance(img2, torch.Tensor):
            img2 = img2.cpu().numpy()
        
        return ssim(
            img1, img2,
            multichannel=True,
            channel_axis=2,
            data_range=1.0,
            win_size=11
        )
    
    def lpips(self, img1, img2):
        """
        Learned Perceptual Image Patch Similarity
        Deep learning-based perceptual similarity.
        
        Lower is better. Paper reports ~0.455 for chair scene.
        
        Args:
            img1: (H, W, 3) predicted image
            img2: (H, W, 3) ground truth image
        
        Returns:
            lpips: scalar LPIPS distance
        """
        if isinstance(img1, np.ndarray):
            img1 = torch.from_numpy(img1).float()
        if isinstance(img2, np.ndarray):
            img2 = torch.from_numpy(img2).float()
        
        # Convert to LPIPS format: (1, 3, H, W) in [-1, 1]
        img1 = img1.permute(2, 0, 1).unsqueeze(0).to(self.device)
        img2 = img2.permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        img1 = img1 * 2.0 - 1.0
        img2 = img2 * 2.0 - 1.0
        
        with torch.no_grad():
            score = self.lpips_fn(img1, img2)
        
        return score.item()
    
    def compute_all(self, pred, gt):
        """
        Compute all metrics
        
        Args:
            pred: (H, W, 3) predicted image
            gt: (H, W, 3) ground truth image
        
        Returns:
            metrics: dict with PSNR, SSIM, LPIPS
        """
        return {
            "PSNR": self.psnr(pred, gt),
            "SSIM": self.ssim(pred, gt),
            "LPIPS": self.lpips(pred, gt)
        }


if __name__ == "__main__":
    # Test metrics
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Testing metrics calculator...")
    calc = MetricsCalculator(device=device)
    
    # Create test images
    H, W = 100, 125
    pred = np.random.rand(H, W, 3).astype(np.float32)
    gt = np.random.rand(H, W, 3).astype(np.float32)
    
    # Test individual metrics
    print(f"\nTest metrics (random images):")
    print(f"  PSNR: {calc.psnr(pred, gt):.2f} dB")
    print(f"  SSIM: {calc.ssim(pred, gt):.4f}")
    print(f"  LPIPS: {calc.lpips(pred, gt):.4f}")
    
    # Test with identical images (should give perfect scores)
    print(f"\nTest metrics (identical images):")
    metrics = calc.compute_all(pred, pred)
    print(f"  PSNR: {metrics['PSNR']:.2f} dB (should be ~100)")
    print(f"  SSIM: {metrics['SSIM']:.4f} (should be 1.0)")
    print(f"  LPIPS: {metrics['LPIPS']:.4f} (should be ~0)")
    
    print("\nMetrics calculator ready!")
    