"""
Utility Functions for LowLight-NeRF
"""

import numpy as np
import torch


# =========================
# MODULE 1: AMBIENT LIGHT SIMULATION (ALS) - Eq. 9-10
# =========================

def ambient_light_simulation(rgb, k_ambient=0.03):
    """
    Ambient Light Simulation (ALS) from paper Section 3.2
    
    Physics-based approximation of indirect illumination:
    C_A = (1 + k_ambient) × C_base
    
    Where:
    - C_base: Base radiance from volumetric rendering
    - k_ambient: Ambient light intensity coefficient (default 0.03)
    - C_A: Enhanced radiance with ambient illumination
    
    This models the hemispherical integral of incident radiance (Eq. 7-8)
    as a zeroth-order approximation under uniform ambient light assumption.
    
    Args:
        rgb: (N, 3) rendered color from NeRF
        k_ambient: ambient light coefficient (paper uses 0.03)
    
    Returns:
        enhanced_rgb: (N, 3) color with ambient light compensation
    
    Paper reference: Eq. 10
    """
    enhanced_rgb = (1 + k_ambient) * rgb
    return torch.clamp(enhanced_rgb, 0.0, 1.0)


# =========================
# MODULE 2: LOW-LIGHT AREA ENHANCEMENT (LAE) - Eq. 11
# =========================

def low_light_area_enhancement(rgb, beta=0.5, mu=0.5):
    """
    Low-light Area Enhancement (LAE) from paper Section 3.3
    
    Adaptive local brightness enhancement for dark regions:
    1. Calculate luminance: Y = 0.299R + 0.587G + 0.114B
    2. Create mask: M_d = (Y < β)
    3. Enhance: C_E = C_A × (1 + M_d × μ)
    
    Where:
    - β: brightness threshold (default 0.5)
    - μ: enhancement factor (default 0.5)
    - M_d: binary mask identifying low-light areas
    
    Args:
        rgb: (N, 3) color after ALS
        beta: low-light threshold (paper uses 0.5)
        mu: enhancement strength (paper uses 0.5)
    
    Returns:
        rgb_enhanced: (N, 3) locally enhanced color
        mask: (N, 1) binary mask of low-light regions
    
    Paper reference: Eq. 11
    """
    # Calculate luminance using ITU-R BT.601 coefficients
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    
    # Create binary mask for low-light regions
    mask = (luminance < beta).float().unsqueeze(-1)  # (N, 1)
    
    # Apply local enhancement
    rgb_enhanced = rgb * (1.0 + mask * mu)
    
    return torch.clamp(rgb_enhanced, 0.0, 1.0), mask


# =========================
# RAY SAMPLING
# =========================

def sample_rays_with_lowlight(high_imgs, low_imgs, poses, n_rays, H, W, focal, device):
    """
    Sample random rays from training images (memory-efficient)
    
    Returns BOTH high-light targets and low-light inputs for L_C loss.
    
    Args:
        high_imgs: (N, H, W, 3) normal-light images (numpy)
        low_imgs: (N, H, W, 3) low-light images (numpy)
        poses: (N, 4, 4) camera poses (numpy)
        n_rays: number of rays to sample
        H, W: image dimensions
        focal: focal length
        device: torch device
    
    Returns:
        rays_o: (n_rays, 3) ray origins
        rays_d: (n_rays, 3) ray directions
        viewdirs: (n_rays, 3) normalized view directions
        target_rgb: (n_rays, 3) ground truth high-light RGB
        input_rgb: (n_rays, 3) corresponding low-light RGB
    """
    # Randomly select an image
    img_idx = np.random.randint(0, high_imgs.shape[0])
    
    # Random pixel coordinates
    ys = np.random.randint(0, H, size=n_rays)
    xs = np.random.randint(0, W, size=n_rays)
    
    # Extract RGB values
    target_rgb = torch.tensor(high_imgs[img_idx][ys, xs], dtype=torch.float32, device=device)
    input_rgb = torch.tensor(low_imgs[img_idx][ys, xs], dtype=torch.float32, device=device)
    
    # Camera pose
    c2w = torch.tensor(poses[img_idx], dtype=torch.float32, device=device)
    
    # Generate rays (pinhole camera model)
    i = (torch.tensor(xs, device=device).float() - W * 0.5) / focal
    j = -(torch.tensor(ys, device=device).float() - H * 0.5) / focal
    dirs = torch.stack([i, j, -torch.ones_like(i)], dim=-1)  # (n_rays, 3)
    
    # Transform to world coordinates
    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
    rays_o = c2w[:3, 3].expand_as(rays_d)
    
    # Normalized view directions
    viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    
    return rays_o, rays_d, viewdirs, target_rgb, input_rgb


# =========================
# LEARNING RATE SCHEDULER
# =========================

def get_lr(iter_num, warmup_iters, max_lr, min_lr, cycle_len):
    """
    Cosine annealing with warmup
    
    Args:
        iter_num: current iteration
        warmup_iters: number of warmup iterations
        max_lr: maximum learning rate
        min_lr: minimum learning rate
        cycle_len: length of cosine cycle
    
    Returns:
        lr: learning rate for current iteration
    """
    if iter_num < warmup_iters:
        return max_lr * (iter_num / warmup_iters)
    
    progress = ((iter_num - warmup_iters) % cycle_len) / cycle_len
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * progress))


if __name__ == "__main__":
    # Test utilities
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Testing LowLight-NeRF modules:")
    
    # Test ALS
    rgb = torch.rand(512, 3, device=device)
    rgb_als = ambient_light_simulation(rgb, k_ambient=0.03)
    print(f"\n1. Ambient Light Simulation:")
    print(f"   Input range: [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"   Output range: [{rgb_als.min():.3f}, {rgb_als.max():.3f}]")
    print(f"   Mean brightness increase: {(rgb_als.mean() - rgb.mean()).item():.4f}")
    
    # Test LAE
    rgb_enhanced, mask = low_light_area_enhancement(rgb_als, beta=0.5, mu=0.5)
    print(f"\n2. Low-light Area Enhancement:")
    print(f"   Low-light pixels: {mask.sum().item():.0f}/{mask.numel()}")
    print(f"   Output range: [{rgb_enhanced.min():.3f}, {rgb_enhanced.max():.3f}]")
    
    # Test learning rate schedule
    print(f"\n3. Learning Rate Schedule:")
    lrs = [get_lr(i, 1000, 5e-4, 1e-5, 2500) for i in [0, 500, 1000, 2000, 5000, 10000]]
    for i, lr in zip([0, 500, 1000, 2000, 5000, 10000], lrs):
        print(f"   Iter {i:5d}: LR = {lr:.6f}")
    
    print("\nAll utilities tested successfully!")