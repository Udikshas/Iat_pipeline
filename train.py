"""
Enhanced LowLight-NeRF Training with Full Pipeline
Pipeline: IAT Pre-processing → LowLight-NeRF → Retinexformer Post-processing
"""

import os
import json
import time
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
import imageio.v2 as imageio

from config import Config
from models import NeRF, get_embedder
from rendering import render_rays
from losses import total_loss
from utils import (
    ambient_light_simulation,
    low_light_area_enhancement,
    sample_rays_with_lowlight,
    get_lr
)
from Data_loader import load_scene_with_iat
from Metrics import MetricsCalculator

# Import pipeline modules
from iat_module import IATPreprocessor
from retinexformer_module import RetinexformerPostprocessor


# ===========================
# SCENE CONFIGURATION
# ===========================
SCENE_NAME = "chair"  # Options: chair, sofa, buu, bike, shrub
DOWNSCALE = 4  # Downscale factor for images


def setup_pipeline(cfg, device):
    """
    Initialize the full enhancement pipeline
    
    Returns:
        iat_preprocessor: IAT module or None
        retinex_postprocessor: Retinexformer module or None
    """
    print("\n" + "="*80)
    print("PIPELINE SETUP")
    print("="*80)
    
    iat_preprocessor = None
    retinex_postprocessor = None
    
    # Initialize IAT Pre-processing
    if cfg.use_iat:
        print("\n[1/2] Initializing IAT Pre-processor...")
        iat_preprocessor = IATPreprocessor(
            model_path=cfg.iat_model_path if os.path.exists(cfg.iat_model_path) else None,
            device=device
        )
        print("✓ IAT Pre-processor ready")
    else:
        print("\n[1/2] IAT Pre-processing: DISABLED")
    
    # Initialize Retinexformer Post-processing
    if cfg.use_retinexformer:
        print("\n[2/2] Initializing Retinexformer Post-processor...")
        retinex_postprocessor = RetinexformerPostprocessor(
            model_path=cfg.retinex_model_path if os.path.exists(cfg.retinex_model_path) else None,
            patch_size=cfg.retinex_patch_size,
            overlap=cfg.retinex_overlap,
            device=device
        )
        print("✓ Retinexformer Post-processor ready")
    else:
        print("\n[2/2] Retinexformer Post-processing: DISABLED")
    
    print("\n" + "="*80)
    print("PIPELINE CONFIGURATION")
    print("="*80)
    print(f"Mode: {cfg.pipeline_mode}")
    print(f"  Input → {'IAT →' if cfg.use_iat else ''} LowLight-NeRF → {'Retinexformer →' if cfg.use_retinexformer else ''} Output")
    print("="*80 + "\n")
    
    return iat_preprocessor, retinex_postprocessor


def enhance_with_pipeline(rgb_nerf, retinex_postprocessor, H, W):
    """
    Apply Retinexformer post-processing to NeRF output
    
    Args:
        rgb_nerf: (N_rays, 3) tensor - NeRF output
        retinex_postprocessor: RetinexformerPostprocessor instance
        H, W: image dimensions
    
    Returns:
        rgb_final: (N_rays, 3) tensor - final enhanced output
    """
    if retinex_postprocessor is None:
        return rgb_nerf
    
    # Reshape to image
    img = rgb_nerf.reshape(H, W, 3).cpu().numpy()
    
    # Apply Retinexformer
    img_enhanced = retinex_postprocessor.postprocess_image(img)
    
    # Convert back to tensor
    rgb_final = torch.from_numpy(img_enhanced).reshape(-1, 3).to(rgb_nerf.device)
    
    return rgb_final


def train():
    """Main training loop with full pipeline"""
    
    # ===========================
    # INITIALIZATION
    # ===========================
    
    # Configuration
    cfg = Config(SCENE_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup enhancement pipeline
    iat_preprocessor, retinex_postprocessor = setup_pipeline(cfg, device)
    
    # ===========================
    # DATA LOADING WITH IAT PRE-PROCESSING
    # ===========================
    
    scene_path = os.path.join(cfg.dataset_root, SCENE_NAME)
    
    print(f"\nLoading scene: {SCENE_NAME}")
    print(f"  Path: {scene_path}")
    
    (train_high, train_low, train_poses), \
    (test_high, test_low, test_poses), \
    (H, W, focal) = load_scene_with_iat(
        scene_path,
        test_ratio=cfg.test_ratio,
        random_seed=cfg.random_seed,
        min_test=cfg.min_test_images,
        downscale=DOWNSCALE,
        iat_preprocessor=iat_preprocessor  # Apply IAT here
    )
    
    print(f"\nDataset loaded:")
    print(f"  Training images: {train_high.shape[0]}")
    print(f"  Test images: {test_high.shape[0]}")
    print(f"  Image size: {H}x{W}")
    print(f"  Focal length: {focal:.2f}")
    
    # ===========================
    # MODEL SETUP
    # ===========================
    
    # Positional encoders
    embed_xyz, ch_xyz = get_embedder(multires=8, input_dims=3)
    embed_dir, ch_dir = get_embedder(multires=4, input_dims=3)
    
    # NeRF models (coarse and fine)
    model_coarse = NeRF(D=6, W=128, input_ch=ch_xyz, input_ch_views=ch_dir).to(device)
    model_fine = NeRF(D=6, W=128, input_ch=ch_xyz, input_ch_views=ch_dir).to(device)
    
    params = list(model_coarse.parameters()) + list(model_fine.parameters())
    optimizer = optim.Adam(params, lr=cfg.lr_max)
    
    # Global concealing field (trainable parameter)
    theta_G = torch.tensor([0.7], device=device, requires_grad=True)
    optimizer.add_param_group({"params": [theta_G]})
    
    print(f"\nModel initialized:")
    print(f"  Coarse params: {sum(p.numel() for p in model_coarse.parameters()):,}")
    print(f"  Fine params: {sum(p.numel() for p in model_fine.parameters()):,}")
    print(f"  Total params: {sum(p.numel() for p in params):,}")
    
    # ===========================
    # TRAINING LOOP
    # ===========================
    
    print(f"\n{'='*80}")
    print(f"TRAINING START")
    print(f"{'='*80}")
    print(f"  Iterations: {cfg.iters}")
    print(f"  Rays per batch: {cfg.rays_per_batch}")
    print(f"  Learning rate: {cfg.lr_max} → {cfg.lr_min}")
    print(f"{'='*80}\n")
    
    start_time = time.time()
    
    for iteration in tqdm(range(1, cfg.iters + 1), desc="Training"):
        
        # ========== Learning Rate Schedule ==========
        lr = get_lr(iteration, cfg.warmup_iters, cfg.lr_max, cfg.lr_min, cfg.lr_cycle)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        
        # ========== Sample Rays ==========
        rays_o, rays_d, viewdirs, target_rgb, input_lowlight = sample_rays_with_lowlight(
            train_high, train_low, train_poses,
            cfg.rays_per_batch, H, W, focal, device
        )
        
        # ========== Forward Pass (NeRF Rendering) ==========
        rgb_nerf = render_rays(
            rays_o, rays_d, viewdirs,
            model_coarse, model_fine,
            embed_xyz, embed_dir,
            cfg.N_samples, cfg.N_importance,
            cfg.near, cfg.far,
            theta_G.clamp(0, 1),
            cfg.netchunk
        )
        
        # ========== Apply LowLight-NeRF Modules ==========
        # Module 1: Ambient Light Simulation (ALS)
        rgb_als = ambient_light_simulation(rgb_nerf, k_ambient=cfg.k_ambient)
        
        # Module 2: Low-light Area Enhancement (LAE)
        rgb_enhanced, _ = low_light_area_enhancement(rgb_als, beta=cfg.beta, mu=cfg.mu)
        
        # ========== Compute Loss ==========
        loss, loss_dict = total_loss(
            rgb_enhanced, target_rgb, input_lowlight,
            cfg.lambda_1, cfg.lambda_2, cfg.lambda_3, cfg.lambda_4
        )
        
        # ========== Backward Pass ==========
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # ========== Logging ==========
        if iteration % cfg.log_every == 0:
            elapsed = time.time() - start_time
            rays_per_sec = (iteration * cfg.rays_per_batch) / elapsed
            
            tqdm.write(
                f"[{iteration:5d}/{cfg.iters}] "
                f"Loss: {loss.item():.6f} | "
                f"L_M: {loss_dict['L_M']:.6f} | "
                f"L_CA: {loss_dict['L_CA']:.6f} | "
                f"θ_G: {theta_G.item():.3f} | "
                f"LR: {lr:.6f} | "
                f"{rays_per_sec:.0f} rays/s"
            )
        
        # ========== Preview Images ==========
        if iteration % cfg.img_every == 0 or iteration == 1:
            model_coarse.eval()
            model_fine.eval()
            
            with torch.no_grad():
                # Render a single test view
                test_idx = np.random.randint(0, test_high.shape[0])
                
                c2w = torch.tensor(test_poses[test_idx], dtype=torch.float32, device=device)
                
                # Generate all rays for this view
                i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
                i = (torch.tensor(i, device=device).float() - W * 0.5) / focal
                j = -(torch.tensor(j, device=device).float() - H * 0.5) / focal
                dirs = torch.stack([i, j, -torch.ones_like(i)], dim=-1)
                
                rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
                rays_o = c2w[:3, 3].expand_as(rays_d)
                viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
                
                # Flatten
                rays_o = rays_o.reshape(-1, 3)
                rays_d = rays_d.reshape(-1, 3)
                viewdirs = viewdirs.reshape(-1, 3)
                
                # Render in chunks
                chunk_size = 1024
                rgb_list = []
                
                for chunk_start in range(0, rays_o.shape[0], chunk_size):
                    chunk_end = min(chunk_start + chunk_size, rays_o.shape[0])
                    
                    rgb_chunk = render_rays(
                        rays_o[chunk_start:chunk_end],
                        rays_d[chunk_start:chunk_end],
                        viewdirs[chunk_start:chunk_end],
                        model_coarse, model_fine,
                        embed_xyz, embed_dir,
                        cfg.N_samples, cfg.N_importance,
                        cfg.near, cfg.far,
                        theta_G.clamp(0, 1),
                        cfg.netchunk
                    )
                    
                    # Apply LowLight-NeRF modules
                    rgb_chunk = ambient_light_simulation(rgb_chunk, k_ambient=cfg.k_ambient)
                    rgb_chunk, _ = low_light_area_enhancement(rgb_chunk, beta=cfg.beta, mu=cfg.mu)
                    
                    rgb_list.append(rgb_chunk)
                
                rgb_nerf_output = torch.cat(rgb_list, dim=0)
                
                # ========== Apply Retinexformer Post-processing ==========
                if retinex_postprocessor is not None:
                    img_nerf = rgb_nerf_output.reshape(H, W, 3).cpu().numpy()
                    img_final = retinex_postprocessor.postprocess_image(img_nerf)
                    rgb_final = torch.from_numpy(img_final).reshape(-1, 3)
                else:
                    rgb_final = rgb_nerf_output
                
                # Reshape to image
                pred_img = rgb_final.reshape(H, W, 3).cpu().numpy()
                pred_img = np.clip(pred_img, 0, 1)
                
                # Ground truth
                gt_img = test_high[test_idx]
                low_img = test_low[test_idx]
                
                # Save individual images
                imageio.imwrite(
                    os.path.join(cfg.img_dir, f"iter_{iteration:06d}.png"),
                    (pred_img * 255).astype(np.uint8)
                )
                
                # Save comparison
                comparison = np.hstack([low_img, pred_img, gt_img])
                imageio.imwrite(
                    os.path.join(cfg.img_dir, f"comparison_{iteration:06d}.png"),
                    (comparison * 255).astype(np.uint8)
                )
            
            model_coarse.train()
            model_fine.train()
        
        # ========== Save Checkpoint ==========
        if iteration % cfg.ckpt_every == 0:
            ckpt_path = os.path.join(cfg.ckpt_dir, f"ckpt_{iteration:06d}.pt")
            torch.save({
                'iteration': iteration,
                'model_coarse': model_coarse.state_dict(),
                'model_fine': model_fine.state_dict(),
                'theta_G': theta_G.item(),
                'optimizer': optimizer.state_dict(),
                'config': vars(cfg)
            }, ckpt_path)
            tqdm.write(f"Saved checkpoint: {ckpt_path}")
    
    # ===========================
    # FINAL EVALUATION
    # ===========================
    
    print(f"\n{'='*80}")
    print("FINAL EVALUATION")
    print(f"{'='*80}\n")
    
    model_coarse.eval()
    model_fine.eval()
    
    metrics_calc = MetricsCalculator(device=device)
    all_metrics = []
    
    with torch.no_grad():
        for test_idx in tqdm(range(len(test_high)), desc="Evaluating"):
            
            # Render test view
            c2w = torch.tensor(test_poses[test_idx], dtype=torch.float32, device=device)
            
            i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
            i = (torch.tensor(i, device=device).float() - W * 0.5) / focal
            j = -(torch.tensor(j, device=device).float() - H * 0.5) / focal
            dirs = torch.stack([i, j, -torch.ones_like(i)], dim=-1)
            
            rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
            rays_o = c2w[:3, 3].expand_as(rays_d)
            viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
            
            rays_o = rays_o.reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)
            viewdirs = viewdirs.reshape(-1, 3)
            
            # Render in chunks
            chunk_size = 1024
            rgb_list = []
            
            for chunk_start in range(0, rays_o.shape[0], chunk_size):
                chunk_end = min(chunk_start + chunk_size, rays_o.shape[0])
                
                rgb_chunk = render_rays(
                    rays_o[chunk_start:chunk_end],
                    rays_d[chunk_start:chunk_end],
                    viewdirs[chunk_start:chunk_end],
                    model_coarse, model_fine,
                    embed_xyz, embed_dir,
                    cfg.N_samples, cfg.N_importance,
                    cfg.near, cfg.far,
                    theta_G.clamp(0, 1),
                    cfg.netchunk
                )
                
                # Apply LowLight-NeRF modules
                rgb_chunk = ambient_light_simulation(rgb_chunk, k_ambient=cfg.k_ambient)
                rgb_chunk, _ = low_light_area_enhancement(rgb_chunk, beta=cfg.beta, mu=cfg.mu)
                
                rgb_list.append(rgb_chunk)
            
            rgb_nerf_output = torch.cat(rgb_list, dim=0)
            
            # ========== Apply Retinexformer Post-processing ==========
            if retinex_postprocessor is not None:
                img_nerf = rgb_nerf_output.reshape(H, W, 3).cpu().numpy()
                img_final = retinex_postprocessor.postprocess_image(img_nerf)
                pred_img = np.clip(img_final, 0, 1)
            else:
                pred_img = rgb_nerf_output.reshape(H, W, 3).cpu().numpy()
                pred_img = np.clip(pred_img, 0, 1)
            
            gt_img = test_high[test_idx]
            low_img = test_low[test_idx]
            
            # Compute metrics
            metrics = metrics_calc.compute_all(pred_img, gt_img)
            all_metrics.append(metrics)
            
            # Save comparison
            comparison = np.hstack([low_img, pred_img, gt_img])
            imageio.imwrite(
                os.path.join(cfg.img_dir, f"test_{test_idx:02d}_comparison.png"),
                (comparison * 255).astype(np.uint8)
            )
    
    # Aggregate metrics
    avg_metrics = {
        'PSNR': np.mean([m['PSNR'] for m in all_metrics]),
        'SSIM': np.mean([m['SSIM'] for m in all_metrics]),
        'LPIPS': np.mean([m['LPIPS'] for m in all_metrics])
    }
    
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"  PSNR:  {avg_metrics['PSNR']:.2f} dB")
    print(f"  SSIM:  {avg_metrics['SSIM']:.4f}")
    print(f"  LPIPS: {avg_metrics['LPIPS']:.4f}")
    print(f"{'='*80}\n")
    
    # Save results
    results = {
        'scene': SCENE_NAME,
        'metrics': avg_metrics,
        'individual_metrics': all_metrics,
        'config': vars(cfg),
        'pipeline': {
            'iat_enabled': cfg.use_iat,
            'retinexformer_enabled': cfg.use_retinexformer,
            'mode': cfg.pipeline_mode
        }
    }
    
    with open(os.path.join(cfg.output_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {cfg.output_dir}/test_results.json")
    print(f"\nTraining complete! Total time: {(time.time() - start_time)/3600:.2f} hours")


if __name__ == "__main__":
    train()
