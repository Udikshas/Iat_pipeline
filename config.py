"""
Configuration for Enhanced LowLight-NeRF Training
With IAT Pre-processing and Retinexformer Post-processing
"""

import os


class Config:
    """Training hyperparameters with full pipeline support"""

    def __init__(self, scene_name="chair"):
        # Training iterations
        self.iters = 40000
        self.warmup_iters = 1000
        self.rays_per_batch = 4096

        # Learning rate
        self.lr_max = 5e-4
        self.lr_min = 1e-5
        self.lr_cycle = 2500

        # Sampling
        self.N_samples = 32
        self.N_importance = 16
        self.near = 2.20
        self.far = 6.0
        self.netchunk = 16384

        # LowLight-NeRF parameters
        self.k_ambient = 0.03  # Ambient light coefficient (Eq. 10)
        self.beta = 0.5        # Low-light threshold (Eq. 11)
        self.mu = 0.5          # Enhancement factor (Eq. 11)

        # Loss weights (Eq. 17)
        self.lambda_1 = 1e-3  # L_D (Degree loss)
        self.lambda_2 = 1e-3  # L_C (Contrast loss)
        self.lambda_3 = 1e-8  # L_R (Color constancy)
        self.lambda_4 = 1e-3  # L_CA (Contrast-aware loss)

        # === IAT Pre-processing Parameters ===
        self.use_iat = True  # Enable IAT pre-processing
        self.iat_model_path = "./pretrained/iat_lol.pth"  # Pre-trained IAT model
        self.iat_scale = 4  # IAT operates at 4x scale
        self.iat_mean = 0.5
        self.iat_std = 0.5
        
        # === Retinexformer Post-processing Parameters ===
        self.use_retinexformer = True  # Enable Retinexformer post-processing
        self.retinex_model_path = "./pretrained/retinexformer_lol.pth"
        self.retinex_patch_size = 256  # Process in patches for memory efficiency
        self.retinex_overlap = 32  # Overlap to avoid seams
        
        # Pipeline control
        self.pipeline_mode = "full"  # Options: "full", "iat_only", "nerf_only", "retinex_only"
        
        # Logging and checkpointing
        self.log_every = 100
        self.img_every = 2000
        self.ckpt_every = 5000

        # Data split configuration
        self.test_ratio = 0.27
        self.random_seed = 42
        self.min_test_images = 10
        self.max_retries = 3

        # Paths - MODIFY THESE FOR YOUR SYSTEM
        self.dataset_root = "./LOM_full"  # Path to your dataset
        self.output_root = "./outputs"         # Where to save results
        self.pretrained_root = "./pretrained"  # Pre-trained models

        # Scene-specific paths
        self.scene_name = scene_name
        self.output_dir = os.path.join(self.output_root, scene_name)
        self.ckpt_dir = os.path.join(self.output_dir, "checkpoints")
        self.img_dir = os.path.join(self.output_dir, "previews")
        self.pipeline_dir = os.path.join(self.output_dir, "pipeline_outputs")

        # Create directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.pipeline_dir, exist_ok=True)
        os.makedirs(self.pretrained_root, exist_ok=True)


if __name__ == "__main__":
    # Test configuration
    cfg = Config("chair")
    print("Enhanced Configuration initialized:")
    print(f"  Dataset root: {cfg.dataset_root}")
    print(f"  Output dir: {cfg.output_dir}")
    print(f"  Iterations: {cfg.iters}")
    print(f"  Learning rate: {cfg.lr_max} -> {cfg.lr_min}")
    print(f"\nPipeline Configuration:")
    print(f"  IAT Pre-processing: {cfg.use_iat}")
    print(f"  Retinexformer Post-processing: {cfg.use_retinexformer}")
    print(f"  Pipeline mode: {cfg.pipeline_mode}")
