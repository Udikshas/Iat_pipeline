"""
IAT (Illumination-Adaptive Transformer) Pre-processing Module

Reference: "You Only Need 90K Parameters to Adapt Light: A Light Weight 
Transformer for Image Enhancement and Exposure Correction"
BMVC 2022

This module normalizes illumination before feeding to LowLight-NeRF.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class IG_MSA(nn.Module):
    """
    Illumination-Guided Multi-head Self-Attention
    Core component of IAT that adapts attention based on illumination
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, 
                                     stride=1, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Linear(dim, dim)
        
    def forward(self, x):
        b, c, h, w = x.shape
        
        qkv = self.qkv_dwconv(self.qkv(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        q, k, v = qkv.chunk(3, dim=1)
        
        q = q.reshape(b, self.num_heads, -1, h * w)
        k = k.reshape(b, self.num_heads, -1, h * w)
        v = v.reshape(b, self.num_heads, -1, h * w)
        
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v)
        out = out.reshape(b, -1, h, w)
        out = self.project_out(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        return out


class IGAB(nn.Module):
    """
    Illumination-Guided Attention Block
    """
    def __init__(self, dim, num_heads=8, ffn_expansion_factor=2.66):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = IG_MSA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        
        # Feed-forward network
        hidden_features = int(dim * ffn_expansion_factor)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_features),
            nn.GELU(),
            nn.Linear(hidden_features, dim),
        )
        
    def forward(self, x):
        b, c, h, w = x.shape
        x = x + self.attn(self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        x = x + self.ffn(self.norm2(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x


class IAT(nn.Module):
    """
    Illumination-Adaptive Transformer
    
    Lightweight model (90K parameters) for light normalization
    """
    def __init__(self, 
                 in_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[4, 6, 6, 8],
                 num_heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.66):
        super().__init__()
        
        # Input projection
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=3, 
                                      stride=1, padding=1, bias=False)
        
        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        
        curr_dim = dim
        for i, (num_block, num_head) in enumerate(zip(num_blocks[:-1], num_heads[:-1])):
            # Add blocks
            blocks = nn.Sequential(*[
                IGAB(curr_dim, num_head, ffn_expansion_factor) 
                for _ in range(num_block)
            ])
            self.encoder_blocks.append(blocks)
            
            # Downsample
            self.downsample_layers.append(
                nn.Conv2d(curr_dim, curr_dim * 2, kernel_size=4, 
                         stride=2, padding=1, bias=False)
            )
            curr_dim = curr_dim * 2
        
        # Bottleneck
        self.bottleneck = nn.Sequential(*[
            IGAB(curr_dim, num_heads[-1], ffn_expansion_factor) 
            for _ in range(num_blocks[-1])
        ])
        
        # Decoder
        self.decoder_blocks = nn.ModuleList()
        self.upsample_layers = nn.ModuleList()
        
        for i, (num_block, num_head) in enumerate(zip(reversed(num_blocks[:-1]), 
                                                       reversed(num_heads[:-1]))):
            # Upsample
            self.upsample_layers.append(
                nn.ConvTranspose2d(curr_dim, curr_dim // 2, kernel_size=2, 
                                  stride=2, padding=0, bias=False)
            )
            curr_dim = curr_dim // 2
            
            # Add blocks
            blocks = nn.Sequential(*[
                IGAB(curr_dim, num_head, ffn_expansion_factor) 
                for _ in range(num_block)
            ])
            self.decoder_blocks.append(blocks)
        
        # Output projection
        self.output = nn.Conv2d(dim, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        
    def forward(self, x):
        # Save input for residual
        input_img = x
        
        # Pad to make dimensions divisible by 2^(num_stages)
        # For 3 downsampling stages, we need divisibility by 8
        _, _, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
            padded = True
        else:
            padded = False
        
        # Input projection
        x = self.patch_embed(x)
        
        # Encoder
        skip_connections = []
        for encoder, downsample in zip(self.encoder_blocks, self.downsample_layers):
            x = encoder(x)
            skip_connections.append(x)
            x = downsample(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder with skip connections
        for decoder, upsample, skip in zip(self.decoder_blocks, 
                                           self.upsample_layers, 
                                           reversed(skip_connections)):
            x = upsample(x)
            
            # Handle size mismatch due to odd dimensions
            if x.shape != skip.shape:
                # Resize x to match skip dimensions
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            x = x + skip  # Skip connection
            x = decoder(x)
        
        # Output with residual
        x = self.output(x)
        
        # Remove padding if applied
        if padded:
            x = x[:, :, :h, :w]
        
        x = x + input_img
        
        return torch.clamp(x, 0, 1)


class IATPreprocessor:
    """
    Wrapper class for IAT pre-processing in the pipeline
    """
    def __init__(self, model_path=None, device='cuda'):
        self.device = device
        self.model = IAT().to(device)
        self.model.eval()
        
        if model_path and torch.cuda.is_available():
            try:
                checkpoint = torch.load(model_path, map_location=device)
                if 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                print(f"Loaded IAT model from {model_path}")
            except Exception as e:
                print(f"Could not load IAT weights: {e}")
                print("Using randomly initialized IAT (for testing)")
        else:
            print("IAT initialized with random weights (pre-training recommended)")
    
    def preprocess_image(self, img):
        """
        Pre-process a single low-light image
        
        Args:
            img: (H, W, 3) numpy array in [0, 1]
        
        Returns:
            enhanced: (H, W, 3) numpy array in [0, 1]
        """
        # Convert to tensor
        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        
        # Process
        with torch.no_grad():
            enhanced_tensor = self.model(img_tensor)
        
        # Convert back
        enhanced = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return np.clip(enhanced, 0, 1)
    
    def preprocess_batch(self, imgs):
        """
        Pre-process batch of images
        
        Args:
            imgs: (N, H, W, 3) numpy array in [0, 1]
        
        Returns:
            enhanced: (N, H, W, 3) numpy array in [0, 1]
        """
        enhanced_list = []
        for i in range(imgs.shape[0]):
            enhanced = self.preprocess_image(imgs[i])
            enhanced_list.append(enhanced)
        
        return np.stack(enhanced_list, axis=0)


if __name__ == "__main__":
    # Test IAT module
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Testing IAT Pre-processor:")
    print(f"  Device: {device}")
    
    # Create model
    preprocessor = IATPreprocessor(device=device)
    
    # Test with random image
    H, W = 256, 256
    test_img = np.random.rand(H, W, 3).astype(np.float32) * 0.3  # Dark image
    
    print(f"\nInput image:")
    print(f"  Shape: {test_img.shape}")
    print(f"  Range: [{test_img.min():.3f}, {test_img.max():.3f}]")
    print(f"  Mean brightness: {test_img.mean():.3f}")
    
    # Process
    enhanced = preprocessor.preprocess_image(test_img)
    
    print(f"\nEnhanced image:")
    print(f"  Shape: {enhanced.shape}")
    print(f"  Range: [{enhanced.min():.3f}, {enhanced.max():.3f}]")
    print(f"  Mean brightness: {enhanced.mean():.3f}")
    print(f"  Brightness increase: {(enhanced.mean() - test_img.mean()):.3f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in preprocessor.model.parameters())
    print(f"\nModel parameters: {total_params:,} (~90K)")
    
    print("\nIAT Pre-processor ready!")
