"""
Retinexformer Post-processing Module

Reference: "Retinexformer: One-stage Retinex-based Transformer for 
Low-light Image Enhancement"
ICCV 2023

This module performs final enhancement on rendered outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ReLU(nn.Module):
    """Retinex-based Enhancement Layer Unit"""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv2d(dim, dim, 1)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.conv3 = nn.Conv2d(dim, dim, 1)
        self.gate = nn.Conv2d(dim, dim, 1)
        
    def forward(self, x):
        shortcut = x
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.conv2(x)
        gate = torch.sigmoid(self.gate(x))
        x = x * gate
        x = self.conv3(x)
        return x + shortcut


class IlluminationAttention(nn.Module):
    """
    Illumination-aware Attention mechanism
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        
        # Illumination modulation
        self.illumination_mlp = nn.Sequential(
            nn.Linear(1, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        # Calculate illumination map
        illumination = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        illum_flat = illumination.flatten(2).transpose(1, 2)  # (B, H*W, 1)
        illum_emb = self.illumination_mlp(illum_flat)  # (B, H*W, C)
        
        # QKV with illumination modulation
        qkv = self.qkv(x_flat + illum_emb).reshape(B, H*W, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, H*W, C)
        out = self.proj(out)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        
        return out + x


class RetinexBlock(nn.Module):
    """
    Retinex-based Transformer Block
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.attn = IlluminationAttention(dim, num_heads)
        self.relu = ReLU(dim)
        
    def forward(self, x):
        x = self.attn(x)
        x = self.relu(x)
        return x


class Retinexformer(nn.Module):
    """
    Retinexformer: One-stage Retinex-based Transformer
    
    Decomposes image into illumination and reflectance components,
    then enhances illumination while preserving details.
    """
    def __init__(self, 
                 in_channels=3,
                 out_channels=3,
                 dim=64,
                 num_blocks=[2, 3, 3, 2],
                 num_heads=[2, 4, 8, 16]):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Conv2d(in_channels, dim, 3, 1, 1)
        
        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        
        curr_dim = dim
        for i, (num_block, num_head) in enumerate(zip(num_blocks[:-1], num_heads[:-1])):
            blocks = nn.Sequential(*[
                RetinexBlock(curr_dim, num_head) for _ in range(num_block)
            ])
            self.encoder_blocks.append(blocks)
            
            # Downsample
            self.downsample_layers.append(
                nn.Conv2d(curr_dim, curr_dim * 2, 4, 2, 1)
            )
            curr_dim = curr_dim * 2
        
        # Bottleneck
        self.bottleneck = nn.Sequential(*[
            RetinexBlock(curr_dim, num_heads[-1]) for _ in range(num_blocks[-1])
        ])
        
        # Illumination adjustment
        self.illum_adjust = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(curr_dim, curr_dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(curr_dim // 4, 1, 1),
            nn.Sigmoid()
        )
        
        # Decoder
        self.decoder_blocks = nn.ModuleList()
        self.upsample_layers = nn.ModuleList()
        self.skip_convs = nn.ModuleList()  # To match channels
        
        for i in range(len(num_blocks) - 1, 0, -1):
            # Upsample
            self.upsample_layers.append(
                nn.ConvTranspose2d(curr_dim, curr_dim // 2, 4, 2, 1)
            )
            curr_dim = curr_dim // 2
            
            # Skip connection conv (no channel change needed now)
            self.skip_convs.append(nn.Identity())
            
            # Decoder blocks
            blocks = nn.Sequential(*[
                RetinexBlock(curr_dim, num_heads[i-1]) 
                for _ in range(num_blocks[i-1])
            ])
            self.decoder_blocks.append(blocks)
        
        # Output projection
        self.output_proj = nn.Conv2d(dim, out_channels, 3, 1, 1)
        
    def forward(self, x):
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
        x = self.input_proj(x)
        
        # Encoder with skip connections
        encoder_features = []
        for encoder, downsample in zip(self.encoder_blocks, self.downsample_layers):
            x = encoder(x)
            encoder_features.append(x)  # Save before downsampling
            x = downsample(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Global illumination adjustment
        illum_factor = self.illum_adjust(x)
        
        # Decoder with skip connections
        for decoder, upsample, skip_conv in zip(self.decoder_blocks, 
                                                 self.upsample_layers,
                                                 self.skip_convs):
            x = upsample(x)
            
            # Get corresponding encoder feature
            if len(encoder_features) > 0:
                skip = encoder_features.pop()
                skip = skip_conv(skip)
                
                # Handle spatial size mismatch
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                
                x = x + skip
            
            x = decoder(x)
        
        # Output
        x = self.output_proj(x)
        
        # Remove padding if applied
        if padded:
            x = x[:, :, :h, :w]
        
        # Retinex decomposition and reconstruction
        enhanced = input_img * (1 + illum_factor) + x
        return torch.clamp(enhanced, 0, 1)


class RetinexformerPostprocessor:
    """
    Wrapper class for Retinexformer post-processing
    """
    def __init__(self, model_path=None, patch_size=256, overlap=32, device='cuda'):
        self.device = device
        self.patch_size = patch_size
        self.overlap = overlap
        
        self.model = Retinexformer().to(device)
        self.model.eval()
        
        if model_path and torch.cuda.is_available():
            try:
                checkpoint = torch.load(model_path, map_location=device)
                if 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                print(f"Loaded Retinexformer model from {model_path}")
            except Exception as e:
                print(f"Could not load Retinexformer weights: {e}")
                print("Using randomly initialized Retinexformer (for testing)")
        else:
            print("Retinexformer initialized with random weights (pre-training recommended)")
    
    def _split_into_patches(self, img):
        """Split image into overlapping patches"""
        H, W, C = img.shape
        patches = []
        positions = []
        
        stride = self.patch_size - self.overlap
        
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                y_end = min(y + self.patch_size, H)
                x_end = min(x + self.patch_size, W)
                
                y_start = max(0, y_end - self.patch_size)
                x_start = max(0, x_end - self.patch_size)
                
                patch = img[y_start:y_end, x_start:x_end]
                patches.append(patch)
                positions.append((y_start, y_end, x_start, x_end))
        
        return patches, positions
    
    def _merge_patches(self, patches, positions, output_shape):
        """Merge overlapping patches with weighted averaging"""
        H, W, C = output_shape
        output = np.zeros((H, W, C), dtype=np.float32)
        weights = np.zeros((H, W, 1), dtype=np.float32)
        
        for patch, (y1, y2, x1, x2) in zip(patches, positions):
            # Create weight map (higher at center, lower at edges)
            h, w = y2 - y1, x2 - x1
            weight = np.ones((h, w, 1), dtype=np.float32)
            
            # Reduce weight near edges
            if self.overlap > 0:
                fade = self.overlap // 2
                for i in range(fade):
                    alpha = (i + 1) / fade
                    weight[i, :] *= alpha
                    weight[-(i+1), :] *= alpha
                    weight[:, i] *= alpha
                    weight[:, -(i+1)] *= alpha
            
            output[y1:y2, x1:x2] += patch * weight
            weights[y1:y2, x1:x2] += weight
        
        # Normalize by weights
        weights = np.maximum(weights, 1e-8)
        output = output / weights
        
        return output
    
    def postprocess_image(self, img):
        """
        Post-process a single rendered image
        
        Args:
            img: (H, W, 3) numpy array in [0, 1]
        
        Returns:
            enhanced: (H, W, 3) numpy array in [0, 1]
        """
        H, W, C = img.shape
        
        # For small images, process directly
        if H <= self.patch_size and W <= self.patch_size:
            img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
            img_tensor = img_tensor.to(self.device)
            
            with torch.no_grad():
                enhanced_tensor = self.model(img_tensor)
            
            enhanced = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            return np.clip(enhanced, 0, 1)
        
        # For large images, use patch-based processing
        patches, positions = self._split_into_patches(img)
        enhanced_patches = []
        
        for patch in patches:
            patch_tensor = torch.from_numpy(patch).float().permute(2, 0, 1).unsqueeze(0)
            patch_tensor = patch_tensor.to(self.device)
            
            with torch.no_grad():
                enhanced_patch = self.model(patch_tensor)
            
            enhanced_patch = enhanced_patch.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_patches.append(enhanced_patch)
        
        # Merge patches
        enhanced = self._merge_patches(enhanced_patches, positions, img.shape)
        return np.clip(enhanced, 0, 1)
    
    def postprocess_batch(self, imgs):
        """
        Post-process batch of images
        
        Args:
            imgs: (N, H, W, 3) numpy array in [0, 1]
        
        Returns:
            enhanced: (N, H, W, 3) numpy array in [0, 1]
        """
        enhanced_list = []
        for i in range(imgs.shape[0]):
            enhanced = self.postprocess_image(imgs[i])
            enhanced_list.append(enhanced)
        
        return np.stack(enhanced_list, axis=0)


if __name__ == "__main__":
    # Test Retinexformer module
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Testing Retinexformer Post-processor:")
    print(f"  Device: {device}")
    
    # Create model
    postprocessor = RetinexformerPostprocessor(device=device, patch_size=256, overlap=32)
    
    # Test with random image
    H, W = 400, 500
    test_img = np.random.rand(H, W, 3).astype(np.float32) * 0.6  # Medium brightness
    
    print(f"\nInput image:")
    print(f"  Shape: {test_img.shape}")
    print(f"  Range: [{test_img.min():.3f}, {test_img.max():.3f}]")
    print(f"  Mean brightness: {test_img.mean():.3f}")
    
    # Process
    enhanced = postprocessor.postprocess_image(test_img)
    
    print(f"\nEnhanced image:")
    print(f"  Shape: {enhanced.shape}")
    print(f"  Range: [{enhanced.min():.3f}, {enhanced.max():.3f}]")
    print(f"  Mean brightness: {enhanced.mean():.3f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in postprocessor.model.parameters())
    print(f"\nModel parameters: {total_params:,}")
    
    print("\nRetinexformer Post-processor ready!")
