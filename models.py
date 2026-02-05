"""
NeRF Model Architecture with Concealing Fields
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoder:
    """
    Positional encoding from NeRF paper (Mildenhall et al.)
    γ(p) = (sin(2^0·π·p), cos(2^0·π·p), ..., sin(2^(L-1)·π·p), cos(2^(L-1)·π·p))
    """
    def __init__(self, input_dims=3, num_freqs=8, include_input=True):
        self.input_dims = input_dims
        self.num_freqs = num_freqs
        self.include_input = include_input

        # Frequency bands: [2^0, 2^1, ..., 2^(L-1)]
        self.freq_bands = 2.0 ** torch.linspace(0, num_freqs - 1, num_freqs)

        # Output dimension
        self.out_dim = 0
        if include_input:
            self.out_dim += input_dims
        self.out_dim += input_dims * 2 * num_freqs  # sin + cos for each frequency

    def __call__(self, x):
        """
        Args:
            x: (N, input_dims) tensor
        Returns:
            encoded: (N, out_dim) tensor
        """
        out = []

        if self.include_input:
            out.append(x)

        for freq in self.freq_bands.to(x.device):
            out.append(torch.sin(x * freq))
            out.append(torch.cos(x * freq))

        return torch.cat(out, dim=-1)


def get_embedder(multires=8, input_dims=3):
    """
    Factory function for creating embedder
    
    Args:
        multires: number of frequency bands (L in the paper)
        input_dims: input dimensionality (3 for positions, 3 for directions)
    
    Returns:
        embedder: PositionalEncoder instance
        out_dim: output dimensionality
    """
    embedder = PositionalEncoder(input_dims=input_dims, num_freqs=multires)
    return embedder, embedder.out_dim


class NeRF(nn.Module):
    """
    Neural Radiance Field with Local Concealing Field
    
    Architecture from Aleth-NeRF (our baseline):
    - MLP outputs: (rgb, σ, Ω)
    - rgb: color in [0,1]
    - σ: volume density
    - Ω: local concealing field in [0,1] (Eq. 3)
    
    Paper citation: "Aleth-NeRF: Low-light Condition View Synthesis with Concealing Fields"
    """

    def __init__(self, D=6, W=128, input_ch=51, input_ch_views=27, skips=[4]):
        """
        Args:
            D: network depth (number of layers)
            W: network width (hidden layer size)
            input_ch: input channels for position encoding
            input_ch_views: input channels for view direction encoding
            skips: layers to add skip connections
        """
        super().__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.input_ch_views = input_ch_views
        self.skips = skips

        # Position encoding branch
        self.pts_linears = nn.ModuleList([nn.Linear(input_ch, W)])
        for i in range(1, D):
            in_ch = W + input_ch if i in skips else W
            self.pts_linears.append(nn.Linear(in_ch, W))

        # Output heads
        self.alpha_linear = nn.Linear(W, 1)  # Density σ
        self.omega_linear = nn.Linear(W, 1)  # Local concealing field Ω (Eq. 3)

        # View-dependent color branch
        self.feature_linear = nn.Linear(W, W)
        self.view_linear = nn.Linear(W + input_ch_views, W // 2)
        self.rgb_linear = nn.Linear(W // 2, 3)

    def forward(self, x):
        """
        Args:
            x: (N, input_ch + input_ch_views) - concatenated position and view encodings

        Returns:
            output: (N, 5) - [R, G, B, σ, Ω]
        """
        input_pts, input_views = torch.split(
            x, [self.input_ch, self.input_ch_views], dim=-1
        )

        # Position branch with skip connections
        h = input_pts
        for i, layer in enumerate(self.pts_linears):
            if i in self.skips and i > 0:
                h = torch.cat([input_pts, h], dim=-1)
            h = F.relu(layer(h))

        # Density and concealing field
        sigma = self.alpha_linear(h)  # (N, 1)
        omega = torch.sigmoid(self.omega_linear(h))  # (N, 1) in [0,1]

        # View-dependent color
        feat = self.feature_linear(h)
        h = torch.cat([feat, input_views], dim=-1)
        h = F.relu(self.view_linear(h))
        rgb = torch.sigmoid(self.rgb_linear(h))  # (N, 3) in [0,1]

        # Output: [rgb(3), sigma(1), omega(1)] = 5 channels
        return torch.cat([rgb, sigma, omega], dim=-1)


if __name__ == "__main__":
    # Test model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create embedders
    embed_xyz, ch_xyz = get_embedder(multires=8, input_dims=3)
    embed_dir, ch_dir = get_embedder(multires=4, input_dims=3)
    
    print(f"Position encoder output dim: {ch_xyz}")
    print(f"Direction encoder output dim: {ch_dir}")
    
    # Create model
    model = NeRF(D=6, W=128, input_ch=ch_xyz, input_ch_views=ch_dir).to(device)
    
    # Test forward pass
    batch_size = 1024
    pts = torch.randn(batch_size, 3, device=device)
    dirs = torch.randn(batch_size, 3, device=device)
    
    pts_encoded = embed_xyz(pts)
    dirs_encoded = embed_dir(dirs)
    x = torch.cat([pts_encoded, dirs_encoded], dim=-1)
    
    output = model(x)
    
    print(f"\nModel test:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output format: [R, G, B, σ, Ω]")
    print(f"  RGB range: [{output[:, :3].min():.3f}, {output[:, :3].max():.3f}]")
    print(f"  Omega range: [{output[:, 4].min():.3f}, {output[:, 4].max():.3f}]")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")