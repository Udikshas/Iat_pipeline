"""
Volume Rendering with Concealing Fields
"""

import torch
import torch.nn.functional as F


def volume_rendering_with_concealing(raw, z_vals, rays_d, theta_G):
    """
    Volume rendering with local (Ω) and global (θ_G) concealing fields
    
    Modified transmittance (Eq. 4):
        T̂(r_j) = exp(-Σ σ·δ) × Π (Ω·θ_G)
    
    Final color (Eq. 5):
        Ĉ(r) = Σ [ T̂ · (1 - exp(-σ·δ)) · c ]
    
    Args:
        raw: (n_rays, n_samples, 5) -> [R, G, B, σ, Ω]
        z_vals: (n_rays, n_samples) depth values
        rays_d: (n_rays, 3) ray directions
        theta_G: scalar global concealing field
    
    Returns:
        rgb_map: (n_rays, 3) rendered color
        weights: (n_rays, n_samples) alpha compositing weights
    """
    rgb = raw[..., :3]    # (n_rays, n_samples, 3)
    sigma = raw[..., 3]   # (n_rays, n_samples)
    omega = raw[..., 4]   # (n_rays, n_samples)

    # Calculate distances between samples
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    dists = torch.cat(
        [dists, torch.full_like(dists[..., :1], 1e10)],
        dim=-1
    )
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)

    # Alpha (opacity) from density
    alpha = 1.0 - torch.exp(-F.relu(sigma) * dists)

    # Standard transmittance (no occlusion)
    T_std = torch.cumprod(
        torch.cat(
            [torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10],
            dim=-1
        ),
        dim=-1
    )[..., :-1]

    # Concealing field transmittance (Eq. 4)
    omega_eff = omega * theta_G
    T_occ = torch.cumprod(
        torch.cat(
            [torch.ones_like(omega_eff[..., :1]), omega_eff + 1e-10],
            dim=-1
        ),
        dim=-1
    )[..., :-1]

    # Combined weights
    weights = alpha * T_std * T_occ  # (n_rays, n_samples)

    # Rendered color (Eq. 5)
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)  # (n_rays, 3)

    return rgb_map, weights


def sample_pdf(bins, weights, n_samples):
    """
    Importance sampling based on coarse weights (NeRF hierarchical sampling)
    
    Args:
        bins: (n_rays, n_coarse-1) bin edges
        weights: (n_rays, n_coarse) alpha compositing weights
        n_samples: number of fine samples
    
    Returns:
        samples: (n_rays, n_samples) sampled depths
    """
    weights = weights + 1e-5
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)

    # Uniform samples
    u = torch.rand(
        list(cdf.shape[:-1]) + [n_samples],
        device=weights.device
    )

    # Invert CDF
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp(inds - 1, min=0)
    above = torch.clamp(inds, max=cdf.shape[-1] - 1)
    inds_g = torch.stack([below, above], dim=-1)

    cdf_g = torch.gather(
        cdf.unsqueeze(-2).expand(*inds_g.shape[:-1], cdf.shape[-1]),
        -1,
        inds_g
    )
    bins_g = torch.gather(
        bins.unsqueeze(-2).expand(*inds_g.shape[:-1], bins.shape[-1]),
        -1,
        inds_g
    )

    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom

    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
    return samples


def run_network(pts, viewdirs, model, embed_xyz, embed_dir, netchunk=16384):
    """
    Query NeRF network in chunks to avoid OOM
    
    Args:
        pts: (n_rays, n_samples, 3) 3D points
        viewdirs: (n_rays, 3) view directions
        model: NeRF model
        embed_xyz: position encoder
        embed_dir: direction encoder
        netchunk: chunk size
    
    Returns:
        outputs: (n_rays, n_samples, 5) [R, G, B, σ, Ω]
    """
    pts_flat = pts.reshape(-1, 3)
    embedded_pts = embed_xyz(pts_flat)

    if viewdirs is not None:
        viewdirs = viewdirs[:, None, :].expand(pts.shape)
        viewdirs_flat = viewdirs.reshape(-1, 3)
        embedded_dirs = embed_dir(viewdirs_flat)
        embedded = torch.cat([embedded_pts, embedded_dirs], dim=-1)
    else:
        embedded = embedded_pts

    # Process in chunks
    outputs = []
    for i in range(0, embedded.shape[0], netchunk):
        outputs.append(model(embedded[i:i + netchunk]))

    outputs = torch.cat(outputs, dim=0)
    outputs = outputs.reshape(list(pts.shape[:-1]) + [outputs.shape[-1]])

    return outputs


def render_rays(rays_o, rays_d, viewdirs, model_coarse, model_fine, embed_xyz, embed_dir,
                N_samples, N_importance, near, far, theta_G, netchunk):
    """
    Complete hierarchical volume rendering (coarse + fine)
    
    Args:
        rays_o: (N_rays, 3) ray origins
        rays_d: (N_rays, 3) ray directions
        viewdirs: (N_rays, 3) normalized view directions
        model_coarse, model_fine: NeRF models
        embed_xyz, embed_dir: encoders
        N_samples: number of coarse samples
        N_importance: number of fine samples
        near, far: depth bounds
        theta_G: global concealing field
        netchunk: network chunk size
    
    Returns:
        rgb_map: (N_rays, 3) final rendered color
    """
    n_rays = rays_o.shape[0]

    # Coarse sampling
    t_vals = torch.linspace(0.0, 1.0, steps=N_samples, device=rays_o.device)
    z_vals = near * (1.0 - t_vals) + far * t_vals
    z_vals = z_vals.expand((n_rays, N_samples))

    # Add noise to prevent aliasing
    mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
    upper = torch.cat((mids, z_vals[..., -1:]), dim=-1)
    lower = torch.cat((z_vals[..., :1], mids), dim=-1)
    t_rand = torch.rand(z_vals.shape, device=z_vals.device)
    z_vals = lower + (upper - lower) * t_rand

    # Query coarse network
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[:, :, None]
    raw_coarse = run_network(pts, viewdirs, model_coarse, embed_xyz, embed_dir, netchunk)
    rgb_map, weights = volume_rendering_with_concealing(raw_coarse, z_vals, rays_d, theta_G)

    # Fine sampling (if enabled)
    if N_importance > 0:
        z_vals_mid = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        z_samples = sample_pdf(z_vals_mid, weights[..., 1:-1], N_importance)
        z_vals_fine, _ = torch.sort(torch.cat([z_vals, z_samples], dim=-1), dim=-1)

        # Query fine network
        pts_fine = rays_o[:, None, :] + rays_d[:, None, :] * z_vals_fine[:, :, None]
        raw_fine = run_network(pts_fine, viewdirs, model_fine, embed_xyz, embed_dir, netchunk)
        rgb_map, _ = volume_rendering_with_concealing(raw_fine, z_vals_fine, rays_d, theta_G)

    return rgb_map


if __name__ == "__main__":
    print("Rendering module loaded successfully")
    print("Functions available:")
    print("  - volume_rendering_with_concealing")
    print("  - sample_pdf")
    print("  - run_network")
    print("  - render_rays")