"""
Complete Loss Functions Implementation

Implements all 5 loss components from Equation 17:
L = L_M + λ1·L_D + λ2·L_C + λ3·L_R + λ4·L_CA
"""

import torch
import torch.nn.functional as F


def tone_curve(x, eps=1e-4):
    """
    Inverse tone curve φ(x) from Equation 13
    φ(x) = 1/2 - sin(arcsin((1 - 2x) / 3))
    
    This non-linear weighting balances bright and dark regions during training.
    
    Args:
        x: (N, 3) RGB values in [0, 1]
        eps: small constant to avoid numerical issues
    
    Returns:
        weighted: (N, 3) tone-curve weighted values
    """
    x = torch.clamp(x + eps, eps, 1.0 - eps)
    inner = (1.0 - 2.0 * x) / 3.0
    inner = torch.clamp(inner, -1.0 + eps, 1.0 - eps)
    return 0.5 - torch.sin(torch.asin(inner))


def loss_M(pred, target, eps=1e-4):
    """
    Regression loss with tone curve weighting (Eq. 13)
    
    L_M = Σ ||φ(C_pred + ε) - φ(C_target + ε)||^2
    
    Args:
        pred: (N, 3) predicted RGB
        target: (N, 3) ground truth RGB
        eps: numerical stability constant
    
    Returns:
        loss: scalar
    
    Paper reference: Equation 13
    """
    pred_weighted = tone_curve(pred, eps)
    target_weighted = tone_curve(target, eps)
    return torch.mean((pred_weighted - target_weighted) ** 2)


def loss_D(pred, e=0.5):
    """
    Degree loss - encourages average brightness (Eq. 14)
    
    L_D = ||avgpool(C_pred) - e||^2
    
    Guides the model to maintain reasonable overall brightness.
    
    Args:
        pred: (N, 3) predicted RGB
        e: target average brightness (default 0.5)
    
    Returns:
        loss: scalar
    
    Paper reference: Equation 14
    """
    avg_brightness = torch.mean(pred)
    return (avg_brightness - e) ** 2


def loss_C(pred, input_lowlight, e_eta=0.5):
    """
    Contrast loss - preserves relative brightness differences (Eq. 15)
    
    L_C = Σ_(k∈{+1,-1}) (C_pred(r) - C_pred(r+k) - e·η·(C_input(r) - C_input(r+k)))^2
    
    Ensures enhanced images maintain spatial contrast relationship with input.
    For batch of rays, we approximate spatial neighbors with random pairs.
    
    Args:
        pred: (N, 3) enhanced prediction
        input_lowlight: (N, 3) original low-light input
        e_eta: contrast preservation factor (default 0.5)
    
    Returns:
        loss: scalar
    
    Paper reference: Equation 15
    """
    if pred.shape[0] < 2:
        return torch.tensor(0.0, device=pred.device)

    # Random neighbor approximation (for ray-based training)
    indices = torch.randperm(pred.shape[0], device=pred.device)
    pred_shifted = pred[indices]
    input_shifted = input_lowlight[indices]

    # Contrast differences
    pred_diff = pred - pred_shifted
    input_diff = input_lowlight - input_shifted

    # Preserve relative contrast
    loss = torch.mean((pred_diff - e_eta * input_diff) ** 2)

    return loss


def loss_R(pred):
    """
    Color constancy loss - balances RGB channels (Eq. 16)
    
    L_R = Σ_(p,q)∈{(R,G),(G,B),(B,R)} (C_pred_p - C_pred_q)^2
    
    Prevents color cast by encouraging balanced RGB values.
    
    Args:
        pred: (N, 3) predicted RGB
    
    Returns:
        loss: scalar
    
    Paper reference: Equation 16
    """
    R, G, B = pred[..., 0], pred[..., 1], pred[..., 2]

    loss_rg = torch.mean((R - G) ** 2)
    loss_gb = torch.mean((G - B) ** 2)
    loss_br = torch.mean((B - R) ** 2)

    return loss_rg + loss_gb + loss_br


def contrast_aware_loss(pred, target):
    """
    Custom Contrast-Aware Loss from paper Section 3.4 (Eq. 12)
    
    Enhances detail recovery in low-luminance regions by weighting 
    pixel-level MSE with brightness-dependent coefficients:
    
    L_CA = (1/R) × Σ ||C_pred - C_target||^2
    
    Enhanced version: weight dark regions more heavily
    weight = (1 - brightness)
    
    Args:
        pred: (N, 3) predicted RGB
        target: (N, 3) ground truth RGB
    
    Returns:
        loss: scalar contrast-aware loss
    
    Paper reference: Equation 12
    """
    # Calculate target brightness for weighting
    brightness = 0.299 * target[..., 0] + 0.587 * target[..., 1] + 0.114 * target[..., 2]

    # Weight dark regions more (brightness-aware weighting)
    weight = (1.0 - brightness).detach().unsqueeze(-1)  # (N, 1)

    # Weighted MSE
    loss = torch.mean(weight * (pred - target) ** 2)

    return loss


def total_loss(pred, target, input_lowlight, lambda_1, lambda_2, lambda_3, lambda_4):
    """
    Complete LowLight-NeRF loss function (Equation 17)
    
    L = L_M + λ1·L_D + λ2·L_C + λ3·L_R + λ4·L_CA
    
    Args:
        pred: (N, 3) enhanced prediction
        target: (N, 3) ground truth normal-light
        input_lowlight: (N, 3) original low-light input
        lambda_1, lambda_2, lambda_3, lambda_4: loss weights
    
    Returns:
        total_loss: scalar
        loss_dict: dict with individual components for logging
    """
    L_M = loss_M(pred, target)
    L_D = loss_D(pred, e=0.5)
    L_C = loss_C(pred, input_lowlight, e_eta=0.5)
    L_R = loss_R(pred)
    L_CA = contrast_aware_loss(pred, target)

    total = L_M + lambda_1 * L_D + lambda_2 * L_C + lambda_3 * L_R + lambda_4 * L_CA

    loss_dict = {
        'L_M': L_M.item(),
        'L_D': L_D.item(),
        'L_C': L_C.item(),
        'L_R': L_R.item(),
        'L_CA': L_CA.item(),
    }

    return total, loss_dict


if __name__ == "__main__":
    # Test loss functions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create dummy data
    batch_size = 512
    pred = torch.rand(batch_size, 3, device=device)
    target = torch.rand(batch_size, 3, device=device)
    input_low = torch.rand(batch_size, 3, device=device) * 0.5  # Darker input
    
    # Test individual losses
    print("Testing loss functions:")
    print(f"  L_M: {loss_M(pred, target).item():.6f}")
    print(f"  L_D: {loss_D(pred).item():.6f}")
    print(f"  L_C: {loss_C(pred, input_low).item():.6f}")
    print(f"  L_R: {loss_R(pred).item():.6f}")
    print(f"  L_CA: {contrast_aware_loss(pred, target).item():.6f}")
    
    # Test total loss
    total, loss_dict = total_loss(pred, target, input_low, 1e-3, 1e-3, 1e-8, 1e-3)
    print(f"\nTotal loss: {total.item():.6f}")
    print("Loss components:", loss_dict)
    