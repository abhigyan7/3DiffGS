import numpy as np
import torch
from einops import rearrange
from torch import Tensor


# A should be GT, B should be predicted
def compute_optimal_alignment(A: Tensor, B: Tensor):
    """
    Compute the optimal scale s, rotation R, and translation t that minimizes:
    || A - (s * B @ R + T) || ^ 2

    Reference: Umeyama (TPAMI 91)

    Args:
        A (torch.Tensor): (N, 3).
        B (torch.Tensor): (N, 3).

    Returns:
        s (float): scale.
        R (torch.Tensor): rotation matrix (3, 3).
        t (torch.Tensor): translation (3,).
    """
    A_bar = A.mean(0)
    B_bar = B.mean(0)
    # normally with R @ B, this would be A @ B.T
    H = (B - B_bar).T @ (A - A_bar)
    U, S, Vh = torch.linalg.svd(H, full_matrices=True)
    s = torch.linalg.det(U @ Vh)
    S_prime = torch.diag(torch.tensor([1, 1, torch.sign(s)], device=A.device))
    variance = torch.sum((B - B_bar) ** 2)
    scale = 1 / variance * torch.trace(torch.diag(S) @ S_prime)
    R = U @ S_prime @ Vh
    t = A_bar - scale * B_bar @ R

    A_hat = scale * B @ R + t
    return A_hat, scale, R, t


def compute_translation_error(T_pred, T_gt, scene_scale=1.0, return_sRT=False):
    cc_gt = T_gt
    cc_pred = T_pred
    A_hat, s, R, t = compute_optimal_alignment(cc_gt, cc_pred)
    norm = torch.linalg.norm(cc_gt - A_hat, dim=1) / scene_scale
    norms = np.ndarray.tolist(norm.detach().cpu().numpy())
    if return_sRT:
        return norms, A_hat, (s,R,t)
    return norms, A_hat


def get_permutations(num_images):
    if num_images == 1:
        # this is a hack to make test_step work with num_images=1
        return [(0, 0)]
    permutations = []
    for i in range(0, num_images):
        for j in range(0, num_images):
            if i != j:
                permutations.append((j, i))
    return permutations


def compute_pairwise_rotations(rotations):
    num_frames = rotations.shape[-3]
    R_pred_rel = []
    permutations = get_permutations(num_frames)
    for i, j in permutations:
        R_pred_rel.append(rotations[i] @ rotations[j].T)
    R_pred_rel = torch.stack(R_pred_rel)
    return R_pred_rel


def compute_angular_error(rotation1: torch.tensor, rotation2: torch.tensor):
    rotation1 = rearrange(rotation1, "b x y -> b y x")
    R_rel = torch.bmm(rotation2, rotation1)
    # R_rel = einsum(rotation2, rotation1, "bij,bjk->bik")
    trace = torch.einsum("...ii", R_rel)
    t = (trace - 1) / 2
    theta = torch.arccos(torch.clip(t, -1, 1)).cpu().numpy()
    return np.ndarray.tolist(theta * 180 / torch.pi)
