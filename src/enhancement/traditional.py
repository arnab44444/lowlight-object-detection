"""
Traditional Low-Light Image Enhancement Algorithms:
1. Gamma Correction
2. Contrast Limited Adaptive Histogram Equalization (CLAHE)
3. Multi-Scale Retinex (MSR)
"""

import numpy as np
import cv2

def apply_gamma_correction(image: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """
    Applies non-linear power-law gamma correction:
    V_out = V_in ^ gamma (gamma < 1.0 brightens low-light regions)
    """
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_clahe(image: np.ndarray, clip_limit: float = 3.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Applies CLAHE on the luminance channel in LAB color space to preserve color balance.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def apply_multiscale_retinex(
    image: np.ndarray,
    sigma_list: list = [15, 80, 250],
    dynamic_range_weight: float = 1.0
) -> np.ndarray:
    """
    Applies Multi-Scale Retinex (MSR):
    R_i(x,y) = sum_k w_k * (log(I_i(x,y)) - log(F_k(x,y) * I_i(x,y)))
    """
    img_float = np.float64(image) + 1.0
    retinex = np.zeros_like(img_float)
    weight = 1.0 / len(sigma_list)

    for sigma in sigma_list:
        # Gaussian blur for illumination estimation
        blur = cv2.GaussianBlur(img_float, (0, 0), sigma)
        retinex += weight * (np.log(img_float) - np.log(blur))

    # Normalize back to [0, 255]
    for c in range(3):
        channel = retinex[:, :, c]
        min_val = np.min(channel)
        max_val = np.max(channel)
        if max_val > min_val:
            retinex[:, :, c] = (channel - min_val) / (max_val - min_val) * 255.0
        else:
            retinex[:, :, c] = 128.0

    return np.clip(retinex, 0, 255).astype(np.uint8)

def enhance_traditional(image: np.ndarray, method: str = "clahe") -> np.ndarray:
    """
    Unified entry point for traditional enhancements.
    Supported methods: 'gamma', 'clahe', 'retinex'
    """
    method = method.lower()
    if method == "gamma":
        return apply_gamma_correction(image)
    elif method == "clahe":
        return apply_clahe(image)
    elif method == "retinex":
        return apply_multiscale_retinex(image)
    else:
        raise ValueError(f"Unknown traditional enhancement method: {method}")

