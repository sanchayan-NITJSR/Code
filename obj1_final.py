import os
import cv2
import numpy as np
from scipy.ndimage import laplace
from skimage.measure import shannon_entropy
import torch
import pyiqa

# ============================================================
# Load NIQE Metric
# ============================================================

niqe_metric = pyiqa.create_metric('niqe')

# ============================================================
# Load Images
# ============================================================

def load_images(folder):

    images = []

    for fname in sorted(os.listdir(folder)):

        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):

            path = os.path.join(folder, fname)
            img = cv2.imread(path)

            if img is None:
                continue

            img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            images.append(img)

    return images

# ============================================================
# Weight Map
# ============================================================

def entropy_brightness_map(img_rgb,sigma=0.25):

    # --------------------------------------------------------
    # Convert to grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor((img_rgb * 255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # --------------------------------------------------------
    # Laplacian Entropy
    #
    # E_i(x,y)=|f'' * I_i(x,y)| + epsilon
    # --------------------------------------------------------

    entropy_map = np.abs(laplace(gray)) + 1e-8
    entropy_map = (entropy_map - np.min(entropy_map)) / (np.max(entropy_map) - np.min(entropy_map) + 1e-8)

    # --------------------------------------------------------
    # Brightness Measure
    #
    # B_i(x,y)=exp(-(I-0.5)^2/(2*sigma^2))
    # --------------------------------------------------------

    brightness_map = np.exp(-((gray - 0.75) ** 2) / (2 * sigma ** 2)) + 1e-8
    brightness_map = (brightness_map - np.min(brightness_map)) / (np.max(brightness_map) - np.min(brightness_map) + 1e-8)

    # --------------------------------------------------------
    # Quality Map
    #
    # Q_i(x,y)=E_i(x,y)+B_i(x,y)
    # --------------------------------------------------------

    quality_map = (0.5 * entropy_map + 0.5 * brightness_map) + 1e-7

    return quality_map

# ============================================================
# Normalize Weight Maps
# ============================================================

def normalize_weights(weight_maps):

    stack = np.stack(weight_maps,axis=0)
    norm = np.sum(stack,axis=0) + 1e-8
    normalized = []

    for w in stack:

        normalized.append(w / norm)

    return normalized

# ============================================================
# Weighted Fusion
# ============================================================

def fuse_images(images,weight_maps):

    fused = np.zeros_like(images[0],dtype=np.float32)

    for i in range(len(images)):

        for c in range(3):

            fused[:, :, c] += (images[i][:, :, c] * weight_maps[i])

    return np.clip(fused,0,1)

# ============================================================
# Whole Image Fusion
# ============================================================

def apply_full_image_fusion(images,sigma=0.25):

    weight_maps = []

    for img in images:

        qmap = entropy_brightness_map(img,sigma=sigma)
        weight_maps.append(qmap)

    norm_weights = normalize_weights(weight_maps)
    fused = fuse_images(images,norm_weights)

    return np.clip(fused,0,1)

# ============================================================
# Laplacian Pyramid Blending
# ============================================================

def laplacian_pyramid_blending(img1,img2,levels=5):

    assert img1.shape == img2.shape, \
        "Input images must have same dimensions"

    # --------------------------------------------------------
    # Gaussian Pyramids
    # --------------------------------------------------------

    gp1 = [img1]
    gp2 = [img2]

    for i in range(levels):

        gp1.append(cv2.pyrDown(gp1[-1]))
        gp2.append(cv2.pyrDown(gp2[-1]))

    # --------------------------------------------------------
    # Laplacian Pyramids
    # --------------------------------------------------------

    lp1 = []
    lp2 = []

    for i in range(levels):

        size = (gp1[i].shape[1],gp1[i].shape[0])

        ge1 = cv2.pyrUp(gp1[i + 1],dstsize=size)
        ge2 = cv2.pyrUp(gp2[i + 1],dstsize=size)

        lp1.append(gp1[i] - ge1)
        lp2.append(gp2[i] - ge2)

    lp1.append(gp1[-1])
    lp2.append(gp2[-1])

    # --------------------------------------------------------
    # Fuse Pyramid
    # --------------------------------------------------------

    fused_pyramid = []

    for l1, l2 in zip(lp1, lp2):

        fused_level = (0.2 * l1 + 0.8 * l2)
        fused_pyramid.append(fused_level)

    # --------------------------------------------------------
    # Reconstruct
    # --------------------------------------------------------

    fused = fused_pyramid[-1]

    for i in range(levels - 1, -1, -1):

        size = (fused_pyramid[i].shape[1],fused_pyramid[i].shape[0])

        fused = cv2.pyrUp(fused,dstsize=size)
        fused = fused + fused_pyramid[i]

    fused = cv2.resize(fused,(img1.shape[1],img1.shape[0]),interpolation=cv2.INTER_LINEAR)

    return np.clip(fused,0,1)

# ============================================================
# Evaluation Metrics
# ============================================================

def evaluate_metrics(image):

    gray = cv2.cvtColor((image * 255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    entropy_val = np.mean([shannon_entropy(image[:, :, c])for c in range(3)])

    # --------------------------------------------------------
    # Contrast
    # --------------------------------------------------------

    contrast_rgb = np.std(image)
    contrast_gray = np.std(gray)

    # --------------------------------------------------------
    # Brightness
    # --------------------------------------------------------

    brightness = np.mean(gray)

    # --------------------------------------------------------
    # SNR
    # --------------------------------------------------------

    snr_val = 20 * np.log10(np.mean(image) / (np.std(image - np.mean(image)) + 1e-8))

    # --------------------------------------------------------
    # NIQE
    # --------------------------------------------------------

    with torch.no_grad():

        img_uint8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        img_torch = torch.from_numpy(img_uint8).permute(2,0,1).unsqueeze(0).float() / 255.0
        niqe_val = niqe_metric(img_torch).item()

    return (
        entropy_val,
        contrast_rgb,
        contrast_gray,
        brightness,
        snr_val,
        niqe_val
    )

# ============================================================
# Main Fusion Pipeline
# ============================================================

def run_dual_full_fusion(gamma_dir,log_dir,out_gamma,out_log,out_fused,sigma=0.25,pyramid_levels=4):

    # --------------------------------------------------------
    # Load Images
    # --------------------------------------------------------

    gamma_images = load_images(gamma_dir)
    log_images = load_images(log_dir)

    print(f"Loaded {len(gamma_images)} gamma images")
    print(f"Loaded {len(log_images)} log images")

    # --------------------------------------------------------
    # Gamma Fusion
    # --------------------------------------------------------

    fused_gamma = apply_full_image_fusion(gamma_images,sigma=sigma)

    # --------------------------------------------------------
    # Log Fusion
    # --------------------------------------------------------

    fused_log = apply_full_image_fusion(log_images,sigma=sigma)

    # --------------------------------------------------------
    # Save Intermediate Outputs
    # --------------------------------------------------------

    cv2.imwrite(out_gamma,cv2.cvtColor((fused_gamma * 255).astype(np.uint8),cv2.COLOR_RGB2BGR))
    cv2.imwrite(out_log,cv2.cvtColor((fused_log * 255).astype(np.uint8),cv2.COLOR_RGB2BGR))

    # --------------------------------------------------------
    # Final Fusion
    # --------------------------------------------------------

    final_fused = laplacian_pyramid_blending(fused_gamma,fused_log,levels=pyramid_levels)


    # --------------------------------------------------------
    # Save Final Output
    # --------------------------------------------------------

    cv2.imwrite(out_fused,cv2.cvtColor((final_fused * 255).astype(np.uint8),cv2.COLOR_RGB2BGR))

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    (
        entropy,
        contrast_rgb,
        contrast_gray,
        brightness,
        snr,
        niqe
    ) = evaluate_metrics(final_fused)

    print("\n===================================")
    print("FINAL FUSION METRICS")
    print("===================================")

    print(f"Entropy         : {entropy:.4f}")
    print(f"Contrast (RGB)  : {contrast_rgb:.4f}")
    print(f"Contrast (Gray) : {contrast_gray:.4f}")
    print(f"Brightness      : {brightness:.4f}")
    print(f"SNR (dB)        : {snr:.2f}")
    print(f"NIQE            : {niqe:.4f}")
    return final_fused

# ============================================================
# RUN
# ============================================================

final_result = run_dual_full_fusion(
    gamma_dir='/content/drive/MyDrive/obj1_test_dataset/image1/gamma',
    log_dir='/content/drive/MyDrive/obj1_test_dataset/image1/log',
    out_gamma='fused_gamma.png',
    out_log='fused_log.png',
    out_fused='final_fused.png',
    sigma=0.25,
    pyramid_levels=2
)

import cv2
import numpy as np
from skimage.measure import shannon_entropy
import torch
import pyiqa

# ============================================================
# Read Image
# ============================================================

img = (final_result * 255).astype(np.uint8)

# Gray image
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# ============================================================
# Read ROI Mask
# ROI = mask == 0
# ============================================================

mask = cv2.imread('/content/drive/MyDrive/obj1_test_dataset/image1/1_roi.png',
                  cv2.IMREAD_GRAYSCALE)

roi = (mask == 255)

# ============================================================
# ROI Pixels
# ============================================================

gray_roi = gray[roi]

# ============================================================
# ROI Image (for NIQE/BRISQUE/TOPIQ)
# ============================================================

roi_img = img.copy()

# Make background black
#roi_img[~roi] = 0

# ============================================================
# Entropy
# ============================================================

entropy_roi = shannon_entropy(gray_roi)

# ============================================================
# Brightness
# ============================================================

brightness_val = np.mean(gray_roi)

# ============================================================
# Contrast
# ============================================================

contrast_val = np.std(gray_roi)

# ============================================================
# Average Gradient
# ============================================================

gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, 3)
gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, 3)

gradient = np.sqrt(gx**2 + gy**2)

average_gradient = np.mean(gradient[roi])

# ============================================================
# Convert ROI image to Tensor
# ============================================================

roi_tensor = (
    torch.from_numpy(roi_img)
    .permute(2,0,1)
    .unsqueeze(0)
    .float()/255.
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
roi_tensor = roi_tensor.to(device)

# ============================================================
# NIQE
# ============================================================

niqe_metric = pyiqa.create_metric('niqe').to(device)
niqe = niqe_metric(roi_tensor).item()

# ============================================================
# SNR (dB)
# ============================================================
snr = brightness_val / niqe
snr_db = 20*np.log10(snr + 1e-8)

# ============================================================
# Display
# ============================================================

print("="*60)
print("ROI IMAGE QUALITY METRICS")
print("="*60)

print(f"ROI Pixels         : {gray_roi.size}")
print(f"Entropy            : {entropy_roi:.4f}")
print(f"Brightness         : {brightness_val:.4f}")
print(f"Contrast           : {contrast_val:.4f}")
print(f"Average Gradient   : {average_gradient:.4f}")
print(f"SNR                : {snr:.4f}")
print(f"SNR (dB)           : {snr_db:.4f}")

print("="*60)