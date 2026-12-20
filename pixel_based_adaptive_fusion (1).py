import cv2
import numpy as np
import os
from tqdm import tqdm

import cv2
import os
import numpy as np

gamma_folder = "/content/drive/MyDrive/new/gamma"
#log_folder = "/content/drive/MyDrive/new/log"

gamma_paths = sorted([
    os.path.join(gamma_folder, f)
    for f in os.listdir(gamma_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
])

gamma_images = []

for p in gamma_paths:
    img = cv2.imread(p)

    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    gamma_images.append(img)

gamma_images = np.array(gamma_images)

print("Gamma images loaded:", gamma_images.shape)

import cv2
import numpy as np

def laplacian_response(img):
    gray = np.mean(img, axis=2)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return np.abs(lap)

def brightness(img, sigma=0.25):
    gray = np.mean(img, axis=2)

    return np.exp(-((gray - 0.75)**2) / (2 * sigma**2))

def quality_map(img):
    E = laplacian_response(img)
    B = brightness(img)

    Q = E + B
    return Q

def compute_quality_maps(images):
    Q_all = []

    for img in images:
        Q_all.append(quality_map(img))

    Q_all = np.array(Q_all)  # (N,H,W)

    return Q_all

def compute_weights(Q_all):

    weights = Q_all / (np.sum(Q_all, axis=0, keepdims=True) + 1e-8)

    return weights

def fuse_images(images, weights):

    fused = np.zeros_like(images[0])

    for i in range(len(images)):

        w = np.expand_dims(weights[i], axis=2)

        fused += images[i] * w

    return np.clip(fused, 0, 1)

def adaptive_fusion(gamma_images):

    # 1. quality maps
    Q_all = compute_quality_maps(gamma_images)

    # 2. weights
    weights = compute_weights(Q_all)

    # 3. fusion
    fused = fuse_images(gamma_images, weights)

    return fused, weights

gamma_fused_image, weight_maps_gamma = adaptive_fusion(gamma_images)

cv2.imwrite(
    "/content/fused_gamma_result.png",
    cv2.cvtColor((gamma_fused_image*255).astype(np.uint8),
                 cv2.COLOR_RGB2BGR)
)

import cv2
import os
import numpy as np

#gamma_folder = "/content/drive/MyDrive/new/gamma"
log_folder = "/content/drive/MyDrive/new/log"

log_paths = sorted([
    os.path.join(log_folder, f)
    for f in os.listdir(log_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
])

log_images = []

for p in log_paths:
    img = cv2.imread(p)

    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    log_images.append(img)

log_images = np.array(log_images)

print("Log images loaded:", log_images.shape)

log_fused_image, weight_maps_log = adaptive_fusion(log_images)

cv2.imwrite(
    "/content/fused_log_result.png",
    cv2.cvtColor((log_fused_image*255).astype(np.uint8),
                 cv2.COLOR_RGB2BGR)
)

def build_gaussian_pyramid(img, levels=5):
    gp = [img.astype(np.float32)]

    for _ in range(levels):
        img = cv2.pyrDown(img)
        gp.append(img)

    return gp

def build_laplacian_pyramid(img, levels=5):

    gp = build_gaussian_pyramid(img, levels)

    lp = []

    for i in range(levels):

        size = (gp[i].shape[1], gp[i].shape[0])

        up = cv2.pyrUp(gp[i+1], dstsize=size)

        lp.append(gp[i] - up)

    lp.append(gp[-1])

    return gp, lp

def local_entropy(img, ksize=9):

    if img.ndim == 3:
        gray = cv2.cvtColor((img*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (img*255).astype(np.uint8)

    pad = ksize // 2
    padded = np.pad(gray, pad, mode='reflect')

    H, W = gray.shape

    entropy = np.zeros((H,W), dtype=np.float32)

    for i in range(H):
        for j in range(W):

            patch = padded[i:i+ksize, j:j+ksize]

            hist = np.bincount(patch.ravel(), minlength=256)

            p = hist / np.sum(hist)

            p = p[p>0]

            entropy[i,j] = -np.sum(p*np.log2(p))

    return entropy

def local_std(img, ksize=9):

    if img.ndim == 3:
        gray = np.mean(img, axis=2)
    else:
        gray = img

    mean = cv2.blur(gray,(ksize,ksize))

    mean2 = cv2.blur(gray**2,(ksize,ksize))

    std = np.sqrt(np.maximum(mean2 - mean**2,0))

    return std

def compute_weights(img_gamma,
                    img_log,
                    alpha=0.5,
                    beta=0.5):

    H_gamma = local_entropy(img_gamma)
    H_log = local_entropy(img_log)

    S_gamma = local_std(img_gamma)
    S_log = local_std(img_log)

    W_gamma = alpha*H_gamma + beta*S_gamma
    W_log = alpha*H_log + beta*S_log

    W_gamma = W_gamma/(W_gamma + W_log + 1e-8)

    return W_gamma

levels = 5

G_gamma, L_gamma = build_laplacian_pyramid(gamma_fused_image, levels)

G_log, L_log = build_laplacian_pyramid(log_fused_image, levels)

fused_pyramid = []

for k in range(levels+1):

    # Compute weight map from Gaussian level
    W = compute_weights(G_gamma[k],
                        G_log[k],
                        alpha=0.5,
                        beta=0.5)

    W = np.expand_dims(W,axis=2)

    fused = W*L_gamma[k] + (1-W)*L_log[k]

    fused_pyramid.append(fused)

def reconstruct_pyramid(lp):

    img = lp[-1]

    for i in range(len(lp)-2,-1,-1):

        size = (lp[i].shape[1],lp[i].shape[0])

        img = cv2.pyrUp(img,dstsize=size)

        img = img + lp[i]

    return np.clip(img,0,1)

final_image = reconstruct_pyramid(fused_pyramid)

cv2.imwrite(
    "Adaptive_Fused.png",
    cv2.cvtColor((final_image * 255).astype(np.uint8),
                 cv2.COLOR_RGB2BGR)
)

"""**ROI Mask**"""

mask = cv2.imread("/content/drive/MyDrive/new/binary_image.png")

# Apply the condition
final_image = np.where(mask, 255, final_image)

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
plt.imshow(final_image)
plt.title("Final Image")
plt.axis("off")
plt.show()

# Read ROI mask as grayscale
mask = cv2.imread('/content/drive/MyDrive/new/binary_image.png',cv2.IMREAD_GRAYSCALE)

!pip install piq

!pip install pyiqa

print("Data type :", final_image.dtype)
print("Shape     :", final_image.shape)
print("Minimum   :", np.min(final_image))
print("Maximum   :", np.max(final_image))

img = (final_image * 255).astype(np.uint8)

print("Data type :", img.dtype)
print("Shape     :", img.shape)
print("Minimum   :", np.min(img))
print("Maximum   :", np.max(img))

gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

print("Data type :", gray.dtype)
print("Shape     :", gray.shape)
print("Minimum   :", np.min(gray))
print("Maximum   :", np.max(gray))

mask = cv2.imread('/content/drive/MyDrive/new/binary_image.png',cv2.IMREAD_GRAYSCALE)

print("Data type :", mask.dtype)
print("Shape     :", mask.shape)
print("Minimum   :", np.min(mask))
print("Maximum   :", np.max(mask))

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
plt.imshow(mask,cmap='gray')
plt.title("MASK")
plt.axis("off")
plt.show()

gray_roi = gray[mask == 0]

print("Data type :", gray_roi.dtype)
print("Shape     :", gray_roi.shape)
print("Minimum   :", np.min(gray_roi))
print("Maximum   :", np.max(gray_roi))

from skimage.measure import shannon_entropy
entropy_roi = shannon_entropy(gray_roi)
print("ROI Entropy:", entropy_roi)

brightness_val = np.mean(gray_roi)
print("Brightness:", brightness_val)

contrast_val = np.std(gray_roi)
print("Contrast:", contrast_val)

import cv2
import numpy as np
from skimage.measure import shannon_entropy
img = (final_image * 255).astype(np.uint8)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
mask = cv2.imread('/content/drive/MyDrive/new/binary_image.png',cv2.IMREAD_GRAYSCALE)
# Extract ROI pixels (mask == 0)
# =====================================================
gray_roi = gray[mask == 0]

# =====================================================
# Compute Shannon Entropy
# =====================================================
entropy_roi = shannon_entropy(gray_roi)

print("ROI Pixels :", gray_roi.size)
print("ROI Entropy:", entropy_roi)

print("Data type :", final_image.dtype)
print("Shape     :", final_image.shape)
print("Minimum   :", np.min(final_image))
print("Maximum   :", np.max(final_image))

import cv2
import numpy as np
import torch
import pyiqa
from skimage.measure import shannon_entropy

# =====================================================
# IMAGE PREPARATION
# =====================================================
img = (final_image * 255).astype(np.uint8)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
gray_norm = gray / 255.0

# ROI mask
roi = (mask < 255)

gray_roi = gray[roi]
gray_roi_norm = gray_norm[roi]

# =====================================================
# 1. ENTROPY (ROI)
# =====================================================
entropy_val = shannon_entropy(gray_roi.astype(np.uint8))

# =====================================================
# 2. GAUSSIAN BRIGHTNESS (ROI)
# =====================================================
sigma = np.std(gray_roi_norm) + 1e-8

#brightness_map = np.exp(-((gray_norm - 0.5)**2) / (2 * sigma**2))
#brightness_val = np.mean(brightness_map[roi])
brightness_val = np.mean(gray[roi])

# =====================================================
# 3. CONTRAST (STD ROI)
# =====================================================
contrast_val = np.std(gray_roi)

# =====================================================
# 4. AVERAGE GRADIENT (ROI)
# =====================================================
gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

grad = np.sqrt(gx**2 + gy**2)
avg_gradient = np.mean(grad[roi])

# =====================================================
# 5. SNR (LAPLACIAN NOISE MODEL)
# =====================================================
lap = cv2.Laplacian(gray, cv2.CV_32F)

signal = np.mean(gray_roi)
noise = np.std(lap[roi])

snr = signal / (noise + 1e-8)
snr_db = 20 * np.log10(snr + 1e-8)


# =====================================================
# PRINT RESULTS
# =====================================================
print("="*60)
print("ROI BASED METRICS")
print("="*60)
print(f"Entropy        : {entropy_val:.4f}")
print(f"Brightness     : {brightness_val:.4f}")
print(f"Contrast       : {contrast_val:.4f}")
print(f"Avg Gradient   : {avg_gradient:.4f}")
print(f"SNR            : {snr:.4f}")
print(f"SNR (dB)       : {snr_db:.4f}")

print("\n"+"="*60)
print("FULL IMAGE IQA (NO-REFERENCE)")
print("="*60)
print(f"NIQE           : {niqe_val:.4f} (↓ better)")
print("="*60)