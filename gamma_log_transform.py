# -*- coding: utf-8 -*-
# =========================================================
# Imort Packages
# =========================================================
import cv2
import numpy as np
import os

# ---------------------------------------------------------
# Function for Gamma Transformation
# ---------------------------------------------------------
def gamma_transform(image, gamma):

    # Convert image to float64
    image = image.astype(np.float64)

    # Apply gamma correction
    transformed = 255 * ((image / 255) ** gamma)

    # Clip and convert to uint8
    transformed = np.clip(transformed, 0, 255).astype(np.uint8)

    return transformed

# ---------------------------------------------------------
# Function for Log Transformation
# ---------------------------------------------------------
def log_transform(image, alpha):

    # Convert image to float64
    image = image.astype(np.float64)

    # Apply log transformation
    transformed = (255 * np.log(alpha * image + 1)) / (np.log(255 * alpha + 1))

    # Clip and convert to uint8
    transformed = np.clip(transformed, 0, 255).astype(np.uint8)

    return transformed

# ---------------------------------------------------------
# Main Program
# ---------------------------------------------------------

# Read ROI image
img = cv2.imread('/content/drive/MyDrive/backlit/5/5.jpg')

# Convert BGR to RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Create output folder
os.makedirs('/content/drive/MyDrive/backlit/5', exist_ok=True)

# Gamma and Alpha values
gamma_values = [0.6,0.7,0.8,0.9,1.0]
alpha_values = [0.1,0.2,0.3,0.4,0.5]

# =========================================================
# Gamma Transformation
# =========================================================

for i, gamma in enumerate(gamma_values, start=1):

    g_image = gamma_transform(img_rgb, gamma)

    # Convert RGB to BGR before saving
    save_image = cv2.cvtColor(g_image, cv2.COLOR_RGB2BGR)

    filename = f'/content/drive/MyDrive/backlit/5/gamma/gamma_{i}.jpg'

    cv2.imwrite(filename, save_image)

    print(f'Saved Gamma Image: {filename}')


# =========================================================
# Log Transformation
# =========================================================

for i, alpha in enumerate(alpha_values, start=1):

    l_image = log_transform(img_rgb, alpha)

    # Convert RGB to BGR before saving
    save_image = cv2.cvtColor(l_image, cv2.COLOR_RGB2BGR)

    filename = f'/content/drive/MyDrive/backlit/5/log/log_{i}.jpg'

    cv2.imwrite(filename, save_image)

    print(f'Saved Log Image: {filename}')


print("\nAll transformed images saved successfully.")