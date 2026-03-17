import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def rgb_to_gray(img_np):
    """
    Convert RGB image to grayscale using NTSC weights
    """
    alpha = 0.2989
    beta = 0.5870
    gamma = 0.1140

    r_channel = alpha * img_np[:, :, 0]
    g_channel = beta * img_np[:, :, 1]
    b_channel = gamma * img_np[:, :, 2]

    grayImg = r_channel + g_channel + b_channel
    return r_channel, g_channel, b_channel, grayImg


def get_gray_intensity(grayImg, i, j):
    """
    Return gray intensity at location (i, j)
    """
    if i < 0 or i >= grayImg.shape[0] or j < 0 or j >= grayImg.shape[1]:
        raise ValueError("Pixel location is outside the image bounds.")
    return grayImg[i, j]


# Read image
img = Image.open('lnk.jpeg').convert('RGB')
img_np = np.array(img, dtype=np.float32)

# Process image
r_channel, g_channel, b_channel, grayImg = rgb_to_gray(img_np)

# Example: access intensity at location (100, 150)
i = 100
j = 150
intensity = get_gray_intensity(grayImg, i, j)
print(f"Gray intensity at I({i}, {j}) = {intensity}")


# Display images in one window
plt.figure(figsize=(12,8))

plt.subplot(2,3,1)
plt.imshow(img_np.astype(np.uint8))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(r_channel, cmap='gray')
plt.title("Red Channel")
plt.axis("off")

plt.subplot(2,3,3)
plt.imshow(g_channel, cmap='gray')
plt.title("Green Channel")
plt.axis("off")

plt.subplot(2,3,4)
plt.imshow(b_channel, cmap='gray')
plt.title("Blue Channel")
plt.axis("off")

plt.subplot(2,3,5)
plt.imshow(grayImg, cmap='gray')
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()


# Save images
Image.fromarray(img_np.astype(np.uint8)).save('input.png')
Image.fromarray(r_channel.astype(np.uint8)).save('r_channel.png')
Image.fromarray(g_channel.astype(np.uint8)).save('g_channel.png')
Image.fromarray(b_channel.astype(np.uint8)).save('b_channel.png')
Image.fromarray(grayImg.astype(np.uint8)).save('grayImg.png')