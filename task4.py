import cv2
import numpy as np
import matplotlib.pyplot as plt


IMAGE_PATH = 'cst.png'  
K_VALUES = [4, 8, 16]         

def segment_image(image, k):
    pixel_vals = image.reshape((-1, 3))
    pixel_vals = np.float32(pixel_vals)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.85)

    retval, labels, centers = cv2.kmeans(
        pixel_vals, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]

    segmented_image = segmented_data.reshape(image.shape)
    return segmented_image


image = cv2.imread("cst.png")
if image is None:
    raise FileNotFoundError(f"  photo not found: {"cst.png"}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

n = len(K_VALUES) + 1
plt.figure(figsize=(5 * n, 5))

plt.subplot(1, n, 1)
plt.imshow(image)
plt.title('Original')
plt.axis('off')

for i, k in enumerate(K_VALUES, start=2):
    result = segment_image(image, k)
    plt.subplot(1, n, i)
    plt.imshow(result)
    plt.title(f'K = {k}')
    plt.axis('off')

   
    cv2.imwrite(f'segmented_k{k}.jpg', cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

plt.tight_layout()
plt.show()