import cv2
import numpy as np


IMAGE_PATH = "image.task.png"  
GRID_SIZE = 4            
BRIGHT_IS_ZERO = True      


def read_image_matrix(path, grid_size):

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ys, xs = np.where(gray_img < 245)
    if len(ys) > 0:
        gray_img = gray_img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = gray_img.shape
    ch = h // grid_size
    cw = w // grid_size
    cell_values = np.zeros((grid_size, grid_size))
    for r in range(grid_size):
        for c in range(grid_size):
            cell = gray_img[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            cell_values[r, c] = np.median(cell)

    levels = sorted(set(cell_values.flatten()), reverse=BRIGHT_IS_ZERO)
    groups = []
    for v in levels:
        if not groups or abs(groups[-1][-1] - v) > 30:
            groups.append([v])
        else:
            groups[-1].append(v)

    gray = np.zeros((grid_size, grid_size), dtype=int)
    for r in range(grid_size):
        for c in range(grid_size):
            for k, g in enumerate(groups):
                if cell_values[r, c] in g:
                    gray[r, c] = k
    return gray


def compute_glcm(gray, angle):
    offsets = {
        0:   (0, 1),
        45:  (-1, 1),
        90:  (-1, 0),
        135: (-1, -1),
    }
    dr, dc = offsets[angle]

    max_value = np.max(gray) + 1
    CM = np.zeros((max_value, max_value))

    R, C = gray.shape
    for i in range(R):
        for j in range(C):
            
            
            ni = i + dr
            nj = j + dc
            if 0 <= ni < R and 0 <= nj < C:
                x = gray[i, j]
                y = gray[ni, nj]
                CM[x, y] = CM[x, y] + 1

    transpose = np.transpose(CM)
    symmetric = CM + transpose

    sum_normalize = np.sum(symmetric)
    Final_Matrix = symmetric / sum_normalize
    return Final_Matrix


def compute_features(P):
    n = P.shape[0]
    contrast = 0
    homogeneity = 0
    entropy = 0
    for i in range(n):
        
        
        for j in range(n):
            contrast = contrast + P[i, j] * (i - j) ** 2
            homogeneity = homogeneity + P[i, j] / (1 + (i - j) ** 2)
            if P[i, j] > 0:
                entropy = entropy - P[i, j] * np.log(P[i, j])
    return contrast, homogeneity, entropy




gray = read_image_matrix(IMAGE_PATH, GRID_SIZE)

print("Matrix extracted from image:")
print(gray)
print()

print(f"{'Angle':<8}{'Contrast':>10}{'Homogeneity':>14}{'Entropy':>10}")
print("-" * 42)
for angle in [0, 45, 90, 135]:
    Final_Matrix = compute_glcm(gray, angle)
    contrast, homogeneity, entropy = compute_features(Final_Matrix)
    print(f"{angle:<8}{contrast:>10.4f}{homogeneity:>14.4f}{entropy:>10.4f}")