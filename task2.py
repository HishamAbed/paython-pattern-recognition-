import numpy as np
import matplotlib.pyplot as plt
DIRS = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]
def chain_code(img):
    rows, cols = np.nonzero(img)
    if len(rows) == 0:
        return [], []
    
    start = cur = (rows[0], cols[0]) 
    d, code, path = 7, [], [start]
    
    while len(code) < 4 * img.size:
        s = (d + 7) % 8 if d % 2 == 0 else (d + 6) % 8
        
        for k in range(8):
            nd = (s + k) % 8
            nr, nc = cur[0] + DIRS[nd][0], cur[1] + DIRS[nd][1]
            if 0 <= nr < img.shape[0] and 0 <= nc < img.shape[1] and img[nr, nc]:
                break
                
        code.append(nd)
        cur, d = (nr, nc), nd
        path.append(cur)
        
        if cur == start:
            return code, path
def first_diff(code):
    return [(code[(i + 1) % len(code)] - code[i]) % 8 for i in range(len(code))]
def normalize(code):
    d = first_diff(code)
    return min([d[i:] + d[:i] for i in range(len(d))])
grid_size = 7
img = np.zeros((grid_size, grid_size), dtype=np.uint8)
shape_pixels = [
    (1, 1), (1, 2), (1, 3), 
    (2, 3),                  
    (3, 4),                  
    (4, 4),               
    (5, 3), (5, 2),          
    (4, 1),                  
    (3, 0), (2, 0), (1, 0)   
]
for r, c in shape_pixels:
    img[r, c] = 1


img[1, 1] = 1
raw_code, path = chain_code(img)
diff_c = first_diff(raw_code)
norm_c = normalize(raw_code)
print("1. Freeman Chain Code :", raw_code)
print("2. First Difference   :", diff_c)
print("3. Normalized Code    :", norm_c)
fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(1 - img, cmap='gray', origin='upper', extent=[-0.5, grid_size-0.5, grid_size-0.5, -0.5])
ax.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
ax.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
ax.grid(which="minor", color="black", linestyle="-", linewidth=1.5)
ax.tick_params(which="minor", size=0)
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.add_patch(plt.Rectangle((1 - 0.5, 1 - 0.5), 1, 1, color='#ff9999', alpha=0.8))
ax.text(1, 1, 'Start\npoint', color='black', fontsize=9, fontweight='bold', ha='center', va='center')
if path:
    path_arr = np.array(path)
    ax.plot(path_arr[:, 1], path_arr[:, 0], color='blue', marker='o', markersize=3, linewidth=1.5, label='Trace Path')
plt.title("Chain Code Trace on Image A")
plt.show()