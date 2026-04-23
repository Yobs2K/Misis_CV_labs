import cv2
import numpy as np

cols = 7
rows = 5
spacing = 140
radius = 35
margin = 100

img_h = margin * 2 + (rows - 1) * spacing + radius * 2
img_w = margin * 2 + (cols - 1) * spacing + radius * 2

img = np.ones((img_h, img_w), dtype=np.uint8) * 255

for r in range(rows):
    for c in range(cols):
        cx = margin + c * spacing + radius
        cy = margin + r * spacing + radius
        cv2.circle(img, (cx, cy), radius, 0, -1)

cv2.imwrite("resources/circles_grid_pattern.png", img)