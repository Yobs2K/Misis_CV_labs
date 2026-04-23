import cv2
import numpy as np

squares_x = 10
squares_y = 7
square_size_px = 120

img_h = squares_y * square_size_px
img_w = squares_x * square_size_px

img = np.ones((img_h, img_w), dtype=np.uint8) * 255

for y in range(squares_y):
    for x in range(squares_x):
        if (x + y) % 2 == 0:
            x0 = x * square_size_px
            y0 = y * square_size_px
            x1 = x0 + square_size_px
            y1 = y0 + square_size_px
            img[y0:y1, x0:x1] = 0

cv2.imwrite("resources/chessboard_pattern.png", img)