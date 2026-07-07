import numpy as np
import cv2
from skimage import color

# =========================
# 1. 设置你想生成的标准 Lab
# =========================
TARGET_LAB = np.array([50.923, 31.937, 24.771], dtype=np.float64)

# 图片大小
WIDTH = 800
HEIGHT = 800

# 输出文件名
OUTPUT_PATH = "after_W16.png"


# =========================
# 2. Lab -> RGB
# =========================
lab_img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)

lab_img[:, :, 0] = TARGET_LAB[0]   # L
lab_img[:, :, 1] = TARGET_LAB[1]   # a
lab_img[:, :, 2] = TARGET_LAB[2]   # b

# skimage 输出 RGB，范围是 0~1
rgb_img = color.lab2rgb(lab_img)

# 转成 0~255 uint8
rgb_255 = np.clip(rgb_img * 255, 0, 255).astype(np.uint8)

# OpenCV 保存需要 BGR
bgr_255 = cv2.cvtColor(rgb_255, cv2.COLOR_RGB2BGR)

cv2.imwrite(OUTPUT_PATH, bgr_255)


# =========================
# 3. 打印对应 RGB
# =========================
mean_rgb = rgb_255[0, 0]

print("目标 Lab：")
print(f"L = {TARGET_LAB[0]:.2f}")
print(f"a = {TARGET_LAB[1]:.2f}")
print(f"b = {TARGET_LAB[2]:.2f}")

print("\n转换得到的 sRGB：")
print(f"R = {mean_rgb[0]}")
print(f"G = {mean_rgb[1]}")
print(f"B = {mean_rgb[2]}")

print(f"\n纯色图已保存：{OUTPUT_PATH}")