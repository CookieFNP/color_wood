import cv2
import numpy as np
from skimage import color

# ====== 1. 标准 ColorChecker 24 色 sRGB 参考值 ======
# 行顺序：从左到右、从上到下，4 行 x 6 列
REF_RGB = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177], [103, 189, 170],
    [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31], [187, 86, 149], [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52]
], dtype=np.float32)


# ====== 1.1 样品标准 Lab 值 ======
# 标准值
STANDARD_LAB = np.array([66.61, 5.75, 18.89], dtype=np.float64)


# ====== 2. 工具函数 ======
def select_points(img, title, n, max_width=600):
    h, w = img.shape[:2]

    scale = 1.0
    if w > max_width:
        scale = max_width / w

    show = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []

    def mouse(event, x, y, flags, param):
        nonlocal show

        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            # 映射回原图坐标
            ox = int(x / scale)
            oy = int(y / scale)

            pts.append([ox, oy])

            cv2.circle(show, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                show,
                str(len(pts)),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            cv2.imshow(title, show)

    cv2.imshow(title, show)
    cv2.setMouseCallback(title, mouse)

    while len(pts) < n:
        cv2.waitKey(20)

    cv2.destroyWindow(title)

    return np.array(pts, dtype=np.float32)


def select_roi(img, title="select sample ROI", max_width=600):
    h, w = img.shape[:2]

    scale = 1.0
    if w > max_width:
        scale = max_width / w

    show = cv2.resize(img, None, fx=scale, fy=scale)

    x, y, rw, rh = cv2.selectROI(title, show, False, False)
    cv2.destroyWindow(title)

    # 映射回原图坐标
    x = int(x / scale)
    y = int(y / scale)
    rw = int(rw / scale)
    rh = int(rh / scale)

    if rw <= 0 or rh <= 0:
        raise ValueError("ROI 选择为空，请重新框选样品区域。")

    return img[y:y + rh, x:x + rw]


def srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0

    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4
    )


def linear_to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)

    srgb = np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * (rgb ** (1 / 2.4)) - 0.055
    )

    return np.clip(srgb * 255, 0, 255).astype(np.uint8)


def warp_colorchecker(img, corners, out_w=600, out_h=400):
    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst)
    chart = cv2.warpPerspective(img, M, (out_w, out_h))

    return chart


def extract_24_colors(chart):
    h, w = chart.shape[:2]
    cell_w = w / 6
    cell_h = h / 4

    colors = []

    for r in range(4):
        for c in range(6):
            # 只取每个色块中间 50% 区域，避开边缘
            x1 = int((c + 0.25) * cell_w)
            x2 = int((c + 0.75) * cell_w)
            y1 = int((r + 0.25) * cell_h)
            y2 = int((r + 0.75) * cell_h)

            patch = chart[y1:y2, x1:x2]

            mean_bgr = patch.reshape(-1, 3).mean(axis=0)
            mean_rgb = mean_bgr[::-1]

            colors.append(mean_rgb)

    return np.array(colors, dtype=np.float32)


def fit_color_correction(captured_rgb, ref_rgb):
    X = srgb_to_linear(captured_rgb)
    Y = srgb_to_linear(ref_rgb)

    # 线性 RGB: [R, G, B, 1] -> [R, G, B]
    X_design = np.hstack([
        X,
        np.ones((X.shape[0], 1), dtype=np.float64)
    ])

    coef, _, _, _ = np.linalg.lstsq(X_design, Y, rcond=None)

    return coef


def apply_color_correction(img_bgr, coef):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    rgb_linear = srgb_to_linear(rgb)

    h, w = rgb.shape[:2]

    X = rgb_linear.reshape(-1, 3)
    X_design = np.hstack([
        X,
        np.ones((X.shape[0], 1), dtype=np.float64)
    ])

    corrected_linear = X_design @ coef
    corrected_rgb = linear_to_srgb(corrected_linear.reshape(h, w, 3))

    corrected_bgr = cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2BGR)

    return corrected_bgr


def remove_highlight_mask(roi_bgr):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(hsv)

    # 去掉过亮、低饱和的高光点
    # v > 235 且 s < 50：通常是白亮反光
    mask = ~((v > 235) & (s < 50))

    return mask


def roi_mean_lab(roi_bgr):
    # 平滑纹理
    blurred = cv2.GaussianBlur(roi_bgr, (31, 31), 0)

    # 去高光
    mask = remove_highlight_mask(blurred)

    valid_pixels = blurred[mask]

    if valid_pixels.size == 0:
        raise ValueError("有效像素为空，可能 ROI 全部被判定为高光，请调整 ROI 或高光阈值。")

    # 对 BGR 求均值，再转 RGB
    mean_bgr = valid_pixels.mean(axis=0)
    mean_rgb = mean_bgr[::-1] / 255.0

    # RGB -> Lab
    lab = color.rgb2lab(mean_rgb.reshape(1, 1, 3)).reshape(3)

    return lab


def calc_delta_e(measured_lab, standard_lab):
    """
    计算测得 Lab 与标准 Lab 之间的色差。

    返回：
    diff: [ΔL, Δa, Δb]
    delta_e76: CIE76 色差，简单欧氏距离
    delta_e00: CIEDE2000 色差，更接近人眼感知
    """
    measured_lab = np.asarray(measured_lab, dtype=np.float64)
    standard_lab = np.asarray(standard_lab, dtype=np.float64)

    diff = measured_lab - standard_lab

    # CIE76
    delta_e76 = float(np.sqrt(np.sum(diff ** 2)))

    # CIEDE2000
    delta_e00 = float(color.deltaE_ciede2000(
        measured_lab.reshape(1, 1, 3),
        standard_lab.reshape(1, 1, 3)
    )[0, 0])

    return diff, delta_e76, delta_e00


# ====== 3. 主程序 ======
if __name__ == "__main__":
    #image_path = "test_wood/woodd4.jpg"
    image_path = "new_woods/61.jpg"
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError("图片读取失败，请检查 image_path。")

    print("请依次点击色卡四个角：左上、右上、右下、左下")
    corners = select_points(img, "click colorchecker corners", 4)

    chart = warp_colorchecker(img, corners)

    captured_rgb = extract_24_colors(chart)

    coef = fit_color_correction(captured_rgb, REF_RGB)

    corrected = apply_color_correction(img, coef)

    print("框选样品区域，然后按 Enter")
    sample_roi = select_roi(corrected, "select sample ROI")

    measured_lab = roi_mean_lab(sample_roi)

    diff, delta_e76, delta_e00 = calc_delta_e(measured_lab, STANDARD_LAB)

    print("\n========== 样品标准 Lab ==========")
    print(f"L = {STANDARD_LAB[0]:.2f}")
    print(f"a = {STANDARD_LAB[1]:.2f}")
    print(f"b = {STANDARD_LAB[2]:.2f}")

    print("\n========== 样品矫正 Lab ==========")
    print(f"L = {measured_lab[0]:.2f}")
    print(f"a = {measured_lab[1]:.2f}")
    print(f"b = {measured_lab[2]:.2f}")

    print("\n========== Lab 误差 ==========")
    print(f"ΔL = {diff[0]:+.2f}")
    print(f"Δa = {diff[1]:+.2f}")
    print(f"Δb = {diff[2]:+.2f}")

    print("\n========== 色差 Delta E ==========")
    # print(f"Delta E 76   = {delta_e76:.2f}")
    print(f"Delta E 2000 = {delta_e00:.2f}")
