import cv2
import numpy as np
import glob
import os

image_dir = "resources/Lab1/circlesgrid_webcam"
output_dir = "resources/Lab1/output_circles"
os.makedirs(output_dir, exist_ok=True)

pattern_size = (7, 5)
spacing = 25.0

objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
objp *= spacing

objpoints = []
imgpoints = []

images = sorted(glob.glob(os.path.join(image_dir, "*.*")))
image_size = None

params = cv2.SimpleBlobDetector_Params()
params.minThreshold = 5
params.maxThreshold = 255
params.thresholdStep = 5
params.filterByArea = True
params.minArea = 800
params.maxArea = 50000
params.filterByCircularity = True
params.minCircularity = 0.55
params.filterByConvexity = True
params.minConvexity = 0.7
params.filterByInertia = True
params.minInertiaRatio = 0.3
params.filterByColor = True
params.blobColor = 0

blob_detector = cv2.SimpleBlobDetector_create(params)

search_flags = [
    cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING,
    cv2.CALIB_CB_SYMMETRIC_GRID
]

def center_crop(img, scale=0.88):
    h, w = img.shape[:2]
    nw = int(w * scale)
    nh = int(h * scale)
    x1 = (w - nw) // 2
    y1 = (h - nh) // 2
    x2 = x1 + nw
    y2 = y1 + nh
    return img[y1:y2, x1:x2], (x1, y1)

def preprocess_variants(gray):
    variants = []

    variants.append(("gray", gray))

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    variants.append(("blur", blur))

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))

    _, otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("otsu_inv", otsu_inv))

    adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    variants.append(("adaptive", adap))

    adap_inv = cv2.bitwise_not(adap)
    variants.append(("adaptive_inv", adap_inv))

    small = cv2.resize(gray, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    variants.append(("small", small))

    large = cv2.resize(gray, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    variants.append(("large", large))

    crop, _ = center_crop(gray, 0.88)
    variants.append(("crop", crop))

    crop_blur = cv2.GaussianBlur(crop, (5, 5), 0)
    variants.append(("crop_blur", crop_blur))

    _, crop_otsu = cv2.threshold(crop_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("crop_otsu", crop_otsu))

    _, crop_otsu_inv = cv2.threshold(crop_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("crop_otsu_inv", crop_otsu_inv))

    return variants

def try_find_on_image(img_bgr, pattern_size, blob_detector):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    base_h, base_w = gray.shape[:2]

    variants = preprocess_variants(gray)

    for variant_name, variant in variants:
        vh, vw = variant.shape[:2]

        for flags in search_flags:
            found, centers = cv2.findCirclesGrid(
                variant,
                pattern_size,
                flags=flags,
                blobDetector=blob_detector
            )

            if not found:
                continue

            centers = centers.astype(np.float32)

            if variant_name.startswith("crop"):
                _, (x_off, y_off) = (variant, center_crop(gray, 0.88)[1])
                centers[:, 0, 0] += x_off
                centers[:, 0, 1] += y_off
            elif variant_name == "small":
                centers[:, 0, 0] /= 0.75
                centers[:, 0, 1] /= 0.75
            elif variant_name == "large":
                centers[:, 0, 0] /= 1.25
                centers[:, 0, 1] /= 1.25

            if centers.shape[0] == pattern_size[0] * pattern_size[1]:
                return True, centers, variant_name, flags

    return False, None, None, None

for fname in images:
    img = cv2.imread(fname)
    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    image_size = (gray.shape[1], gray.shape[0])

    found, centers, variant_name, used_flags = try_find_on_image(img, pattern_size, blob_detector)

    if found:
        objpoints.append(objp)
        imgpoints.append(centers)

        vis = img.copy()
        cv2.drawChessboardCorners(vis, pattern_size, centers, found)
        label = f"{variant_name}_{'cluster' if used_flags & cv2.CALIB_CB_CLUSTERING else 'plain'}"
        out_path = os.path.join(output_dir, f"centers_{label}_{os.path.basename(fname)}")
        cv2.imwrite(out_path, vis)
        # print(f"OK: {fname} | variant={variant_name}")
    else:
        fail_path = os.path.join(output_dir, f"failed_{os.path.basename(fname)}")
        cv2.imwrite(fail_path, img)
        print(f"Шаблон не найден на изображении {fname}")

if len(objpoints) < 3:
    raise RuntimeError(f"Слишком мало {len(objpoints)} удачных изображений для калибровки")

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    image_size,
    None,
    None
)

print("RMS error:", ret)
print("Camera matrix:")
print(camera_matrix)
print("Distortion coefficients:")
print(dist_coeffs.ravel())

total_error = 0.0
for i in range(len(objpoints)):
    projected, _ = cv2.projectPoints(
        objpoints[i],
        rvecs[i],
        tvecs[i],
        camera_matrix,
        dist_coeffs
    )
    error = cv2.norm(imgpoints[i], projected, cv2.NORM_L2) / len(projected)
    total_error += error

print("Mean reprojection error:", total_error / len(objpoints))

sample_path = images[0]
sample_img = cv2.imread(sample_path)
h, w = sample_img.shape[:2]

new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix,
    dist_coeffs,
    (w, h),
    1,
    (w, h)
)

undistorted = cv2.undistort(
    sample_img,
    camera_matrix,
    dist_coeffs,
    None,
    new_camera_matrix
)

cv2.imwrite(os.path.join(output_dir, "undistorted_sample.jpg"), undistorted)
