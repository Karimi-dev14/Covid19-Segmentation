import cv2
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np

# خواندن CT
ct = nib.load("archive/ct_scans/coronacases_org_001.nii")
ct_data = ct.get_fdata()

slice_idx = 150

img = ct_data[:, :, slice_idx]

# نرمال‌سازی به 0 تا 255
img_norm = cv2.normalize(
    img,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

# Otsu
_, otsu_mask = cv2.threshold(
    img_norm,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

fig, ax = plt.subplots(1, 2, figsize=(10,5))

ax[0].imshow(img_norm, cmap="gray")
ax[0].set_title("CT")

ax[1].imshow(otsu_mask, cmap="gray")
ax[1].set_title("Otsu")

for a in ax:
    a.axis("off")

plt.show()