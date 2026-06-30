import cv2
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

# =====================
# Load CT
# =====================
ct = nib.load("archive/ct_scans/coronacases_org_001.nii")
ct_data = ct.get_fdata()

# =====================
# Load Lung Mask
# =====================
lung = nib.load("archive/lung_mask/coronacases_001.nii")
lung_data = lung.get_fdata()

# =====================
# Load Infection Mask
# =====================
mask = nib.load("archive/infection_mask/coronacases_001.nii")
mask_data = mask.get_fdata()

slice_idx = 150

ct_slice = ct_data[:, :, slice_idx]
lung_slice = lung_data[:, :, slice_idx]
mask_slice = mask_data[:, :, slice_idx]

# =====================
# Keep only lung
# =====================
lung_region = ct_slice.copy()
lung_region[lung_slice == 0] = 0

# =====================
# Normalize
# =====================
img = cv2.normalize(
    lung_region,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

# =====================
# KMeans only inside lung
# =====================
lung_pixels = img[lung_slice > 0]

lung_pixels = lung_pixels.reshape(-1, 1)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(lung_pixels)

# =====================
# Rebuild segmented image
# =====================
segmented = np.zeros(img.shape, dtype=np.uint8)

segmented[lung_slice > 0] = kmeans.labels_

# =====================
# Cluster info
# =====================
print("\nCluster Centers:")

for i, center in enumerate(kmeans.cluster_centers_):
    count = np.sum(segmented == i)

    print(
        f"Cluster {i}: "
        f"Center={center[0]:.2f} "
        f"Pixels={count}"
    )

# =====================
# Show clusters
# =====================
fig, ax = plt.subplots(1, 4, figsize=(18,5))

ax[0].imshow(ct_slice, cmap="gray")
ax[0].set_title("Original CT")

ax[1].imshow(lung_region, cmap="gray")
ax[1].set_title("Only Lung")

ax[2].imshow(segmented)
ax[2].set_title("KMeans Clusters")

ax[3].imshow(ct_slice, cmap="gray")
ax[3].imshow(mask_slice, cmap="Reds", alpha=0.4)
ax[3].set_title("Ground Truth")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()

# =====================
# Show each cluster separately
# =====================
for cluster_id in range(3):

    cluster_mask = (segmented == cluster_id)

    plt.figure(figsize=(6,6))

    plt.imshow(ct_slice, cmap="gray")
    plt.imshow(cluster_mask, cmap="Reds", alpha=0.4)

    plt.title(f"Cluster {cluster_id}")

    plt.axis("off")

    plt.show()
    
    infection_pred = (segmented == 1).astype(np.uint8)
    
    # =====================
# Evaluation
# =====================

gt = (mask_slice > 0).astype(np.uint8)

# pred = (segmented == 1).astype(np.uint8)
pred = (
    (segmented == 0) |
    (segmented == 1)
).astype(np.uint8)

pred[lung_slice == 0] = 0

intersection = np.logical_and(gt, pred).sum()

union = np.logical_or(gt, pred).sum()

dice = (2 * intersection) / (gt.sum() + pred.sum())

iou = intersection / union

accuracy = (gt == pred).sum() / gt.size

print("\nResults")
print(f"Dice     : {dice:.4f}")
print(f"IoU      : {iou:.4f}")
print(f"Accuracy : {accuracy:.4f}")