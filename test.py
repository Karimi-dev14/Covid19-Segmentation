import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

# -----------------
# Load CT
# -----------------
ct = nib.load("archive/ct_scans/coronacases_org_001.nii")
ct_data = ct.get_fdata()

# -----------------
# Load Lung Mask
# -----------------
lung = nib.load("archive/lung_mask/coronacases_001.nii")
lung_data = lung.get_fdata()

slice_idx = 150

ct_slice = ct_data[:, :, slice_idx]
lung_slice = lung_data[:, :, slice_idx]

# فقط ریه را نگه دار
lung_only = ct_slice * lung_slice

# -----------------
# نمایش
# -----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

ax[0].imshow(ct_slice, cmap="gray")
ax[0].set_title("Original CT")
ax[0].axis("off")

ax[1].imshow(lung_slice, cmap="gray")
ax[1].set_title("Lung Mask")
ax[1].axis("off")

ax[2].imshow(lung_only, cmap="gray")
ax[2].set_title("CT Inside Lung")
ax[2].axis("off")

plt.tight_layout()
plt.show()

print("Lung mask values:", np.unique(lung_data))