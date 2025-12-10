import numpy as np
from scipy import ndimage
from scipy.spatial import distance


def dice_per_volume(pred, gt, eps=1e-6):
    """
    Compute Dice score for a 3D volume.
    pred, gt: 3D numpy arrays of shape (D, H, W) with binary values
    """
    intersection = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt)
    dice = (2.0 * intersection + eps) / (union + eps)
    return dice


def jaccard_per_volume(pred, gt, eps=1e-6):
    """
    Compute Jaccard coefficient (IoU) for a 3D volume.
    pred, gt: 3D numpy arrays of shape (D, H, W) with binary values
    """
    intersection = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt) - intersection
    jaccard = (intersection + eps) / (union + eps)
    return jaccard


def precision_recall_per_volume(pred, gt, eps=1e-6):
    """
    Compute precision and recall for binary 3D volumes.
    Returns (precision, recall)
    """
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return precision, recall


def hd95_distance(pred, gt, spacing=None):
    """
    Compute the symmetric surface distance (95th percentile) between two binary volumes.
    If `spacing` is provided (tuple/list of 3: (sx, sy, sz) in mm), distances are returned in mm.
    Otherwise distances are returned in voxel units.
    """
    # Ensure binary
    pred_bin = (pred > 0).astype(np.uint8)
    gt_bin = (gt > 0).astype(np.uint8)

    # If both empty -> 0. If one empty -> inf
    if pred_bin.sum() == 0 and gt_bin.sum() == 0:
        return 0.0
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return np.inf

    # compute surface voxels
    struct = ndimage.generate_binary_structure(3, 1)
    pred_eroded = ndimage.binary_erosion(pred_bin, structure=struct)
    gt_eroded = ndimage.binary_erosion(gt_bin, structure=struct)

    pred_surf = pred_bin ^ pred_eroded
    gt_surf = gt_bin ^ gt_eroded

    pred_pts = np.column_stack(np.nonzero(pred_surf))
    gt_pts = np.column_stack(np.nonzero(gt_surf))

    if pred_pts.size == 0 or gt_pts.size == 0:
        return np.inf

    # If spacing provided, convert voxel coordinates to mm
    # Note: np.nonzero gives coordinates in (z, y, x) order. spacing is (sx, sy, sz)
    if spacing is not None:
        # Ensure spacing ordering matches [sx, sy, sz]
        sx, sy, sz = spacing
        # Reorder points to [x, y, z]
        pred_pts_mm = pred_pts[:, [2, 1, 0]].astype(np.float64) * np.array([sx, sy, sz], dtype=np.float64)
        gt_pts_mm = gt_pts[:, [2, 1, 0]].astype(np.float64) * np.array([sx, sy, sz], dtype=np.float64)
    else:
        pred_pts_mm = pred_pts.astype(np.float64)
        gt_pts_mm = gt_pts.astype(np.float64)

    # compute distances using distance transforms (memory-efficient)
    # Create boolean surface images of shape (D, H, W)
    pred_surf_bool = pred_surf.astype(bool)
    gt_surf_bool = gt_surf.astype(bool)

    # Determine sampling for distance_transform_edt: input sampling corresponds to voxel spacing
    # ndarray axes are (z, y, x). `spacing` is (sx, sy, sz) (x, y, z in mm)
    if spacing is not None:
        sx, sy, sz = spacing
        sampling = (sz, sy, sx)
    else:
        sampling = (1.0, 1.0, 1.0)

    # distance from any voxel to nearest GT surface voxel
    dt_gt = ndimage.distance_transform_edt(~gt_surf_bool, sampling=sampling)
    # distance from any voxel to nearest Pred surface voxel
    dt_pred = ndimage.distance_transform_edt(~pred_surf_bool, sampling=sampling)

    # distances from pred surface points to GT surface (sample dt_gt at pred surface locations)
    pred_idx = tuple(pred_pts.T)
    d_pred = dt_gt[pred_idx]

    # distances from gt surface points to Pred surface
    gt_idx = tuple(gt_pts.T)
    d_gt = dt_pred[gt_idx]

    all_distances = np.concatenate([d_pred, d_gt])
    hd95 = np.percentile(all_distances, 95)
    return float(hd95)


def compute_all_volume_metrics(pred, gt, spacing=None):
    """
    Compute dice, jaccard, precision, recall and hd95 for a pair of 3D volumes.
    pred, gt: binary numpy arrays (D, H, W)
    If spacing is provided (sx, sy, sz), hd95 is returned in mm.
    Returns dict with keys: dice, jaccard, precision, recall, hd95
    """
    dice = dice_per_volume(pred, gt)
    jaccard = jaccard_per_volume(pred, gt)
    precision, recall = precision_recall_per_volume(pred, gt)
    hd95 = hd95_distance(pred, gt, spacing=spacing)
    return {
        "dice": float(dice),
        "jaccard": float(jaccard),
        "precision": float(precision),
        "recall": float(recall),
        "hd95": float(hd95) if np.isfinite(hd95) else float('inf')
    }