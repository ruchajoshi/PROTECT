"""
Visualization utilities for MedSAM segmentation results.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def create_segmentation_poster(dicom_volume, pred_masks, gt_masks=None, output_path=None, n_cols=8, 
                             title="Segmentation Results", alpha=0.4):
    """
    Create a poster with DICOM slices overlaid with predicted and ground truth segmentations.
    
    Args:
        dicom_volume: numpy array of shape (D, H, W) containing the DICOM volume
        pred_masks: numpy array of shape (D, H, W) containing predicted binary masks
        gt_masks: optional numpy array of shape (D, H, W) containing ground truth binary masks
        output_path: path to save the poster image (PNG format)
        n_cols: number of columns in the grid
        title: title for the poster
        alpha: transparency for the segmentation overlays
    """
    n_slices = dicom_volume.shape[0]
    n_rows = (n_slices + n_cols - 1) // n_cols
    
    # Create figure
    fig = plt.figure(figsize=(4*n_cols, 4*n_rows))
    plt.suptitle(title, fontsize=16, y=0.92)
    gs = GridSpec(n_rows, n_cols, figure=fig)
    gs.update(wspace=0.05, hspace=0.05)
    
    for idx in range(n_slices):
        row = idx // n_cols
        col = idx % n_cols
        ax = fig.add_subplot(gs[row, col])
        
        # Get slice data
        slice_img = dicom_volume[idx]
        pred_mask = pred_masks[idx]
        gt_mask = gt_masks[idx] if gt_masks is not None else None
        
        # Normalize DICOM slice to 0-255
        slice_norm = ((slice_img - slice_img.min()) / (slice_img.max() - slice_img.min()) * 255).astype(np.uint8)
        
        # Convert to RGB
        slice_rgb = cv2.cvtColor(slice_norm, cv2.COLOR_GRAY2RGB)
        
        # Create segmentation overlay
        if gt_mask is not None:
            # Red for ground truth
            gt_overlay = np.zeros_like(slice_rgb)
            gt_overlay[gt_mask > 0] = [255, 0, 0]  # Red for GT
            slice_rgb = cv2.addWeighted(slice_rgb, 1, gt_overlay, alpha, 0)
        
        # Blue for predictions
        pred_overlay = np.zeros_like(slice_rgb)
        pred_overlay[pred_mask > 0] = [0, 0, 255]  # Blue for predictions
        slice_rgb = cv2.addWeighted(slice_rgb, 1, pred_overlay, alpha, 0)
        
        # Display
        ax.imshow(slice_rgb)
        ax.axis('off')
        ax.set_title(f'Slice {idx}', fontsize=10)
    
    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[INFO] Saved visualization poster to: {output_path}")
    
    return fig