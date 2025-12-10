"""
Enhanced visualization utilities for MedSAM evaluation results.
Includes slice overlays, error maps, performance distribution plots,
and statistical visualizations.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import cv2
from datetime import datetime

def create_error_map(pred, gt):
    """
    Create an error map showing true positives (white), 
    false positives (red), and false negatives (blue)
    """
    error_map = np.zeros((*pred.shape, 3), dtype=np.uint8)
    
    # True Positives (white)
    error_map[np.logical_and(pred, gt)] = [255, 255, 255]
    # False Positives (red)
    error_map[np.logical_and(pred, ~gt)] = [255, 0, 0]
    # False Negatives (blue)
    error_map[np.logical_and(~pred, gt)] = [0, 0, 255]
    
    return error_map

def create_slice_gallery(volume_data, pred_masks, gt_masks, metrics, slice_indices=None, max_cols=4):
    """
    Create a gallery of slices with predictions, ground truth, and error maps
    """
    if slice_indices is None:
        # Choose slices with ground truth content
        valid_slices = [i for i in range(gt_masks.shape[0]) if np.any(gt_masks[i])]
        num_samples = min(8, len(valid_slices))
        slice_indices = np.linspace(0, len(valid_slices)-1, num_samples, dtype=int)
        slice_indices = [valid_slices[i] for i in slice_indices]
    
    num_slices = len(slice_indices)
    num_cols = min(max_cols, num_slices)
    num_rows = (num_slices + num_cols - 1) // num_cols
    
    fig = plt.figure(figsize=(5*num_cols, 5*num_rows))
    gs = GridSpec(num_rows, num_cols)
    
    for idx, slice_idx in enumerate(slice_indices):
        row = idx // num_cols
        col = idx % num_cols
        
        # Get slice data
        img_slice = volume_data[slice_idx]
        pred_slice = pred_masks[slice_idx]
        gt_slice = gt_masks[slice_idx]
        
        # Normalize image slice
        img_norm = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min())
        
        # Create error map
        error_map = create_error_map(pred_slice, gt_slice)
        
        # Create subplot
        ax = fig.add_subplot(gs[row, col])
        
        # Show image with overlays
        ax.imshow(img_norm, cmap='gray')
        ax.imshow(error_map, alpha=0.5)
        
        # Add slice metrics if available
        if metrics and 'per_slice' in metrics and metrics['per_slice'][slice_idx]:
            slice_dice = metrics['per_slice'][slice_idx]['dice']
            ax.set_title(f'Slice {slice_idx}\nDice: {slice_dice:.3f}')
        else:
            ax.set_title(f'Slice {slice_idx}')
        
        ax.axis('off')
    
    plt.tight_layout()
    return fig

def create_performance_distribution(slice_metrics):
    """
    Create distribution plots for slice-wise performance metrics
    """
    # Extract valid metrics
    dice_scores = []
    precision_scores = []
    recall_scores = []
    
    for metrics in slice_metrics:
        if metrics is not None:
            dice_scores.append(metrics['dice'])
            precision_scores.append(metrics['precision'])
            recall_scores.append(metrics['recall'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Dice score distribution
    sns.histplot(dice_scores, kde=True, ax=ax1)
    ax1.set_title('Distribution of Slice-wise Dice Scores')
    ax1.set_xlabel('Dice Score')
    ax1.set_ylabel('Count')
    
    # Precision-Recall scatter
    ax2.scatter(precision_scores, recall_scores, alpha=0.5)
    ax2.set_title('Slice-wise Precision vs Recall')
    ax2.set_xlabel('Precision')
    ax2.set_ylabel('Recall')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.grid(True)
    
    plt.tight_layout()
    return fig

def create_volume_summary(volume_data, pred_masks, gt_masks, slice_metrics, volume_metrics):
    """
    Create a comprehensive summary visualization for a single volume
    """
    # Select representative slices (e.g., best, median, and worst performing)
    valid_metrics = [m for m in slice_metrics['per_slice'] if m is not None]
    dice_scores = [m['dice'] for m in valid_metrics]
    slice_indices = [m['slice_idx'] for m in valid_metrics]
    
    best_idx = slice_indices[np.argmax(dice_scores)]
    worst_idx = slice_indices[np.argmin(dice_scores)]
    median_idx = slice_indices[np.argsort(dice_scores)[len(dice_scores)//2]]
    
    fig = plt.figure(figsize=(20, 15))
    gs = GridSpec(2, 3)
    
    # Plot representative slices
    for idx, (slice_idx, performance) in enumerate([(best_idx, 'Best'), 
                                                  (median_idx, 'Median'), 
                                                  (worst_idx, 'Worst')]):
        ax = fig.add_subplot(gs[0, idx])
        img_slice = volume_data[slice_idx]
        img_norm = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min())
        error_map = create_error_map(pred_masks[slice_idx], gt_masks[slice_idx])
        
        ax.imshow(img_norm, cmap='gray')
        ax.imshow(error_map, alpha=0.5)
        
        slice_dice = next(m['dice'] for m in valid_metrics if m['slice_idx'] == slice_idx)
        ax.set_title(f'{performance} Slice (#{slice_idx})\nDice: {slice_dice:.3f}')
        ax.axis('off')
    
    # Plot performance distribution
    ax_dist = fig.add_subplot(gs[1, 0])
    sns.histplot(dice_scores, kde=True, ax=ax_dist)
    ax_dist.set_title('Distribution of Slice-wise Dice Scores')
    ax_dist.set_xlabel('Dice Score')
    ax_dist.set_ylabel('Count')
    
    # Plot slice-wise performance curve
    ax_curve = fig.add_subplot(gs[1, 1])
    sorted_indices = np.argsort([m['slice_idx'] for m in valid_metrics])
    sorted_dice = [dice_scores[i] for i in sorted_indices]
    slice_numbers = [slice_indices[i] for i in sorted_indices]
    
    ax_curve.plot(slice_numbers, sorted_dice, '-o', markersize=2)
    ax_curve.set_title('Slice-wise Performance')
    ax_curve.set_xlabel('Slice Number')
    ax_curve.set_ylabel('Dice Score')
    ax_curve.grid(True)
    
    # Add summary statistics
    stats_ax = fig.add_subplot(gs[1, 2])
    stats_ax.axis('off')
    
    stats_text = (
        f"Volume Statistics\n"
        f"================\n\n"
        f"Volume-level Metrics:\n"
        f"Dice: {volume_metrics['dice']:.3f}\n"
        f"Precision: {volume_metrics['precision']:.3f}\n"
        f"Recall: {volume_metrics['recall']:.3f}\n"
        f"HD95: {volume_metrics['hd95']:.3f}mm\n\n"
        f"Slice-level Metrics:\n"
        f"Mean Dice: {slice_metrics['statistics']['mean_slice_dice']:.3f}\n"
        f"Std Dice: {slice_metrics['statistics']['std_slice_dice']:.3f}\n"
        f"Median Dice: {slice_metrics['statistics']['median_slice_dice']:.3f}\n"
        f"Valid Slices: {slice_metrics['statistics']['num_valid_slices']}/{slice_metrics['statistics']['total_slices']}"
    )
    
    stats_ax.text(0.1, 0.9, stats_text, fontsize=10, verticalalignment='top', family='monospace')
    
    plt.tight_layout()
    return fig

def save_evaluation_visualizations(volume_data, pred_masks, gt_masks, 
                                 slice_metrics, volume_metrics, output_dir, 
                                 volume_name):
    """
    Generate and save all visualizations for a volume
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_path = os.path.join(output_dir, f'{volume_name}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Create and save gallery
    gallery_fig = create_slice_gallery(volume_data, pred_masks, gt_masks, 
                                     slice_metrics)
    gallery_fig.savefig(f'{base_path}_gallery.png', bbox_inches='tight', dpi=300)
    plt.close(gallery_fig)
    
    # Create and save performance distribution
    dist_fig = create_performance_distribution(slice_metrics['per_slice'])
    dist_fig.savefig(f'{base_path}_distribution.png', bbox_inches='tight', dpi=300)
    plt.close(dist_fig)
    
    # Create and save volume summary
    summary_fig = create_volume_summary(volume_data, pred_masks, gt_masks, 
                                      slice_metrics, volume_metrics)
    summary_fig.savefig(f'{base_path}_summary.png', bbox_inches='tight', dpi=300)
    plt.close(summary_fig)
    
def create_dataset_overview(all_volumes_metrics, output_dir):
    """
    Create overview visualizations for the entire dataset
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Collect metrics across all volumes
    volume_dice = []
    volume_hd95 = []
    mean_slice_dice = []
    std_slice_dice = []
    
    for vol_metrics in all_volumes_metrics:
        volume_dice.append(vol_metrics['metrics']['dice'])
        volume_hd95.append(vol_metrics['metrics']['hd95'])
        mean_slice_dice.append(vol_metrics['slice_metrics']['statistics']['mean_slice_dice'])
        std_slice_dice.append(vol_metrics['slice_metrics']['statistics']['std_slice_dice'])
    
    # Create overview figure
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 2)
    
    # Volume-level metrics distribution
    ax1 = fig.add_subplot(gs[0, 0])
    sns.histplot(volume_dice, kde=True, ax=ax1)
    ax1.set_title('Distribution of Volume-level Dice Scores')
    ax1.set_xlabel('Dice Score')
    ax1.set_ylabel('Count')
    
    # HD95 distribution
    ax2 = fig.add_subplot(gs[0, 1])
    sns.histplot(volume_hd95, kde=True, ax=ax2)
    ax2.set_title('Distribution of HD95 Values')
    ax2.set_xlabel('HD95 (mm)')
    ax2.set_ylabel('Count')
    
    # Mean vs Std Dice scatter
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(mean_slice_dice, std_slice_dice, alpha=0.6)
    ax3.set_title('Mean vs Std of Slice-wise Dice Scores')
    ax3.set_xlabel('Mean Slice Dice')
    ax3.set_ylabel('Std Slice Dice')
    ax3.grid(True)
    
    # Summary statistics
    stats_ax = fig.add_subplot(gs[1, 1])
    stats_ax.axis('off')
    
    stats_text = (
        f"Dataset Statistics\n"
        f"=================\n\n"
        f"Number of Volumes: {len(volume_dice)}\n\n"
        f"Volume-level Metrics:\n"
        f"Mean Dice: {np.mean(volume_dice):.3f} ± {np.std(volume_dice):.3f}\n"
        f"Mean HD95: {np.mean(volume_hd95):.3f} ± {np.std(volume_hd95):.3f}mm\n\n"
        f"Slice-level Metrics:\n"
        f"Mean Slice Dice: {np.mean(mean_slice_dice):.3f} ± {np.std(mean_slice_dice):.3f}\n"
        f"Mean Slice Std: {np.mean(std_slice_dice):.3f}\n"
    )
    
    stats_ax.text(0.1, 0.9, stats_text, fontsize=10, verticalalignment='top', family='monospace')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'dataset_overview_{timestamp}.png'), 
                bbox_inches='tight', dpi=300)
    plt.close()