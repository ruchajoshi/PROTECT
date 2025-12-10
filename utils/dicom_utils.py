import os
import SimpleITK as sitk
import numpy as np
import torch
import difflib

def find_rtstruct(dicom_folder):
    """
    Automatically find the RTSTRUCT DICOM file in a folder.
    """
    # walk the folder recursively to find RTSTRUCT files regardless of nesting
    try:
        from SimpleITK.DICOMRT import ReadRTStruct
        have_dicomrt = True
    except Exception:
        ReadRTStruct = None
        have_dicomrt = False

    for root, _, files in os.walk(dicom_folder):
        for f in files:
            path = os.path.join(root, f)
            if not os.path.isfile(path):
                continue
            # 1) try to read modality metadata
            try:
                img = sitk.ReadImage(path)
                if img and img.HasMetaDataKey("0008|0060"):
                    modality = img.GetMetaData("0008|0060")  # DICOM tag for Modality
                    if modality and modality.upper() == "RTSTRUCT":
                        return path
            except Exception:
                # continue to next check
                pass

            # 2) try ReadRTStruct if available
            if have_dicomrt:
                try:
                    _ = ReadRTStruct(path)
                    return path
                except Exception:
                    pass

    return None

def rtstruct_to_mask_auto(dicom_folder, organ="prostate"):
    """
    Convert RTSTRUCT in the DICOM folder to a 3D mask aligned with the DICOM series.
    Automatically detects ROI for the organ.
    """
    # ---- Load reference DICOM series ----
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dicom_folder)
    reader.SetFileNames(dicom_names)
    ref_image = reader.Execute()  # (Z, Y, X)

    # ---- Find RTSTRUCT ----
    rtstruct_path = find_rtstruct(dicom_folder)
    if rtstruct_path is None:
        print("[INFO] No RTSTRUCT found in folder. Returning None for GT.")
        return None
    # First, try to load RTSTRUCT using the DICOMRT helper which exposes structure masks directly
    try:
        from SimpleITK.DICOMRT import ReadRTStruct
        rtstruct = ReadRTStruct(rtstruct_path)
        try:
            label_map = rtstruct.GetStructureMask(organ)
            mask = sitk.GetArrayFromImage(label_map).astype(np.uint8)

            # Resample to reference image to ensure alignment
            resample = sitk.ResampleImageFilter()
            resample.SetReferenceImage(ref_image)
            resample.SetInterpolator(sitk.sitkNearestNeighbor)
            mask_resampled = resample.Execute(sitk.GetImageFromArray(mask))
            mask_np = sitk.GetArrayFromImage(mask_resampled).astype(np.uint8)
            return mask_np
        except Exception:
            # If direct GetStructureMask fails (organ name mismatch), fall back to metadata parsing below
            pass
    except Exception:
        # DICOMRT reader not available or failed; fall back
        pass

    # ---- Load RTSTRUCT as image and parse metadata as fallback ----
    try:
        rt_image = sitk.ReadImage(rtstruct_path)
    except Exception as e:
        print(f"[WARNING] Could not read RTSTRUCT file as image: {e}")
        # try a pydicom-based parsing and rasterization fallback
        try:
            import pydicom
            from skimage.draw import polygon
        except Exception:
            return None

        try:
            ds = pydicom.dcmread(rtstruct_path)
        except Exception as e2:
            print(f"[WARNING] pydicom failed to read RTSTRUCT: {e2}")
            return None

        # find ROI number by matching ROIName in StructureSetROISequence
        roi_number = None
        if hasattr(ds, 'StructureSetROISequence'):
            for item in ds.StructureSetROISequence:
                if hasattr(item, 'ROIName') and item.ROIName.lower() == organ.lower():
                    roi_number = item.ROINumber
                    break

        if roi_number is None:
            # try fuzzy match
            names = []
            for item in ds.StructureSetROISequence:
                names.append(getattr(item, 'ROIName', ''))
            import difflib as _difflib
            matches = _difflib.get_close_matches(organ.lower(), [n.lower() for n in names], n=1, cutoff=0.3)
            if matches:
                match = matches[0]
                for item in ds.StructureSetROISequence:
                    if getattr(item, 'ROIName', '').lower() == match:
                        roi_number = item.ROINumber
                        break

        if roi_number is None:
            print('[WARNING] Could not determine ROI number from RTSTRUCT via pydicom fallback')
            return None

        # build an empty mask matching reference image size
        ref_img = ref_image
        ref_size = ref_img.GetSize()  # (W,H,D)
        D = ref_size[2]
        H = ref_size[1]
        W = ref_size[0]
        mask = np.zeros((D, H, W), dtype=np.uint8)

        # iterate through ROIContourSequence and rasterize contours
        if hasattr(ds, 'ROIContourSequence'):
            for roi_contour in ds.ROIContourSequence:
                if getattr(roi_contour, 'ReferencedROINumber', None) != roi_number:
                    continue
                if not hasattr(roi_contour, 'ContourSequence'):
                    continue
                for contour in roi_contour.ContourSequence:
                    if not hasattr(contour, 'ContourData'):
                        continue
                    coords = np.array(contour.ContourData).reshape(-1, 3)  # (N, 3) in (x,y,z) patient coords
                    # convert each point to image index (x_idx, y_idx, z_idx)
                    idxs = [ref_img.TransformPhysicalPointToIndex((float(x), float(y), float(z))) for x, y, z in coords]
                    idxs = np.array(idxs)
                    if idxs.size == 0:
                        continue
                    zs = idxs[:, 2]
                    # group points by z (slice). For each unique z, rasterize polygon
                    unique_z = np.unique(zs)
                    for z in unique_z:
                        mask2d_pts = idxs[zs == z][:, :2]
                        if mask2d_pts.shape[0] < 3:
                            continue
                        rr, cc = polygon(mask2d_pts[:,1], mask2d_pts[:,0], shape=(H, W))
                        if 0 <= z < D:
                            mask[z, rr, cc] = 1
        else:
            print('[WARNING] RTSTRUCT has no ROIContourSequence; pydicom fallback could not rasterize contours')

        return mask

    # ---- Get ROI names and fuzzy match organ ----
    roi_keys = [k for k in rt_image.GetMetaDataKeys() if "ROIName" in k]
    roi_names = [rt_image.GetMetaData(k) for k in roi_keys]

    best_match = difflib.get_close_matches(organ.lower(), [n.lower() for n in roi_names], n=1, cutoff=0.3)
    if not best_match:
        print(f"[WARNING] Could not find ROI for '{organ}' in RTSTRUCT. Returning None for GT.")
        return None
    
    match_name = best_match[0]
    match_index = [i for i, n in enumerate([n.lower() for n in roi_names]) if n == match_name][0]
    roi_number_key = roi_keys[match_index].replace("ROIName", "ROINumber")
    roi_number = int(rt_image.GetMetaData(roi_number_key))

    # ---- Binary mask for the selected ROI ----
    mask = sitk.BinaryThreshold(rt_image, lowerThreshold=roi_number, upperThreshold=roi_number, insideValue=1, outsideValue=0)

    # ---- Resample mask to match DICOM ----
    resample = sitk.ResampleImageFilter()
    resample.SetReferenceImage(ref_image)
    resample.SetInterpolator(sitk.sitkNearestNeighbor)
    mask_resampled = resample.Execute(mask)

    mask_np = sitk.GetArrayFromImage(mask_resampled).astype(np.uint8)
    return mask_np


def load_dicom_series(dicom_dir):
    """
    Load a DICOM series (folder of slices) into a 3D numpy volume.
    Returns: volume (H, W, D), spacing (tuple), direction, origin
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dicom_dir)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    volume = sitk.GetArrayFromImage(image)  # (D, H, W
    spacing = image.GetSpacing()  # (W, H, D)
    origin = image.GetOrigin()
    direction = image.GetDirection()
    return volume, spacing, origin, direction

def preprocess_dicom_for_model(volume, target_size=(256, 256)):
    """
    Normalize and resize the DICOM volumen for the SAM model.
    """
    import cv2

    volume_norm = (volume - np.min(volume)) / (np.max(volume) - np.min(volume) + 1e-8)
    slices_resized = [cv2.resize(slice, target_size, interpolation=cv2.INTER_LINEAR) for slice in volume_norm]
    volume_resized = np.stack(slices_resized, axis=0)  # (D, H, W)
    tensor = torch.tensor(volume_resized, dtype=torch.float32).unsqueeze(1).float()  # (D, 1, H, W)
    return tensor
