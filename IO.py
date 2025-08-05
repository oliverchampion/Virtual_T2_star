import pydicom
import os
import numpy as np

import os
import pydicom
import numpy as np
import SimpleITK as sitk

def load_multi_echo_series(parent_folder):
    echo_dirs = sorted([os.path.join(parent_folder, d) for d in os.listdir(parent_folder) if os.path.isdir(os.path.join(parent_folder, d))])
    echo_times = []
    volumes = []
    references = []

    for echo_dir in echo_dirs:
        dicom_files = [f for f in os.listdir(echo_dir) if f.endswith(".dcm")]
        if not dicom_files:
            continue
        filepath = os.path.join(echo_dir, dicom_files[0])
        ds = pydicom.dcmread(filepath)
        #print(dicom_files)
        echo_time = get_echo_time(ds)
        echo_times.append(echo_time)

        # Load 3D volume using SimpleITK
        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(echo_dir)
        reader.SetFileNames(dicom_names)
        image = reader.Execute()
        volume = sitk.GetArrayFromImage(image)  # shape: [Z, Y, X]

        volumes.append(volume)
        references.append(ds)

    volume_stack = np.transpose(np.stack(np.squeeze(volumes), axis=0),(2,3,1,0))  # shape: [X,Y,Z, num_echoes]
    echo_times = np.array(echo_times)

    return volume_stack, echo_times, references

def save_dicom_volume(volume, reference_ds, output_folder, series_description, echo_time=0.0):
    os.makedirs(output_folder, exist_ok=True)
    Z = volume.shape[0]

    for z in range(Z):
        ds = reference_ds[z].copy()
        ds.PixelData = volume[...,z].astype(np.uint16).tobytes()
        ds.SeriesDescription = series_description
        ds.EchoTime = echo_time
        ds.InstanceNumber = z + 1
        ds.save_as(os.path.join(output_folder, f"slice_{z:03d}.dcm"))



def get_echo_time_from_enhanced(ds):
    """Extract Effective Echo Time from Per-Frame Functional Groups Sequence (Enhanced MR)."""
    try:
        seq = ds.PerFrameFunctionalGroupsSequence
        # Check first frame
        echo_seq = seq[0].MREchoSequence
        effective_te = echo_seq[0].EffectiveEchoTime
        return float(effective_te)
    except Exception as e:
        raise AttributeError("Kon EffectiveEchoTime niet vinden in PerFrameFunctionalGroupsSequence") from e


def get_echo_time(ds):
    """Haalt echo tijd op uit standaard veld of Enhanced MR structuur."""
    from pydicom.tag import Tag

    # Try classic locations first
    try:
        return float(ds[Tag(0x0018, 0x9082)].value)
    except KeyError:
        pass
    try:
        return float(ds[Tag(0x0018, 0x0081)].value)
    except KeyError:
        pass

    # Try Enhanced MR structure
    return get_echo_time_from_enhanced(ds)
