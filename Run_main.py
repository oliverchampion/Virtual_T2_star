from IO import load_multi_echo_series, save_dicom_volume
from Model_fits import fit_t2star, generate_virtual_echo, fit_fat_water, generate_virtual_echo_water_only, fit_fat_water_multipeak
import numpy as np

parent_folder = "//amc.intra/opslag/basic/Personal Archive/O/ojgurney-champion/data/USPIO/2486957_Zzz_Test-Pp-Mri-Ij_M/20250716_1.2.840.114350.2.408.2.798268.2.256174593.1/MRe/hoofd_hals"  # e.g. with folders like 00057_vibe_q-dixon_tra_p4_bh_RR_Eco0, etc.
method = 'complex_fat-water' # simple, fat-water, complex_fat-water
volume_stack, echo_times, references = load_multi_echo_series(parent_folder)
volume_stack=volume_stack.astype(np.float64)
ref=volume_stack[:,:,:,0]
mask=ref < (np.median(ref)*3)
print('fitting '+str(np.sum(mask==False)) + ' voxels')
volume_stack[mask==False,:]=-1
save_dicom_volume(mask, references[0], parent_folder+"output_mask", "binary mask")

match method:
    case 'simple':
        t2_map, s0_map = fit_t2star(volume_stack, echo_times)
        virtual_echo = generate_virtual_echo(s0_map, t2_map, target_TE=15.0)
    case 'fat-water':
        water_map, fat_map, t2star_map = fit_fat_water(volume_stack, echo_times)
        virtual_echo = generate_virtual_echo_water_only(water_map, t2star_map, target_TE=15.0)
    case 'complex_fat-water':
        water_map, fat_map, t2star_map, t2f_map = fit_fat_water_multipeak(volume_stack, echo_times)
        virtual_echo = generate_virtual_echo_water_only(water_map, t2star_map, target_TE=15.0)


# Convert float32 maps to uint16 (or normalize if needed)
t2_map_uint16 = np.clip(t2_map * 10, 0, 65535).astype(np.uint16)  # e.g. scale to visualize ms
virtual_echo_uint16 = np.clip(virtual_echo, 0, 65535).astype(np.uint16)

# Save
save_dicom_volume(t2_map_uint16, references[0], parent_folder+"output_t2star_map"+method, "T2star Map")
save_dicom_volume(virtual_echo_uint16, references[0], parent_folder+"output_virtual_echo"+method, "Virtual Echo TE=15ms", echo_time=15.0)