from scipy.optimize import curve_fit
import numpy as np
import tqdm
from itertools import product

# 6-peak fat model parameters at 3T
fat_peak_freqs = np.array([76.8, 49.9, 25.6, -25.6, -49.9, -76.8])  # Hz
fat_peak_amps = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048])
fat_peak_amps /= fat_peak_amps.sum()  # Normalize

def t2star_model(TE, S0, T2star):
    return S0 * np.exp(-TE / T2star)


def multi_peak_fat_water_model(TE, W, F, T2w, T2f):
    TE = np.array(TE)
    TE_ms = TE / 1000  # Convert to seconds for frequency term
    fat_sum = np.zeros_like(TE, dtype=np.complex128)

    for ak, fk in zip(fat_peak_amps, fat_peak_freqs):
        fat_sum += ak * np.exp(1j * 2 * np.pi * fk * TE_ms)

    # Fat and water signals (complex)
    S = W * np.exp(-TE / T2w) + F * np.exp(-TE / T2f) * fat_sum
    return np.real(S)  # Magnitude image: only real part


def fat_water_model(TE, W, F, T2s):
    # Δf ≈ 440 Hz at 3T (fat-water chemical shift)
    df = 440  # Hz
    TE = np.array(TE)
    return W * np.exp(-TE / T2s) + F * np.exp(-TE / T2s) * np.cos(2 * np.pi * df * TE / 1000)  # TE in ms


def fit_t2star(image_stack, echo_times):
    echo_times = np.array(echo_times)
    H, W, Z, num_echoes = image_stack.shape
    t2_map = np.zeros((H, W, Z), dtype=np.float32)
    s0_map = np.zeros_like(t2_map)

    for z, y, x in tqdm(product(range(Z), range(H), range(W)),
                    total=Z * H * W,
                    desc="Processing voxels"):
        signal = image_stack[y, x, z, :]
        if np.any(signal <= 0):
            continue
        try:
            popt, _ = curve_fit(t2star_model, echo_times, signal, bounds=([0, 1], [np.inf, 500]))
            s0_map[y, x, z] = popt[0]
            t2_map[y, x, z] = popt[1]
        except RuntimeError:
            continue
    return t2_map, s0_map


def fit_fat_water(image_stack, echo_times):
    echo_times = np.array(echo_times)
    H, W, Z, E = image_stack.shape
    water_map = np.zeros((H, W, Z), dtype=np.float32)
    fat_map = np.zeros_like(water_map)
    t2star_map = np.zeros_like(water_map)

    for z, y, x in tqdm(product(range(Z), range(H), range(W)),
                    total=Z * H * W,
                    desc="Processing voxels"):
        signal = image_stack[y, x, z, :]
        if np.any(signal <= 0) or np.all(signal == 0):
            continue
        try:
            popt, _ = curve_fit(
                fat_water_model,
                echo_times,
                signal,
                bounds=([0, 0, 1], [np.inf, np.inf, 500])
            )
            water_map[y, x, z] = popt[0]
            fat_map[y, x, z] = popt[1]
            t2star_map[y, x, z] = popt[2]
        except RuntimeError:
            continue
    return water_map, fat_map, t2star_map


def fit_fat_water_multipeak(image_stack, echo_times):
    echo_times = np.array(echo_times)
    H, W, Z, E = image_stack.shape

    water_map = np.zeros((H, W, Z), dtype=np.float32)
    fat_map = np.zeros_like(water_map)
    t2w_map = np.zeros_like(water_map)
    t2f_map = np.zeros_like(water_map)

    for z, y, x in tqdm(product(range(Z), range(H), range(W)),
                    total=Z * H * W,
                    desc="Processing voxels"):
        signal = image_stack[y, x, z, :]
        if np.any(signal <= 0) or np.all(signal == 0):
            continue

        try:
            popt, _ = curve_fit(
                lambda TE, W, F, T2w, T2f: multi_peak_fat_water_model(TE, W, F, T2w, T2f),
                echo_times,
                signal,
                p0=[signal.max(), signal.max() * 0.5, 40, 60],  # Initial guess
                bounds=([0, 0, 5, 5], [np.inf, np.inf, 200, 200])
            )
            water_map[y, x, z] = popt[0]
            fat_map[y, x, z] = popt[1]
            t2w_map[y, x, z] = popt[2]
            t2f_map[y, x, z] = popt[3]

        except RuntimeError:
            continue

    return water_map, fat_map, t2w_map, t2f_map


def generate_virtual_echo_water_only(water_map, t2star_map, target_TE=15.0):
    return water_map * np.exp(-target_TE / t2star_map)


def generate_virtual_echo(s0_map, t2_map, target_TE=15.0):
    return s0_map * np.exp(-target_TE / t2_map)
