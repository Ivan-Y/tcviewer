
"""Visual-only enhancement: Wiener PSF deconvolution, bilateral filter, DDE, PHE, and adaptive LUT."""

import math
import cv2
import numpy as np


class WienerDeconvCache:
    """
    Caches padded Gaussian PSF + Laplacian OTF for fast Laplacian-regularized
    Wiener deconvolution in frequency domain, with local anti-ringing clamping.
    """

    def __init__(self):
        self._key = None
        self._h_conj = None
        self._h_mag2 = None
        self._lap_mag2 = None

    def _get_otf(self, ph: int, pw: int, sigma_psf: float):
        key = (int(ph), int(pw), round(float(sigma_psf), 3))
        if key == self._key and self._h_conj is not None:
            return self._h_conj, self._h_mag2, self._lap_mag2

        # Centered Gaussian PSF rolled so peak sits at (0, 0) for zero-phase FFT
        yy = np.fft.fftfreq(ph)[:, None] * ph
        xx = np.fft.fftfreq(pw)[None, :] * pw
        psf = np.exp(-0.5 * (xx * xx + yy * yy) / max(1e-4, sigma_psf * sigma_psf)).astype(np.float32)
        psf /= np.sum(psf)
        h_otf = np.fft.rfft2(psf)

        lap = np.zeros((ph, pw), dtype=np.float32)
        lap[0, 0] = -4.0
        lap[0, 1] = 1.0
        lap[0, -1] = 1.0
        lap[1, 0] = 1.0
        lap[-1, 0] = 1.0
        l_otf = np.fft.rfft2(lap)

        self._key = key
        self._h_conj = np.conj(h_otf)
        self._h_mag2 = (h_otf.real * h_otf.real + h_otf.imag * h_otf.imag).astype(np.float32)
        self._lap_mag2 = (l_otf.real * l_otf.real + l_otf.imag * l_otf.imag).astype(np.float32)
        return self._h_conj, self._h_mag2, self._lap_mag2

    def apply(
        self,
        temp_img: np.ndarray,
        strength: float,
        noise_sigma: float = 0.04,
        hr_factor: float = 1.0,
    ) -> np.ndarray:
        s = max(0.0, min(1.0, float(strength)))
        if s <= 1e-4:
            return temp_img

        src = temp_img.astype(np.float32, copy=False)
        h, w = src.shape[:2]
        pad = 16
        padded = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        ph, pw = padded.shape[:2]

        mean_val = float(np.mean(padded, dtype=np.float64))
        centered = padded - mean_val

        sigma_psf = 0.65 * float(hr_factor)
        h_conj, h_mag2, lap_mag2 = self._get_otf(ph, pw, sigma_psf)

        lam = max(0.008, (0.075 - 0.060 * s)) + 0.15 * max(0.0, float(noise_sigma) - 0.03)
        denom = h_mag2 + np.float32(lam) * lap_mag2 + 1e-6
        deconv_pad = np.fft.irfft2(np.fft.rfft2(centered) * (h_conj / denom), s=(ph, pw)).astype(np.float32)
        deconv = deconv_pad[pad : pad + h, pad : pad + w] + mean_val

        # Anti-ringing clamp against local 3x3 neighborhood bounds
        kernel = np.ones((3, 3), dtype=np.uint8)
        lmin = cv2.erode(src, kernel)
        lmax = cv2.dilate(src, kernel)
        margin = 0.15 * (lmax - lmin)
        return np.clip(deconv, lmin - margin, lmax + margin).astype(np.float32)


def apply_bilateral_3x3_temp(temp_frame: np.ndarray, sigma_temp: float = 0.25) -> np.ndarray:
    """Edge-preserving 3x3 bilateral filter on temperature matrix (visualization branch)."""
    src = temp_frame.astype(np.float32, copy=False)
    return cv2.bilateralFilter(src, d=3, sigmaColor=float(sigma_temp), sigmaSpace=1.0)


def apply_contrast_gamma_f32(norm_f32: np.ndarray, contrast: float, gamma: float = 1.0) -> np.ndarray:
    out = norm_f32
    if abs(gamma - 1.0) > 1e-6:
        out = np.power(np.clip(out, 0.0, 1.0), 1.0 / float(gamma))
    if abs(contrast - 1.0) > 1e-6:
        out = np.clip((out - 0.5) * float(contrast) + 0.5, 0.0, 1.0)
    return out


def temp_to_norm_f32(
    temp_frame: np.ndarray,
    t_min_int: int,
    t_max_int: int,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    span = float(max(1, t_max_int - t_min_int))
    norm = (temp_frame.astype(np.float32) - float(t_min_int)) / span
    norm = np.clip(norm, 0.0, 1.0)
    return apply_contrast_gamma_f32(norm, contrast, gamma)


def fast_guided_filter_self(src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Self-guided edge-preserving smoothing via O(N) OpenCV boxFilter (no contrib needed)."""
    k = max(3, int(radius) * 2 + 1)
    mean_i = cv2.boxFilter(src, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    mean_ii = cv2.boxFilter(src * src, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    var_i = np.maximum(0.0, mean_ii - mean_i * mean_i)
    a = var_i / (var_i + float(eps))
    b = (1.0 - a) * mean_i
    mean_a = cv2.boxFilter(a, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    mean_b = cv2.boxFilter(b, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    return (mean_a * src + mean_b).astype(np.float32)


def plateau_histogram_equalize_f32(
    base_lin: np.ndarray,
    plateau_ratio: float = 0.02,
    bins: int = 256,
) -> np.ndarray:
    """
    FLIR-style Plateau Histogram Equalization on normalized [0, 1] base layer.
    Caps populated histogram bins so large flat backgrounds do not starve faint details.
    """
    clipped = np.clip(base_lin, 0.0, 1.0)
    hist, _ = np.histogram(clipped, bins=bins, range=(0.0, 1.0))
    cap = max(1.0, float(plateau_ratio) * float(clipped.size))
    hist_capped = np.minimum(hist.astype(np.float64), cap)
    total = float(np.sum(hist_capped))
    if total <= 1e-6:
        return clipped

    cdf = np.cumsum(hist_capped) / total
    cdf = np.concatenate(([0.0], cdf))
    scaled = clipped * float(bins)
    idx0 = np.clip(np.floor(scaled).astype(np.int32), 0, bins - 1)
    frac = scaled - idx0
    eq = cdf[idx0] * (1.0 - frac) + cdf[idx0 + 1] * frac
    return np.clip(eq.astype(np.float32), 0.0, 1.0)


class AdaptiveStatToneMapper:
    """
    Cluster-adaptive + Log/Power Plateau 1D statistical tone mapper with temporal EMA
    anti-flicker and NETD noise-slope protection. Operates strictly on the DDE base layer
    so small details in distant temperature zones receive dedicated palette bandwidth
    while keeping temperature-to-color mapping strictly monotonic and synced with the colorbar.
    """

    def __init__(self, n_bins: int = 1024):
        self.n_bins = max(256, int(n_bins))
        self._lut = None
        self._domain = None

    def reset(self):
        self._lut = None
        self._domain = None

    def get_lut_for_domain(self, t_min_int: int, t_max_int: int):
        if self._lut is None or self._domain is None:
            return None
        dom = (int(t_min_int), int(t_max_int))
        if self._domain == dom:
            return self._lut
        old_min, old_max = self._domain
        old_temps = np.linspace(float(old_min), float(old_max), self.n_bins + 1, dtype=np.float32)
        new_temps = np.linspace(float(t_min_int), float(t_max_int), self.n_bins + 1, dtype=np.float32)
        return np.interp(new_temps, old_temps, self._lut).astype(np.float32)

    def _compute_lut(self, base: np.ndarray, t_min: float, t_max: float, noise_sigma: float) -> np.ndarray:
        n_bins = self.n_bins
        span = max(1.0, float(t_max - t_min))
        total_px = float(base.size)
        if total_px <= 0.0:
            return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)

        scaled = np.clip((base.astype(np.float32, copy=False) - float(t_min)) / span, 0.0, 1.0 - 1e-6)
        idx = (scaled * float(n_bins)).astype(np.int32)
        raw_hist = np.bincount(idx.ravel(), minlength=n_bins).astype(np.float64)

        # Noise-proportional 1D KDE smoothing prevents artificial splitting on smooth gradients
        sigma_bins = max(1.0, min(20.0, (max(0.01, float(noise_sigma)) / span) * float(n_bins)))
        ksize = int(math.ceil(sigma_bins * 3.0)) * 2 + 1
        smooth_hist = cv2.GaussianBlur(
            raw_hist.reshape(1, -1),
            (ksize, 1),
            sigmaX=sigma_bins,
            borderType=cv2.BORDER_REPLICATE,
        ).ravel()

        # Detect populated temperature clusters while rejecting isolated 1..2 px noise outliers
        min_bin_density = max(0.25, total_px * 0.000015)
        pop = (smooth_hist >= min_bin_density).astype(np.uint8)
        close_w = max(3, int(round(0.01 * n_bins)) | 1)
        pop_closed = (
            cv2.morphologyEx(pop.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, close_w), dtype=np.uint8)).ravel() > 0
        )

        padded = np.concatenate(([False], pop_closed, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])

        min_cluster_mass = max(3.0, total_px * 0.00006)
        clusters = []
        for s, e in zip(starts, ends):
            mass = float(np.sum(raw_hist[s:e]))
            if mass >= min_cluster_mass and e > s:
                clusters.append((int(s), int(e), mass))

        if not clusters:
            return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)

        n_clust = len(clusters)
        n_gaps = max(0, n_clust - 1)
        total_gap_budget = min(0.15, n_gaps * 0.03)
        gap_share = (total_gap_budget / float(n_gaps)) if n_gaps > 0 else 0.0
        cluster_budget = 1.0 - total_gap_budget

        bin_dt = span / float(n_bins)
        min_full_deg = max(1.0, 18.0 * float(noise_sigma))

        scores = []
        max_shares = []
        total_pop_deg = 0.0
        for s, e, mass in clusters:
            dt_k = float(e - s) * bin_dt
            total_pop_deg += dt_k
            frac_k = mass / total_px
            pop_term = math.pow(max(frac_k, 1e-5), 0.25)
            span_term = 0.4 + 0.6 * min(1.0, dt_k / 4.0)
            scores.append(pop_term * span_term)
            max_shares.append(min(1.0, dt_k / min_full_deg))

        scores_arr = np.asarray(scores, dtype=np.float64)
        max_shares_arr = np.asarray(max_shares, dtype=np.float64)
        score_sum = float(np.sum(scores_arr))
        if score_sum <= 1e-12:
            shares = np.full(n_clust, cluster_budget / float(n_clust), dtype=np.float64)
        else:
            shares = (scores_arr / score_sum) * cluster_budget

        max_sum = float(np.sum(max_shares_arr))
        if max_sum >= cluster_budget:
            for _ in range(n_clust):
                over = shares > (max_shares_arr + 1e-12)
                if not np.any(over):
                    break
                excess = float(np.sum(shares[over] - max_shares_arr[over]))
                shares[over] = max_shares_arr[over]
                under = (~over) & (shares < (max_shares_arr - 1e-12))
                if not np.any(under):
                    break
                under_sum = float(np.sum(shares[under]))
                if under_sum > 1e-12:
                    shares[under] += excess * (shares[under] / under_sum)
                else:
                    break
            s_tot = float(np.sum(shares))
            if s_tot > 1e-12:
                shares *= cluster_budget / s_tot
        elif max_sum > 1e-12:
            shares = (max_shares_arr / max_sum) * cluster_budget

        weights = np.zeros(n_bins, dtype=np.float64)
        for (s, e, _), share_k in zip(clusters, shares):
            h_sub = smooth_hist[s:e]
            w_pow = np.power(np.maximum(h_sub, 0.0), 0.40)
            nz_mask = h_sub >= (min_bin_density * 0.5)
            if np.any(nz_mask):
                w_med = float(np.median(w_pow[nz_mask]))
                w_cap = max(1e-9, 2.0 * w_med)
                w_plat = np.minimum(w_pow, w_cap)
            else:
                w_plat = np.ones_like(h_sub)
            sum_plat = float(np.sum(w_plat))
            if sum_plat > 1e-12:
                w_norm = 0.85 * (w_plat / sum_plat) + 0.15 / float(e - s)
            else:
                w_norm = np.full(e - s, 1.0 / float(e - s), dtype=np.float64)
            weights[s:e] = float(share_k) * w_norm

        for k in range(n_gaps):
            gs = clusters[k][1]
            ge = clusters[k + 1][0]
            if ge > gs:
                weights[gs:ge] = gap_share / float(ge - gs)

        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
        weights /= w_sum

        raw_cdf = np.concatenate(([0.0], np.cumsum(weights)))
        raw_cdf[-1] = 1.0

        # Prevent NETD noise amplification when entire scene spans < min_full_deg (e.g. uniform wall)
        if total_pop_deg < min_full_deg:
            used_range = max(0.08, total_pop_deg / min_full_deg)
            offset_0 = 0.5 * (1.0 - used_range)
            cdf = offset_0 + used_range * raw_cdf
            s_first = clusters[0][0]
            e_last = clusters[-1][1]
            if s_first > 0:
                cdf[: s_first + 1] = np.linspace(0.0, offset_0, s_first + 1, dtype=np.float64)
            if e_last < n_bins:
                cdf[e_last:] = np.linspace(offset_0 + used_range, 1.0, n_bins - e_last + 1, dtype=np.float64)
        else:
            cdf = raw_cdf

        return np.clip(cdf, 0.0, 1.0).astype(np.float32)

    def map_base(
        self,
        base: np.ndarray,
        t_min_int: int,
        t_max_int: int,
        noise_sigma: float = 0.04,
        update_temporal: bool = True,
    ) -> np.ndarray:
        t_min = float(t_min_int)
        t_max = float(t_max_int)
        span = max(1.0, t_max - t_min)
        dom = (int(t_min_int), int(t_max_int))

        if (not update_temporal) and self._lut is not None:
            lut = self.get_lut_for_domain(t_min_int, t_max_int)
        else:
            lut_cur = self._compute_lut(base, t_min=t_min, t_max=t_max, noise_sigma=noise_sigma)
            if self._lut is not None and self._domain is not None and update_temporal:
                prev_lut = self.get_lut_for_domain(t_min_int, t_max_int)
                max_diff = float(np.max(np.abs(lut_cur - prev_lut)))
                beta = 0.35 if max_diff > 0.15 else 0.15
                lut = np.clip((1.0 - beta) * prev_lut + beta * lut_cur, 0.0, 1.0).astype(np.float32)
            else:
                lut = lut_cur
            self._lut = lut
            self._domain = dom

        pos = np.clip((base.astype(np.float32, copy=False) - t_min) / span, 0.0, 1.0) * float(self.n_bins)
        i0 = np.clip(np.floor(pos).astype(np.int32), 0, self.n_bins - 1)
        frac = pos - i0
        mapped = lut[i0] * (1.0 - frac) + lut[i0 + 1] * frac
        return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def apply_dde_and_tone_map(
    visual_temp: np.ndarray,
    t_min_int: int,
    t_max_int: int,
    contrast: float,
    gamma: float,
    dde_mode: str,
    dde_strength: float,
    noise_sigma: float,
    hr_factor: float = 1.0,
    stat_mapper: AdaptiveStatToneMapper = None,
    update_stat_lut: bool = True,
) -> np.ndarray:
    """
    Visual-only FLIR DDE (Guided-Filter Base/Detail split with noise-adaptive soft coring)
    plus optional Plateau Histogram Equalization (PHE) or Cluster-Adaptive Statistical LUT.
    """
    if dde_mode == "off":
        return temp_to_norm_f32(visual_temp, t_min_int, t_max_int, contrast=contrast, gamma=gamma)

    src = visual_temp.astype(np.float32, copy=False)
    span = float(max(1, t_max_int - t_min_int))
    radius = max(3, int(round(6.0 * float(hr_factor))))
    eps = (max(0.30, 0.08 * span)) ** 2

    base = fast_guided_filter_self(src, radius=radius, eps=eps)
    detail = src - base

    # Smooth noise-coring shrinkage calibrated to current temporal/spatial noise floor
    thresh = max(0.015, 1.15 * float(noise_sigma))
    d2 = detail * detail
    detail_clean = detail * (d2 / (d2 + thresh * thresh + 1e-12))

    base_lin = np.clip((base - float(t_min_int)) / span, 0.0, 1.0)
    if dde_mode == "dde_stat" and stat_mapper is not None:
        base_norm = stat_mapper.map_base(
            base,
            t_min_int=t_min_int,
            t_max_int=t_max_int,
            noise_sigma=noise_sigma,
            update_temporal=update_stat_lut,
        )
    elif dde_mode == "dde_phe":
        base_phe = plateau_histogram_equalize_f32(base_lin, plateau_ratio=0.02, bins=256)
        base_norm = 0.65 * base_phe + 0.35 * base_lin
    else:
        base_norm = base_lin

    # Scale detail relative to an effective local contrast window so subtle gradients remain crisp
    detail_scale = max(1.5, min(span, 12.0))
    norm = np.clip(base_norm + float(dde_strength) * (detail_clean / detail_scale), 0.0, 1.0)
    return apply_contrast_gamma_f32(norm, contrast=contrast, gamma=gamma)

