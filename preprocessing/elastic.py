from typing import Optional, TypeVar

import numpy as np
from scipy import ndimage

from tumortwin.types.imaging import Image3D

T = TypeVar("T", bound=Image3D)


def _apply_mask_and_threshold(volume: np.ndarray, mask: np.ndarray, threshold: Optional[float]) -> np.ndarray:
    """
    只保留 mask 内且满足阈值条件的体素；其他设为 0。
    threshold=None 表示不做阈值裁剪，只做 mask。
    """
    out = np.array(volume, copy=True)
    out[mask == 0] = 0
    if threshold is not None:
        out[out < threshold] = 0
    return out


def _gaussian_smooth(volume: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """高斯平滑做噪声抑制"""
    return ndimage.gaussian_filter(volume, sigma=float(sigma))


def _compute_gradients_and_hessian_sobel(volume: np.ndarray):
    """
    Sobel 一阶梯度 + 用 Sobel 再求一次近似二阶导（你给的写法）。
    轴约定：volume[z, y, x]
    """
    grad_x = ndimage.sobel(volume, axis=2, mode="reflect")
    grad_y = ndimage.sobel(volume, axis=1, mode="reflect")
    grad_z = ndimage.sobel(volume, axis=0, mode="reflect")

    hess_xx = ndimage.sobel(grad_x, axis=2, mode="reflect")
    hess_yy = ndimage.sobel(grad_y, axis=1, mode="reflect")
    hess_zz = ndimage.sobel(grad_z, axis=0, mode="reflect")
    hess_xy = ndimage.sobel(grad_x, axis=1, mode="reflect")
    hess_xz = ndimage.sobel(grad_x, axis=0, mode="reflect")
    hess_yz = ndimage.sobel(grad_y, axis=0, mode="reflect")

    return grad_x, grad_y, grad_z, hess_xx, hess_yy, hess_zz, hess_xy, hess_xz, hess_yz


def _elastic_map_local_deformation_invariant(
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    hess_xx: np.ndarray,
    hess_yy: np.ndarray,
    hess_zz: np.ndarray,
    hess_xy: np.ndarray,
    hess_xz: np.ndarray,
    hess_yz: np.ndarray,
    mask: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    按你给的“逐体素：E = g^T * H^-1 * g，然后 elastic = arctan(|E|^(1/3))”实现。
    注意：这里“cond(H) < 1/eps”是你原逻辑，我保留。
    """
    shape = grad_x.shape
    elastic = np.zeros(shape, dtype=np.float32)

    if mask is not None:
        zz, yy, xx = np.where(mask > 0)
    else:
        zz, yy, xx = np.where(np.ones(shape, dtype=bool))

    for z, y, x in zip(zz, yy, xx):
        H = np.array(
            [
                [hess_xx[z, y, x], hess_xy[z, y, x], hess_xz[z, y, x]],
                [hess_xy[z, y, x], hess_yy[z, y, x], hess_yz[z, y, x]],
                [hess_xz[z, y, x], hess_yz[z, y, x], hess_zz[z, y, x]],
            ],
            dtype=np.float64,
        )
        g = np.array([grad_x[z, y, x], grad_y[z, y, x], grad_z[z, y, x]], dtype=np.float64)

        if np.linalg.cond(H) < 1.0 / float(eps):
            try:
                Hinv = np.linalg.inv(H)
                E = float(g @ (Hinv @ g))
                elastic[z, y, x] = np.arctan(np.power(abs(E), 1.0 / 3.0))
            except np.linalg.LinAlgError:
                elastic[z, y, x] = 0.0
        else:
            elastic[z, y, x] = 0.0

    return elastic


def ADC_to_cellularity(
    ADC: T,
    roi_enhance: Image3D,
    roi_nonenhance: Optional[Image3D] = None,
    *,
    threshold: Optional[float] = None,
    smooth_sigma: float = 1.0,
    eps: float = 1e-6,
    clip_0_1: bool = True,
    nonenhance_value: Optional[float] = 0.16,
) -> T:
    """
    用“弹性/局部形变不变量”算法替换原 ADC->cellularity 映射。

    流程：
    (1) mask + (可选) threshold，把 ROI 外清零
    (2) 高斯平滑
    (3) Sobel 梯度 + Sobel 近似 Hessian
    (4) elastic = arctan(|g^T H^-1 g|^(1/3))，仅在 roi_enhance 内计算
    (5) 输出同类型 Image3D：ADC.__class__.from_array(..., ADC)

    参数说明：
    - threshold: 默认 None（不阈值）。你给的 -450 是 CT HU 常用阈值；对 ADC 请自行设定或关闭。
    - nonenhance_value: 若不为 None，则在 roi_nonenhance 内填该常数；为 None 则 roi_nonenhance 内也按 elastic/0 处理。
    """
    if roi_nonenhance is None:
        roi_nonenhance = roi_enhance.__class__.from_array(np.zeros_like(roi_enhance.array), roi_enhance)

    assert ADC.shape == roi_enhance.shape == roi_nonenhance.shape, "Input images have mismatched shape!"
    assert ADC.spacing == roi_enhance.spacing == roi_nonenhance.spacing, "Input images have mismatched spacing!"

    adc_arr = np.asarray(ADC.array, dtype=np.float32)
    enh = (np.asarray(roi_enhance.array) > 0).astype(np.uint8)
    nonenh = (np.asarray(roi_nonenhance.array) > 0).astype(np.uint8)

    # (1) ROI 过滤（用 enhance+nonenhance 的并集做输入保留区域）
    roi_union = ((enh > 0) | (nonenh > 0)).astype(np.uint8)
    roi_filtered = _apply_mask_and_threshold(adc_arr, roi_union, threshold=threshold)

    # (2) 平滑
    smooth = _gaussian_smooth(roi_filtered, sigma=smooth_sigma)

    # (3) 梯度 + Hessian
    grad_x, grad_y, grad_z, hxx, hyy, hzz, hxy, hxz, hyz = _compute_gradients_and_hessian_sobel(smooth)

    # (4) 只在增强区计算 elastic
    elastic_enh = _elastic_map_local_deformation_invariant(
        grad_x, grad_y, grad_z, hxx, hyy, hzz, hxy, hxz, hyz, mask=enh, eps=eps
    )

    out = np.zeros_like(adc_arr, dtype=np.float32)

    if nonenhance_value is not None:
        out[nonenh > 0] = float(nonenhance_value)

    out[enh > 0] = elastic_enh[enh > 0]

    if clip_0_1:
        out = np.clip(out, 0.0, 1.0)

    return ADC.__class__.from_array(out, ADC)


from typing import Optional, TypeVar

import numpy as np
from scipy import ndimage

from tumortwin.types.imaging import Image3D

T = TypeVar("T", bound=Image3D)


def _apply_mask_and_threshold(volume: np.ndarray, mask: np.ndarray, threshold: Optional[float]) -> np.ndarray:
    """
    只保留 mask 内且满足阈值条件的体素；其他设为 0。
    threshold=None 表示不做阈值裁剪，只做 mask。
    """
    out = np.array(volume, copy=True)
    out[mask == 0] = 0
    if threshold is not None:
        out[out < threshold] = 0
    return out


def _gaussian_smooth(volume: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """高斯平滑做噪声抑制"""
    return ndimage.gaussian_filter(volume, sigma=float(sigma))


def _compute_gradients_and_hessian_sobel(volume: np.ndarray):
    """
    Sobel 一阶梯度 + 用 Sobel 再求一次近似二阶导（你给的写法）。
    轴约定：volume[z, y, x]
    """
    grad_x = ndimage.sobel(volume, axis=2, mode="reflect")
    grad_y = ndimage.sobel(volume, axis=1, mode="reflect")
    grad_z = ndimage.sobel(volume, axis=0, mode="reflect")

    hess_xx = ndimage.sobel(grad_x, axis=2, mode="reflect")
    hess_yy = ndimage.sobel(grad_y, axis=1, mode="reflect")
    hess_zz = ndimage.sobel(grad_z, axis=0, mode="reflect")
    hess_xy = ndimage.sobel(grad_x, axis=1, mode="reflect")
    hess_xz = ndimage.sobel(grad_x, axis=0, mode="reflect")
    hess_yz = ndimage.sobel(grad_y, axis=0, mode="reflect")

    return grad_x, grad_y, grad_z, hess_xx, hess_yy, hess_zz, hess_xy, hess_xz, hess_yz


def _elastic_map_local_deformation_invariant(
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    hess_xx: np.ndarray,
    hess_yy: np.ndarray,
    hess_zz: np.ndarray,
    hess_xy: np.ndarray,
    hess_xz: np.ndarray,
    hess_yz: np.ndarray,
    mask: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    按你给的“逐体素：E = g^T * H^-1 * g，然后 elastic = arctan(|E|^(1/3))”实现。
    注意：这里“cond(H) < 1/eps”是你原逻辑，我保留。
    """
    shape = grad_x.shape
    elastic = np.zeros(shape, dtype=np.float32)

    if mask is not None:
        zz, yy, xx = np.where(mask > 0)
    else:
        zz, yy, xx = np.where(np.ones(shape, dtype=bool))

    for z, y, x in zip(zz, yy, xx):
        H = np.array(
            [
                [hess_xx[z, y, x], hess_xy[z, y, x], hess_xz[z, y, x]],
                [hess_xy[z, y, x], hess_yy[z, y, x], hess_yz[z, y, x]],
                [hess_xz[z, y, x], hess_yz[z, y, x], hess_zz[z, y, x]],
            ],
            dtype=np.float64,
        )
        g = np.array([grad_x[z, y, x], grad_y[z, y, x], grad_z[z, y, x]], dtype=np.float64)

        if np.linalg.cond(H) < 1.0 / float(eps):
            try:
                Hinv = np.linalg.inv(H)
                E = float(g @ (Hinv @ g))
                elastic[z, y, x] = np.arctan(np.power(abs(E), 1.0 / 3.0))
            except np.linalg.LinAlgError:
                elastic[z, y, x] = 0.0
        else:
            elastic[z, y, x] = 0.0

    return elastic


def img_to_elastic(
    ADC: T,
    roi_enhance: Image3D,
    roi_nonenhance: Optional[Image3D] = None,
    *,
    threshold: Optional[float] = None,
    smooth_sigma: float = 1.0,
    eps: float = 1e-6,
    clip_0_1: bool = True,
    nonenhance_value: Optional[float] = 0.16,
) -> T:
    """
    用“弹性/局部形变不变量”算法替换原 ADC->cellularity 映射。

    流程：
    (1) mask + (可选) threshold，把 ROI 外清零
    (2) 高斯平滑
    (3) Sobel 梯度 + Sobel 近似 Hessian
    (4) elastic = arctan(|g^T H^-1 g|^(1/3))，仅在 roi_enhance 内计算
    (5) 输出同类型 Image3D：ADC.__class__.from_array(..., ADC)

    参数说明：
    - threshold: 默认 None（不阈值）。你给的 -450 是 CT HU 常用阈值；对 ADC 请自行设定或关闭。
    - nonenhance_value: 若不为 None，则在 roi_nonenhance 内填该常数；为 None 则 roi_nonenhance 内也按 elastic/0 处理。
    """
    if roi_nonenhance is None:
        roi_nonenhance = roi_enhance.__class__.from_array(np.zeros_like(roi_enhance.array), roi_enhance)

    assert ADC.shape == roi_enhance.shape == roi_nonenhance.shape, "Input images have mismatched shape!"
    assert ADC.spacing == roi_enhance.spacing == roi_nonenhance.spacing, "Input images have mismatched spacing!"

    adc_arr = np.asarray(ADC.array, dtype=np.float32)
    enh = (np.asarray(roi_enhance.array) > 0).astype(np.uint8)
    nonenh = (np.asarray(roi_nonenhance.array) > 0).astype(np.uint8)

    # (1) ROI 过滤（用 enhance+nonenhance 的并集做输入保留区域）
    roi_union = ((enh > 0) | (nonenh > 0)).astype(np.uint8)
    roi_filtered = _apply_mask_and_threshold(adc_arr, roi_union, threshold=threshold)

    # (2) 平滑
    smooth = _gaussian_smooth(roi_filtered, sigma=smooth_sigma)

    # (3) 梯度 + Hessian
    grad_x, grad_y, grad_z, hxx, hyy, hzz, hxy, hxz, hyz = _compute_gradients_and_hessian_sobel(smooth)

    # (4) 只在增强区计算 elastic
    elastic_enh = _elastic_map_local_deformation_invariant(
        grad_x, grad_y, grad_z, hxx, hyy, hzz, hxy, hxz, hyz, mask=enh, eps=eps
    )

    out = np.zeros_like(adc_arr, dtype=np.float32)

    if nonenhance_value is not None:
        out[nonenh > 0] = float(nonenhance_value)

    out[enh > 0] = elastic_enh[enh > 0]

    if clip_0_1:
        out = np.clip(out, 0.0, 1.0)

    return ADC.__class__.from_array(out, ADC)
