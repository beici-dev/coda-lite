"""成分数据分析（CoDA）最小实现。

成分数据（总和固定、只有相对信息）的常用变换与距离：
闭合、对数比变换（clr / alr / ilr）及其逆变换、乘法零替换、Aitchison 距离、变差矩阵。

只依赖 numpy。约定：输入为正值的成分向量，内部先做闭合。
"""
from __future__ import annotations

import numpy as np


def closure(x) -> np.ndarray:
    """把向量闭合到总和为 1。"""
    x = np.asarray(x, float)
    if (x < 0).any():
        raise ValueError("成分不能为负")
    total = x.sum()
    if total <= 0:
        raise ValueError("成分总和必须为正")
    return x / total


def multiplicative_replacement(x, delta: float = 1e-6) -> np.ndarray:
    """把零（或负值）替换成 delta，再按比例缩放正值。

    delta 应当来自检出限，而不是随手取值。
    """
    x = np.asarray(x, float)
    if delta <= 0:
        raise ValueError("delta 必须为正")
    n = len(x)
    zero = x <= 0
    if not zero.any():
        return closure(x)
    if zero.all():
        raise ValueError("全部为 0，无法替换")
    n_zero = int(zero.sum())
    if n_zero * delta >= 1:
        raise ValueError("delta 太大：零的个数乘以 delta 必须小于 1")
    out = x.copy()
    out[zero] = delta
    out[~zero] = out[~zero] * (1 - n_zero * delta) / out[~zero].sum()
    return out


def _positive_closed(x) -> np.ndarray:
    x = np.asarray(x, float)
    if (x <= 0).any():
        raise ValueError("对数比变换需要正值；零请先用 multiplicative_replacement")
    return closure(x)


def clr(x) -> np.ndarray:
    """中心对数比：log(x_i / 几何均值)。"""
    x = _positive_closed(x)
    logs = np.log(x)
    return logs - logs.mean()


def clr_inv(z) -> np.ndarray:
    z = np.asarray(z, float)
    return closure(np.exp(z - z.max()))


def alr(x, ref: int = -1) -> np.ndarray:
    """加性对数比：log(x_i / x_ref)。"""
    x = _positive_closed(x)
    ref = ref % len(x)
    return np.log(x / x[ref])[[i for i in range(len(x)) if i != ref]]


def alr_inv(z, ref: int = -1) -> np.ndarray:
    z = np.asarray(z, float)
    n = len(z) + 1
    ref %= n
    out = np.zeros(n)
    out[[i for i in range(n) if i != ref]] = np.exp(z)
    out[ref] = 1.0
    return closure(out)


def ilr(x) -> np.ndarray:
    """等距对数比（Helmert 式序列二叉划分）。"""
    x = _positive_closed(x)
    logs = np.log(x)
    d = len(x)
    out = np.empty(d - 1)
    for i in range(d - 1):
        k = d - i - 1
        out[i] = np.sqrt(k / (k + 1)) * (logs[i] - logs[i + 1:].mean())
    return out


def ilr_inv(z) -> np.ndarray:
    z = np.asarray(z, float)
    d = len(z) + 1
    if d < 2:
        raise ValueError("ilr 至少需要 2 个成分")
    # 绝对水平任意（成分只有相对信息）：固定最后一个 log 值为 0，向前递推。
    logs = np.zeros(d)
    for i in range(d - 2, -1, -1):
        k = d - i - 1
        m = logs[i + 1:].mean()
        logs[i] = z[i] * np.sqrt((k + 1) / k) + m
    return clr_inv(logs)


def aitchison_distance(x, y) -> float:
    """Aitchison 距离：clr 差分的欧氏范数。"""
    return float(np.linalg.norm(clr(x) - clr(y)))


def variation_matrix(x) -> np.ndarray:
    """变差矩阵：元素 (i, j) 为 log(x_i/x_j) 的方差；输入为样本 x 成分的二维数组。"""
    X = np.asarray(x, float)
    if X.ndim != 2:
        raise ValueError("需要二维数组（样品 × 成分）")
    logs = np.log(X)
    D = logs.shape[1]
    out = np.zeros((D, D))
    for i in range(D):
        for j in range(D):
            out[i, j] = np.var(logs[:, i] - logs[:, j], ddof=1)
    return out
