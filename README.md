# coda

[![CI](https://github.com/beici-dev/coda-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/beici-dev/coda-lite/actions/workflows/ci.yml)

> 成分数据分析（CoDA）最小实现。

地球化学数据几乎都是成分数据：总和固定，只有相对信息。直接对原始比例做统计会引入虚假相关（闭合效应）。这个库提供常用的变换与距离：

| 函数 | 作用 |
| --- | --- |
| `closure(x)` | 闭合到总和为 1 |
| `clr / clr_inv` | 中心对数比及其逆 |
| `alr / alr_inv` | 加性对数比（指定参考成分） |
| `ilr / ilr_inv` | 等距对数比（Helmert 式划分） |
| `aitchison_distance(x, y)` | Aitchison 距离（clr 差分的欧氏范数） |
| `multiplicative_replacement(x, delta)` | 乘法零替换（delta 应来自检出限） |
| `variation_matrix(X)` | 变差矩阵（样品 × 成分） |

## 用法

```python
import numpy as np
from coda import clr, ilr, aitchison_distance, multiplicative_replacement

x = multiplicative_replacement([0.5, 0.0, 0.5], delta=1e-3)
print(clr(x))
print(aitchison_distance(x, [1/3, 1/3, 1/3]))
```

## 约定与局限

- 输入为非负成分；对数比变换要求正值，零先用 `multiplicative_replacement`。
- `ilr` 使用固定的 Helmert 式划分；需要别的划分时用 `clr` 手工构造。
- 未实现稳健统计（中位数中心、稳健协方差）、零的 EM 估计、以及基于模型的零处理。
- `variation_matrix` 用样本方差（`ddof=1`）。

## 测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## 许可

代码 MIT。数据与文字 CC-BY-4.0。
