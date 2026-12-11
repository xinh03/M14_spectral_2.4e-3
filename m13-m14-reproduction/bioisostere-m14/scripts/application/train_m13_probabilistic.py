#!/usr/bin/env python3
"""训练 M13：端点条件高斯 Δ 分布与 CDF 五级概率。"""

from __future__ import annotations

import sys

from train_m8_bidirectional_fragment import main


if __name__ == "__main__":
    if "--model-version" in sys.argv:
        index = sys.argv.index("--model-version")
        if index + 1 >= len(sys.argv) or sys.argv[index + 1] != "m13":
            raise SystemExit("train_m13_probabilistic.py 只允许 --model-version m13")
    else:
        sys.argv.extend(["--model-version", "m13"])
    if "--lambda-cls" not in sys.argv:
        sys.argv.extend(["--lambda-cls", "0"])
    main()
