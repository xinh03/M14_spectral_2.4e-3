#!/usr/bin/env python3
"""训练 M12 端点感知五级分类 + Ki/Kd 残差回归模型。"""

from __future__ import annotations

import sys

from train_m8_bidirectional_fragment import main


if __name__ == "__main__":
    if "--model-version" in sys.argv:
        index = sys.argv.index("--model-version")
        if index + 1 >= len(sys.argv) or sys.argv[index + 1] != "m12":
            raise SystemExit("train_m12_endpoint_aware.py 只允许 --model-version m12")
    else:
        sys.argv.extend(["--model-version", "m12"])
    main()
