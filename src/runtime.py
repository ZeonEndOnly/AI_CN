"""
runtime.py — Start CUDA before loading large datasets.

On the Windows RTX 4060 laptop, CUDA failed to initialise in a process that
already held the NetFlow v3 data in memory: torch raised "CUDA error: out of
memory" on an idle GPU, and XGBoost (even with device="cpu") failed a
cudaGetLastError check while reading labels. Initialising both before the data
is loaded avoids it. Call warm_up_accelerators() at the top of main().
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def warm_up_accelerators(torch_cuda: bool = True, xgboost: bool = True) -> None:
    if torch_cuda:
        try:
            import torch

            if torch.cuda.is_available():
                torch.zeros(1, device="cuda")
                logger.info("CUDA initialised on %s", torch.cuda.get_device_name(0))
        except Exception as exc:  # never block a CPU run
            logger.warning("CUDA warm-up failed: %s", exc)
    if xgboost:
        try:
            import numpy as np
            from xgboost import XGBClassifier

            XGBClassifier(n_estimators=1, device="cpu").fit(np.zeros((4, 2)), np.array([0, 1, 0, 1]))
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("XGBoost warm-up failed: %s", exc)
