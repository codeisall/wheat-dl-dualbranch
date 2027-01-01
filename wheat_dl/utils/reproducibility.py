
import os
import platform
import random
from typing import Dict

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_environment_metadata() -> Dict[str, object]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": str(torch.__version__),
        "device": "cpu",
        "cpu_count": os.cpu_count(),
    }
