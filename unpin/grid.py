"""Grid of the maps"""

import numpy as np

G = 96
yy, xx = np.mgrid[0:G, 0:G]
PIX = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)  # pixel coordinates (x, y)
