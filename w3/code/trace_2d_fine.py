#!/usr/bin/env python3
import os, sys
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../w2/general_eos/code")))
from eos_models import VdW
from trace_2d import trace

if __name__ == "__main__":
    M = 2.45
    vw = VdW(cv=1.5)
    # Finer trace around the vdW A fold
    trace(vw, 2.0 * vw.vc, 1.1 * vw.Tc, M, 0.050, 0.018, 0.001, "W3_2d_vdW_A_fine", n=301)
    # Extend vdW B further down to locate the fold
    trace(vw, 1.2 * vw.vc, 1.01 * vw.Tc, M, 0.300, 0.100, 0.002, "W3_2d_vdW_B_fine", n=301)
