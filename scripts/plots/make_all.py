"""Regenerates every figure of the report from results/*.csv into results/plots/ (`make plots`)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plot_e1
import plot_e2
import plot_e3
import plot_e4
import plot_e5
import plot_e7
import plot_e10
import plot_versions

for module in (plot_e1, plot_e2, plot_e3, plot_e4, plot_e5, plot_e7, plot_e10, plot_versions):
    module.main()
