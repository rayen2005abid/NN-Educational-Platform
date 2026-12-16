"""Shared UI code.

The heavy scientific imports below are done here on purpose: Python holds this package's import lock while it runs,
so two Streamlit sessions opening at the same moment (cold start) cannot import pandas/plotly concurrently, which
otherwise fails with "partially initialized module 'pandas'".
"""
import numpy  # noqa: F401
import pandas  # noqa: F401
import plotly.graph_objects  # noqa: F401
