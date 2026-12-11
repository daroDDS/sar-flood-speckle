"""Live demo of the project. Start it from the project root with:

    streamlit run app.py

It opens in the browser. Choose a mode, a chip and a filter in the left panel.
"""

import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from floodseg.data import read_split
from floodseg.demo import filter_playground, run
from floodseg.filters import CONDITIONS

st.set_page_config(page_title="SAR speckle filtering demo", layout="wide")
st.title("Does speckle filtering improve flood segmentation?")
st.caption("Sentinel-1 chips from Sen1Floods11. Blue = water, grey = no data. "
           "The filter is applied live; the U-Net is the one trained on that filter condition.")

chips = read_split("test") + read_split("bolivia")
mode = st.sidebar.radio("Mode", ["Segmentation", "Filter playground", "New image"])


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_scores(results):
    if results:
        table = pd.DataFrame(results).T[["iou", "f1", "precision", "recall"]].round(3)
        st.table(table)


if mode == "Segmentation":
    chip = st.sidebar.selectbox("Chip (test + Bolivia)", chips)
    condition = st.sidebar.selectbox("Filter condition", list(CONDITIONS))
    seed = st.sidebar.selectbox("U-Net seed", [0, 1, 2, 3, 4])
    fig, results = run(chip, condition=condition, seed=seed)
    show(fig)
    show_scores(results)

elif mode == "Filter playground":
    chip = st.sidebar.selectbox("Chip (test + Bolivia)", chips)
    name = st.sidebar.selectbox("Filter", ["none", "lee", "median", "gaussian", "bilateral"], index=1)
    size = st.sidebar.slider("Window size", min_value=3, max_value=11, value=5, step=2)
    show(filter_playground(chip, name, size))

else:
    st.sidebar.write("A GeoTIFF with 2 bands (VV, VH) in dB, 10 m.")
    uploaded = st.sidebar.file_uploader("Sentinel-1 image", type=["tif", "tiff"])
    condition = st.sidebar.selectbox("Filter condition", list(CONDITIONS))
    if uploaded is None:
        st.info("Upload an image in the left panel.")
    else:
        with tempfile.NamedTemporaryFile(suffix=".tif") as tmp:
            tmp.write(uploaded.getvalue())
            tmp.flush()
            fig, _ = run(path=tmp.name, condition=condition)
        show(fig)