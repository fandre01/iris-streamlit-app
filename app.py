import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

w = WorkspaceClient()

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

st.set_page_config(page_title="Iris predictor", page_icon="🌸")
st.title("🌸 Iris species predictor")
st.caption("Move the sliders on the left, or press Surprise me. The model guesses the species.")


# --- Memory: load the iris data ONE time, not on every rerun ---
@st.cache_data
def load_flowers():
    df = load_iris(as_frame=True).frame                                  # 150 flowers + "target"
    _, test = train_test_split(df, test_size=0.25, random_state=42)      # same split as notebook
    return df, test

flowers, test_flowers = load_flowers()


# --- Button and slider actions ---
def surprise_me():
    row = test_flowers.sample(1).iloc[0]          # one real flower the model never trained on
    for f in FEATURES:
        st.session_state[f] = float(row[f])       # move the sliders
    st.session_state["truth"] = SPECIES[int(row["target"])]

def clear_truth():
    st.session_state.pop("truth", None)           # user moved a slider: no real answer anymore


# --- Layout: controls in the sidebar ---
with st.sidebar:
    st.header("Flower measurements")
    for f in FEATURES:
        st.session_state.setdefault(f, 5.0)
    inputs = {f: st.slider(f, 0.0, 10.0, step=0.1, key=f, on_change=clear_truth) for f in FEATURES}
    st.button("🎲 Surprise me (real flower)", on_click=surprise_me)


# --- Feedback: spinner while waiting, friendly error if it fails ---
try:
    with st.spinner("Asking the model... the first try can take up to 30 seconds."):
        resp = w.serving_endpoints.query(name="iris-challenge", dataframe_records=[inputs])
    species = SPECIES[int(resp.predictions[0])]
except Exception as e:
    st.error("The model did not answer. Wait a few seconds, then move a slider again.")
    st.caption(f"Details: {e}")
    st.stop()

st.success(f"Predicted species: **{species}**")

if "truth" in st.session_state:
    truth = st.session_state["truth"]
    if truth == species:
        st.info(f"Real species: {truth}. The model is right ✅")
    else:
        st.warning(f"Real species: {truth}. The model is wrong ❌")


# --- Readout: compare your flower to the average of each species ---
st.subheader("Your flower vs. the average flower")
avg = flowers.groupby("target")[FEATURES].mean().rename(index=SPECIES)
table = pd.concat([pd.DataFrame([inputs], index=["your flower"]), avg]).round(1)
st.dataframe(table)
st.caption("Deployed from GitHub: fandre01/iris-streamlit-app")
