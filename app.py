import streamlit as st
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

st.title("Iris species predictor")

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

inputs = {f: st.slider(f, 0.0, 10.0, 5.0, 0.1) for f in FEATURES}

# TODO 1: send the 4 numbers to the endpoint
resp = w.serving_endpoints.query(name="iris-challenge", dataframe_records=[inputs])

# TODO 2: turn the number into a species name
species = SPECIES[int(resp.predictions[0])]
st.success(f"Predicted species: {species}")
