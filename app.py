"""Streamlit app. Run with: streamlit run app.py"""
from io import BytesIO

import numpy as np
import streamlit as st

from src import data, plots
from src.bayes import bayes_accuracy, bayes_weights
from src.metrics import accuracy, confusion_matrix
from src.perceptron import predict, train


@st.cache_data(max_entries=50)
def run_experiment(distance, correlation, epochs, seed):
    mean_0, mean_1 = np.array([-distance / 2, 0.0]), np.array([distance / 2, 0.0])
    cov = np.array([[1.0, correlation], [correlation, 1.0]])
    rng = np.random.default_rng(seed)
    X, y = data.make_dataset(400, rng, mean_0, mean_1, cov)
    X_test, y_test = data.make_dataset(1000, rng, mean_0, mean_1, cov)

    final_w, pocket_w, errors = train(X, y, epochs=epochs, rng=rng)
    bayes_w = bayes_weights(mean_0, mean_1, cov)
    scores = {
        "Standard perceptron": accuracy(y_test, predict(final_w, X_test)),
        "Pocket perceptron": accuracy(y_test, predict(pocket_w, X_test)),
        "Bayes classifier": accuracy(y_test, predict(bayes_w, X_test)),
    }
    cm = confusion_matrix(y_test, predict(bayes_w, X_test))

    images = {name: BytesIO() for name in ("boundaries", "errors", "confusion")}
    plots.plot_boundaries(X, y, pocket_w, bayes_w, images["boundaries"],
                          limit=max(4, distance / 2 + 3))
    plots.plot_errors(errors, images["errors"])
    plots.plot_confusion(cm, images["confusion"])
    return (scores, errors, bayes_accuracy(mean_0, mean_1, cov),
            {name: image.getvalue() for name, image in images.items()})


st.set_page_config(page_title="Perceptron vs. Bayes", page_icon="🧠", layout="wide")
st.title("🧠 The Line That Couldn't Settle")
st.write("A perceptron only stops making mistakes when a straight line can separate "
         "the classes. Move the classes apart in the sidebar to see when it converges.")

with st.sidebar:
    st.header("Experiment")
    distance = st.slider("Distance between class means", 1.0, 10.0, 2.0, 0.5)
    correlation = st.slider("Feature correlation", -0.8, 0.8, 0.45, 0.05)
    epochs = st.slider("Training epochs", 10, 200, 100, 10)
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)

scores, errors, limit, images = run_experiment(distance, correlation, epochs, int(seed))

if 0 in errors:
    st.success(f"Converged: epoch {errors.index(0) + 1} had no mistakes.")
else:
    st.warning(f"Did not converge in {epochs} epochs: {min(errors)} to {max(errors)} "
               "mistakes in every epoch.")

columns = st.columns(4)
for column, (name, score) in zip(columns, scores.items()):
    column.metric(name, f"{score:.2%}")
columns[3].metric("Theoretical limit", f"{limit:.2%}")
st.caption("Accuracy on 2,000 unseen test samples. A classifier can land slightly above "
           "the theoretical limit by chance.")

tabs = st.tabs(["Decision boundaries", "Mistakes per epoch", "Bayes confusion matrix"])
for tab, name, width in zip(tabs, images, (800, 800, 480)):
    tab.image(images[name], width=width)
