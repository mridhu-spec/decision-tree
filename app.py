import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

st.set_page_config(page_title="Diabetes Classification", page_icon="🩺", layout="wide")

CSV_NAME = "diabetes_classification_100_records.csv"
TARGET = "Outcome"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
CLASS_NAMES = ["No Diabetes", "Diabetes"]


def sample_data() -> pd.DataFrame:
    """Synthetic demo data, used only when the real CSV is not found/uploaded."""
    rng = np.random.default_rng(42)
    n = 100
    df = pd.DataFrame({
        "Pregnancies": rng.integers(0, 8, n),
        "Glucose": rng.integers(65, 186, n),
        "BloodPressure": rng.integers(45, 102, n),
        "SkinThickness": rng.integers(7, 49, n),
        "Insulin": rng.integers(15, 193, n),
        "BMI": rng.uniform(18, 40, n).round(1),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, n).round(3),
        "Age": rng.integers(21, 70, n),
    })
    score = (df.Glucose - 120) / 30 + (df.BMI - 28) / 8 + rng.normal(0, 0.8, n)
    df[TARGET] = (score > 0).astype(int)
    return df


@st.cache_data
def load_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded), "uploaded file"
    if os.path.exists(CSV_NAME):
        return pd.read_csv(CSV_NAME), CSV_NAME
    return sample_data(), "built-in synthetic demo data (upload your CSV in the sidebar)"


@st.cache_resource
def train(df: pd.DataFrame, max_depth: int):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(criterion="gini", max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test, model.predict(X_test)


st.title("🩺 Diabetes Classification — Decision Tree")
st.warning("Classroom demo on synthetic data. Not for medical diagnosis or decisions.")

with st.sidebar:
    st.header("Data & model")
    uploaded = st.file_uploader(f"Upload {CSV_NAME}", type="csv")
    max_depth = st.slider("Tree max_depth", 1, 10, 4)

df, source = load_data(uploaded)
missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {missing}")
    st.stop()
if df[TARGET].value_counts().min() < 2:
    st.error("Each Outcome class needs at least 2 records to train and evaluate.")
    st.stop()

model, X_train, X_test, y_train, y_test, y_pred = train(df, max_depth)

tab_pred, tab_eval, tab_tree, tab_data = st.tabs(
    ["🔮 Predict", "📊 Evaluation", "🌳 Decision tree", "🗂 Data"]
)

with tab_pred:
    st.subheader("New patient")
    defaults = dict(zip(FEATURES, [2, 125, 74, 25, 90, 28.5, 0.35, 35]))
    cols = st.columns(4)
    vals = {}
    for i, f in enumerate(FEATURES):
        is_int = pd.api.types.is_integer_dtype(df[f])
        cast = int if is_int else float
        lo, hi, d = cast(df[f].min()), cast(df[f].max()), cast(defaults[f])
        if is_int:
            step, fmt = 1, "%d"
        elif f == "DiabetesPedigreeFunction":
            step, fmt = 0.001, "%.3f"
        else:
            step, fmt = 0.1, "%.1f"
        v = cols[i % 4].number_input(
            f, min_value=cast(min(lo, d)), max_value=cast(max(hi, d) * 2), value=d, step=step, format=fmt,
        )
        vals[f] = int(v) if is_int else float(v)
    if st.button("Predict", type="primary"):
        new = pd.DataFrame([vals], columns=FEATURES)
        pred = int(model.predict(new)[0])
        proba = float(model.predict_proba(new)[0][1])
        if pred == 1:
            st.error(f"Diabetes (class 1) — probability {proba:.1%}")
        else:
            st.success(f"No Diabetes (class 0) — probability of diabetes {proba:.1%}")

with tab_eval:
    st.write(f"Train records: **{len(X_train)}** · Test records: **{len(X_test)}**")
    m = st.columns(4)
    m[0].metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    m[1].metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
    m[2].metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.2%}")
    m[3].metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.2%}")
    l, r = st.columns(2)
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred, labels=[0, 1]),
                           display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix")
    l.pyplot(fig)
    r.write("**Classification report**")
    r.code(classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0))
    st.write("**Actual vs predicted (test set)**")
    st.dataframe(pd.DataFrame({"Actual": y_test, "Predicted": y_pred}), width="stretch")
    plt.close("all")

with tab_tree:
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(model, feature_names=FEATURES, class_names=CLASS_NAMES, filled=True, ax=ax, fontsize=8)
    st.pyplot(fig)
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig2, ax2 = plt.subplots()
    imp.plot.barh(ax=ax2)
    ax2.set_title("Feature importance")
    st.pyplot(fig2)
    plt.close("all")

with tab_data:
    st.caption(f"Source: {source}")
    st.write(f"Rows: **{df.shape[0]}** · Columns: **{df.shape[1]}** · Duplicates: **{int(df.duplicated().sum())}**")
    st.dataframe(df.head(), width="stretch")
    c1, c2 = st.columns(2)
    c1.write("**Missing values**")
    c1.dataframe(df.isnull().sum().rename("missing"), width="stretch")
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    c2.write("**Zero values**")
    c2.dataframe((df[zero_cols] == 0).sum().rename("zeros"), width="stretch")
    st.write("**Statistical summary**")
    st.dataframe(df.describe(), width="stretch")
    a, b = st.columns(2)
    fig, ax = plt.subplots()
    sns.countplot(x=TARGET, data=df, ax=ax)
    ax.set_title("Outcome class distribution")
    a.pyplot(fig)
    fig, ax = plt.subplots()
    sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap")
    b.pyplot(fig)
    plt.close("all")
