# import streamlit as st
# import pandas as pd
# import numpy as np
# import altair as alt

# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler

# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.ensemble import RandomForestClassifier

# from sklearn.metrics import accuracy_score


# # 1. PAGE CONFIGURATION & LIGHT THEME SETUP


# st.set_page_config(
#     page_title="Iris ML Studio",
#     page_icon="🌸",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )


# st.markdown("""
# <style>
#     @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

#     html, body, [class*="css"] {
#         font-family: 'Plus Jakarta Sans', sans-serif;
#     }

#     /* 1. FIX TOP WHITE SPACE GAP */
#     header[data-testid="stHeader"] {
#         background-color: transparent !important;
#         height: 1rem !important;
#         z-index: 100;
#     }

#     .main .block-container {
#         padding-top: 1rem !important; /* Forces container to align near top */
#         padding-bottom: 3rem;
#         max-width: 1350px;
#     }

#     /* Global App Light Background */
#     .stApp {
#         background: #f8fafc;
#         color: #0f172a;
#     }

#     /* Modern Hero Banner */
#     .hero-banner {
#         background: #ffffff;
#         border: 1px solid #e2e8f0;
#         border-radius: 20px;
#         padding: 2.2rem 2.5rem;
#         margin-bottom: 1.5rem;
#         box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.03);
#     }

#     .hero-title {
#         font-size: 2.2rem;
#         font-weight: 800;
#         color: #0f172a;
#         margin-bottom: 0.4rem;
#         letter-spacing: -0.02em;
#     }

#     .hero-subtitle {
#         color: #64748b;
#         font-size: 1rem;
#         margin: 0;
#     }

#     /* Modern Input KPI Cards */
#     .kpi-card {
#         background: #ffffff;
#         border: 1px solid #e2e8f0;
#         border-radius: 14px;
#         padding: 1rem;
#         text-align: center;
#         box-shadow: 0 1px 3px rgba(0,0,0,0.04);
#     }

#     .kpi-label {
#         color: #64748b;
#         font-size: 0.75rem;
#         text-transform: uppercase;
#         letter-spacing: 0.05em;
#         font-weight: 700;
#     }

#     .kpi-value {
#         color: #4f46e5;
#         font-size: 1.35rem;
#         font-weight: 800;
#         margin-top: 0.2rem;
#     }

#     /* Modern Card Layout for Model Predictions */
#     .glass-card { 
#         background: #ffffff;
#         border: 1px solid #e2e8f0;
#         border-radius: 16px;
#         padding: 1.25rem;
#         box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
#         transition: transform 0.2s ease, box-shadow 0.2s ease;
#     }

#     .glass-card:hover {
#         border-color: #6366f1;
#         box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.12);
#         transform: translateY(-2px);
#     }

#     .card-header {
#         font-size: 0.8rem;
#         font-weight: 700;
#         color: #6366f1;
#         text-transform: uppercase;
#         letter-spacing: 0.06em;
#     }

#     .card-pred {
#         font-size: 1.45rem;
#         font-weight: 800;
#         color: #0f172a;
#         margin: 0.4rem 0;
#     }

#     .card-metric-row {
#         display: flex;
#         justify-content: space-between;
#         margin-top: 0.75rem;
#         padding-top: 0.75rem;
#         border-top: 1px solid #f1f5f9;
#         font-size: 0.82rem;
#     }

#     .card-metric-label { color: #64748b; font-weight: 500; }
#     .card-metric-val { color: #0f172a; font-weight: 700; }

#     /* Customizing Native Streamlit Sidebar & Tabs */
#     div[data-testid="stSidebar"] {
#         background-color: #ffffff;
#         border-right: 1px solid #e2e8f0;
#     }

#     .stTabs [data-baseweb="tab-list"] {
#         gap: 8px;
#         border-bottom: 1px solid #e2e8f0;
#     }

#     .stTabs [data-baseweb="tab"] {
#         height: 42px;
#         border-radius: 8px;
#         color: #64748b;
#         font-weight: 600;
#         padding: 0 16px;
#     }

#     .stTabs [aria-selected="true"] {
#         background-color: #eef2ff !important;
#         color: #4f46e5 !important;
#     }
# </style>
# """, unsafe_allow_html=True)



# # 2. DATASET CACHING & PIPELINE EXECUTION


# @st.cache_resource
# def build_ml_pipeline():
#     iris = load_iris()
#     X, y = iris.data, iris.target
#     target_names = iris.target_names
#     feature_names = iris.feature_names

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )

#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     models = {
#         "Logistic Regression": LogisticRegression(max_iter=200),
#         "KNN Classifier": KNeighborsClassifier(n_neighbors=5),
#         "Decision Tree": DecisionTreeClassifier(random_state=42),
#         "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
#     }

#     trained_models = {}
#     model_accuracies = {}

#     for name, model in models.items():
#         model.fit(X_train_scaled, y_train)
#         y_pred = model.predict(X_test_scaled)
#         trained_models[name] = model
#         model_accuracies[name] = accuracy_score(y_test, y_pred)

#     df_raw = pd.DataFrame(X, columns=feature_names)
#     df_raw["species"] = [target_names[i].capitalize() for i in y]

#     return trained_models, model_accuracies, scaler, target_names, df_raw, feature_names

# trained_models, model_accuracies, scaler, target_names, df_raw, feature_names = build_ml_pipeline()



# # 3. SIDEBAR CONTROLS


# with st.sidebar:
#     st.markdown("### 🌸 Control Panel")
#     st.caption("Adjust dimensions to query ML models in real-time.")
#     st.divider()

#     sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
#     sepal_width  = st.slider("Sepal Width (cm)",  2.0, 4.5, 3.0, 0.1)
#     petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.35, 0.1)
#     petal_width  = st.slider("Petal Width (cm)",  0.1, 2.5, 1.3, 0.1)

#     st.divider()
#     # st.markdown("#### ⚡ Pipeline Metadata")
#     st.caption("**Dataset:** Fisher's Iris Dataset (150 Samples)")
#     st.caption("**Validation Strategy:** 80/20 Stratified Split")
#     st.caption("**Preprocessing:** StandardScaler Normalization")



# # 4. HERO SECTION & USER INPUT DISPLAY


# st.markdown("""
# <div class="hero-banner">
#     <div class="hero-title">Iris Machine Learning Studio</div>
#     <div class="hero-subtitle">Interactive benchmarking and real-time inference across multiple classifier architectures.</div>
# </div>
# """, unsafe_allow_html=True)

# # Live Input Metrics
# kpi1, kpi2, kpi3, kpi4 = st.columns(4)

# with kpi1:
#     st.markdown(f'<div class="kpi-card"><div class="kpi-label">Sepal Length</div><div class="kpi-value">{sepal_length:.1f} cm</div></div>', unsafe_allow_html=True)
# with kpi2:
#     st.markdown(f'<div class="kpi-card"><div class="kpi-label">Sepal Width</div><div class="kpi-value">{sepal_width:.1f} cm</div></div>', unsafe_allow_html=True)
# with kpi3:
#     st.markdown(f'<div class="kpi-card"><div class="kpi-label">Petal Length</div><div class="kpi-value">{petal_length:.1f} cm</div></div>', unsafe_allow_html=True)
# with kpi4:
#     st.markdown(f'<div class="kpi-card"><div class="kpi-label">Petal Width</div><div class="kpi-value">{petal_width:.1f} cm</div></div>', unsafe_allow_html=True)

# st.write("")



# # 5. MODEL INFERENCE COMPUTATION


# user_input = [[sepal_length, sepal_width, petal_length, petal_width]]
# user_input_scaled = scaler.transform(user_input)

# results = []
# for name, model in trained_models.items():
#     prediction = model.predict(user_input_scaled)
#     predicted_class = target_names[prediction[0]].capitalize()
    
#     probabilities = model.predict_proba(user_input_scaled)
#     confidence = max(probabilities[0]) * 100

#     results.append({
#         "Model": name,
#         "Prediction": predicted_class,
#         "Confidence (%)": round(confidence, 2),
#         "Test Accuracy (%)": round(model_accuracies[name] * 100, 2)
#     })

# results_df = pd.DataFrame(results)



# # 6. LIVE MODEL PREDICTION CARDS

# cols = st.columns(4)
# for i, row in results_df.iterrows():
#     with cols[i]:
#         st.markdown(f"""
#         <div class="glass-card">
#             <div class="card-header">{row['Model']}</div>
#             <div class="card-pred">🌸 {row['Prediction']}</div>
#             <div class="card-metric-row">
#                 <span class="card-metric-label">Confidence:</span>
#                 <span class="card-metric-val">{row['Confidence (%)']:.1f}%</span>
#             </div>
#             <div class="card-metric-row">
#                 <span class="card-metric-label">Model Accuracy:</span>
#                 <span class="card-metric-val">{row['Test Accuracy (%)']:.1f}%</span>
#             </div>
#         </div>
#         """, unsafe_allow_html=True)

# st.write("")



# # 7. ANALYTICS & INTERACTIVE VISUALIZATION TABS


# tab1, tab2, tab3, tab4 = st.tabs([
#     "🎯 Prediction Confidence", 
#     "📈 Performance Comparison", 
#     "🌌 Dataset Feature Space", 
#     "🌲 Tree Feature Importance"
# ])


# # --- TAB 1: PREDICTION CONFIDENCE ---
# with tab1:
#     st.caption("Probability distribution of the winning class per model for current input parameters.")
    
#     conf_chart = alt.Chart(results_df).mark_bar(
#         cornerRadiusTopRight=6, 
#         cornerRadiusBottomRight=6,
#         color="#6366f1"
#     ).encode(
#         y=alt.Y("Model:N", title=None, sort="-x"),
#         x=alt.X("Confidence (%):Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
#         tooltip=["Model", "Prediction", "Confidence (%)"]
#     ).properties(height=260)

#     text = conf_chart.mark_text(
#         align='left', baseline='middle', dx=5, color="#0f172a"
#     ).encode(
#         text=alt.Text("Confidence (%):Q", format=".1f")
#     )

#     st.altair_chart(conf_chart + text, use_container_width=True)


# # --- TAB 2: ACCURACY COMPARISON ---
# with tab2:
#     st.caption("Overall accuracy evaluated on the held-out test split (20%).")
    
#     acc_chart = alt.Chart(results_df).mark_bar(
#         cornerRadiusTopRight=6, 
#         cornerRadiusBottomRight=6
#     ).encode(
#         y=alt.Y("Model:N", title=None, sort="-x"),
#         x=alt.X("Test Accuracy (%):Q", title="Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
#         color=alt.Color("Model:N", legend=None, scale=alt.Scale(scheme="purples")),
#         tooltip=["Model", "Test Accuracy (%)"]
#     ).properties(height=260)

#     st.altair_chart(acc_chart, use_container_width=True)


# # --- TAB 3: DATASET DISTRIBUTION SCATTER ---
# with tab3:
#     st.caption("Mapping the input parameters directly over the Iris petal feature space.")
    
#     user_sample = pd.DataFrame([{
#         "petal length (cm)": petal_length,
#         "petal width (cm)": petal_width,
#         "sepal length (cm)": sepal_length,
#         "sepal width (cm)": sepal_width,
#         "species": "Your Input"
#     }])

#     combined_df = pd.concat([df_raw, user_sample], ignore_index=True)

#     # High-contrast light theme palette
#     color_scale = alt.Scale(
#         domain=["Setosa", "Versicolor", "Virginica", "Your Input"],
#         range=["#a855f7", "#0284c7", "#10b981", "#ef4444"]
#     )

#     scatter = alt.Chart(combined_df).mark_circle().encode(
#         x=alt.X("petal length (cm)", title="Petal Length (cm)"),
#         y=alt.Y("petal width (cm)", title="Petal Width (cm)"),
#         color=alt.Color("species:N", scale=color_scale, title="Species"),
#         size=alt.condition(
#             alt.datum.species == '⚡ Your Input',
#             alt.value(350),
#             alt.value(75)
#         ),
#         opacity=alt.condition(
#             alt.datum.species == '⚡ Your Input',
#             alt.value(1.0),
#             alt.value(0.7)
#         ),
#         tooltip=["species", "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
#     ).properties(height=380).interactive()

#     st.altair_chart(scatter, use_container_width=True)


# # --- TAB 4: FEATURE IMPORTANCE ---
# with tab4:
#     st.caption("Gini feature importances calculated by Tree-based models.")
    
#     rf_model = trained_models["Random Forest"]
#     fi_df = pd.DataFrame({
#         "Feature": [f.replace(" (cm)", "").title() for f in feature_names],
#         "Importance (%)": rf_model.feature_importances_ * 100
#     }).sort_values("Importance (%)", ascending=False)

#     fi_chart = alt.Chart(fi_df).mark_bar(
#         cornerRadiusTopRight=6,
#         cornerRadiusBottomRight=6,
#         color="#0284c7"
#     ).encode(
#         y=alt.Y("Feature:N", title=None, sort="-x"),
#         x=alt.X("Importance (%):Q", title="Relative Weight (%)"),
#         tooltip=["Feature", "Importance (%)"]
#     ).properties(height=240)

#     st.altair_chart(fi_chart, use_container_width=True)



# # 8. DATA EXPORT TABULAR VIEW

# st.divider()
# with st.expander("📋 View Summary Table"):
#     st.dataframe(results_df, use_container_width=True, hide_index=True)



import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score
)


# 1. PAGE CONFIGURATION & LIGHT THEME SETUP

st.set_page_config(
    page_title="Iris ML Studio",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* 1. FIX TOP WHITE SPACE GAP */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        height: 1rem !important;
        z-index: 100;
    }

    .main .block-container {
        padding-top: 1rem !important; /* Forces container to align near top */
        padding-bottom: 3rem;
        max-width: 1350px;
    }

    /* Global App Light Background */
    .stApp {
        background: #f8fafc;
        color: #0f172a;
    }

    /* Modern Hero Banner */
    .hero-banner {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 20px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.03);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.4rem;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        color: #64748b;
        font-size: 1rem;
        margin: 0;
    }

    /* Modern Input KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }

    .kpi-label {
        color: #64748b;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
    }

    .kpi-value {
        color: #4f46e5;
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }

    /* Modern Card Layout for Model Predictions */
    .glass-card { 
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.25rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .glass-card:hover {
        border-color: #6366f1;
        box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.12);
        transform: translateY(-2px);
    }

    .card-header {
        font-size: 0.8rem;
        font-weight: 700;
        color: #6366f1;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .card-pred {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0.4rem 0;
    }

    .card-metric-row {
        display: flex;
        justify-content: space-between;
        margin-top: 0.5rem;
        padding-top: 0.5rem;
        border-top: 1px solid #f1f5f9;
        font-size: 0.82rem;
    }

    .card-metric-label { color: #64748b; font-weight: 500; }
    .card-metric-val { color: #0f172a; font-weight: 700; }

    /* Customizing Native Streamlit Sidebar & Tabs */
    div[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #e2e8f0;
    }

    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 8px;
        color: #64748b;
        font-weight: 600;
        padding: 0 16px;
    }

    .stTabs [aria-selected="true"] {
        background-color: #eef2ff !important;
        color: #4f46e5 !important;
    }
</style>
""", unsafe_allow_html=True)


# 2. DATASET CACHING & PIPELINE EXECUTION

@st.cache_resource
def build_ml_pipeline():
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = iris.target_names
    feature_names = iris.feature_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    trained_models = {}
    model_metrics = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        trained_models[name] = model
        model_metrics[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1": f1_score(y_test, y_pred, average="weighted", zero_division=0)
        }

    df_raw = pd.DataFrame(X, columns=feature_names)
    df_raw["species"] = [target_names[i].capitalize() for i in y]

    return trained_models, model_metrics, scaler, target_names, df_raw, feature_names

trained_models, model_metrics, scaler, target_names, df_raw, feature_names = build_ml_pipeline()


# 3. SIDEBAR CONTROLS

with st.sidebar:
    st.markdown("### 🌸 Control Panel")
    st.caption("Adjust dimensions to query ML models in real-time.")
    st.divider()

    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width  = st.slider("Sepal Width (cm)",  2.0, 4.5, 3.0, 0.1)
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.35, 0.1)
    petal_width  = st.slider("Petal Width (cm)",  0.1, 2.5, 1.3, 0.1)

    st.divider()
    st.caption("**Dataset:** Fisher's Iris Dataset (150 Samples)")
    st.caption("**Validation Strategy:** 80/20 Stratified Split")
    st.caption("**Preprocessing:** StandardScaler Normalization")


# 4. HERO SECTION & USER INPUT DISPLAY

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">Iris Machine Learning Studio</div>
    <div class="hero-subtitle">Interactive benchmarking and real-time inference across multiple classifier architectures.</div>
</div>
""", unsafe_allow_html=True)

# Live Input Metrics
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Sepal Length</div><div class="kpi-value">{sepal_length:.1f} cm</div></div>', unsafe_allow_html=True)
with kpi2:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Sepal Width</div><div class="kpi-value">{sepal_width:.1f} cm</div></div>', unsafe_allow_html=True)
with kpi3:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Petal Length</div><div class="kpi-value">{petal_length:.1f} cm</div></div>', unsafe_allow_html=True)
with kpi4:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">Petal Width</div><div class="kpi-value">{petal_width:.1f} cm</div></div>', unsafe_allow_html=True)

st.write("")


# 5. MODEL INFERENCE COMPUTATION

user_input = [[sepal_length, sepal_width, petal_length, petal_width]]
user_input_scaled = scaler.transform(user_input)

results = []
for name, model in trained_models.items():
    prediction = model.predict(user_input_scaled)
    predicted_class = target_names[prediction[0]].capitalize()
    
    probabilities = model.predict_proba(user_input_scaled)
    confidence = max(probabilities[0]) * 100

    metrics = model_metrics[name]

    results.append({
        "Model": name,
        "Prediction": predicted_class,
        "Confidence (%)": round(confidence, 2),
        "Accuracy (%)": round(metrics["Accuracy"] * 100, 2),
        "Precision (%)": round(metrics["Precision"] * 100, 2),
        "Recall (%)": round(metrics["Recall"] * 100, 2),
        "F1 Score (%)": round(metrics["F1"] * 100, 2)
    })

results_df = pd.DataFrame(results)


# 6. LIVE MODEL PREDICTION CARDS

cols = st.columns(4)
for i, row in results_df.iterrows():
    with cols[i]:
        st.markdown(f"""
        <div class="glass-card">
            <div class="card-header">{row['Model']}</div>
            <div class="card-pred">🌸 {row['Prediction']}</div>
            <div class="card-metric-row">
                <span class="card-metric-label">Confidence:</span>
                <span class="card-metric-val">{row['Confidence (%)']:.1f}%</span>
            </div>
            <div class="card-metric-row">
                <span class="card-metric-label">Accuracy:</span>
                <span class="card-metric-val">{row['Accuracy (%)']:.1f}%</span>
            </div>
            <div class="card-metric-row">
                <span class="card-metric-label">Precision:</span>
                <span class="card-metric-val">{row['Precision (%)']:.1f}%</span>
            </div>
            <div class="card-metric-row">
                <span class="card-metric-label">Recall:</span>
                <span class="card-metric-val">{row['Recall (%)']:.1f}%</span>
            </div>
            <div class="card-metric-row">
                <span class="card-metric-label">F1-Score:</span>
                <span class="card-metric-val">{row['F1 Score (%)']:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.write("")


# 7. ANALYTICS & INTERACTIVE VISUALIZATION TABS

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Prediction Confidence", 
    "📈 Performance Comparison", 
    "🌌 Dataset Feature Space", 
    "🌲 Tree Feature Importance"
])


# --- TAB 1: PREDICTION CONFIDENCE ---
with tab1:
    st.caption("Probability distribution of the winning class per model for current input parameters.")
    
    conf_chart = alt.Chart(results_df).mark_bar(
        cornerRadiusTopRight=6, 
        cornerRadiusBottomRight=6,
        color="#6366f1"
    ).encode(
        y=alt.Y("Model:N", title=None, sort="-x"),
        x=alt.X("Confidence (%):Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=["Model", "Prediction", "Confidence (%)"]
    ).properties(height=260)

    text = conf_chart.mark_text(
        align='left', baseline='middle', dx=5, color="#0f172a"
    ).encode(
        text=alt.Text("Confidence (%):Q", format=".1f")
    )

    st.altair_chart(conf_chart + text, use_container_width=True)


# --- TAB 2: MULTI-METRIC PERFORMANCE COMPARISON ---
with tab2:
    st.caption("Benchmark metrics evaluated on held-out test split (20% Stratified).")
    
    # Reshape dataset for grouped bar chart visualization
    metrics_melted = results_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"],
        var_name="Metric",
        value_name="Score (%)"
    )

    perf_chart = alt.Chart(metrics_melted).mark_bar(
        cornerRadiusTopLeft=4,
        cornerRadiusTopRight=4
    ).encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Score (%):Q", title="Score (%)", scale=alt.Scale(domain=[0, 105])),
        color=alt.Color("Metric:N", scale=alt.Scale(
            domain=["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"],
            range=["#6366f1", "#0284c7", "#10b981", "#a855f7"]
        )),
        xOffset="Metric:N",
        tooltip=["Model", "Metric", "Score (%)"]
    ).properties(height=340)

    st.altair_chart(perf_chart, use_container_width=True)


# --- TAB 3: DATASET DISTRIBUTION SCATTER ---
with tab3:
    st.caption("Mapping the input parameters directly over the Iris petal feature space.")
    
    user_sample = pd.DataFrame([{
        "petal length (cm)": petal_length,
        "petal width (cm)": petal_width,
        "sepal length (cm)": sepal_length,
        "sepal width (cm)": sepal_width,
        "species": "Your Input"
    }])

    combined_df = pd.concat([df_raw, user_sample], ignore_index=True)

    color_scale = alt.Scale(
        domain=["Setosa", "Versicolor", "Virginica", "Your Input"],
        range=["#a855f7", "#0284c7", "#10b981", "#ef4444"]
    )

    scatter = alt.Chart(combined_df).mark_circle().encode(
        x=alt.X("petal length (cm)", title="Petal Length (cm)"),
        y=alt.Y("petal width (cm)", title="Petal Width (cm)"),
        color=alt.Color("species:N", scale=color_scale, title="Species"),
        size=alt.condition(
            alt.datum.species == 'Your Input',
            alt.value(350),
            alt.value(75)
        ),
        opacity=alt.condition(
            alt.datum.species == 'Your Input',
            alt.value(1.0),
            alt.value(0.7)
        ),
        tooltip=["species", "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    ).properties(height=380).interactive()

    st.altair_chart(scatter, use_container_width=True)


# --- TAB 4: FEATURE IMPORTANCE ---
with tab4:
    st.caption("Gini feature importances calculated by Tree-based models.")
    
    rf_model = trained_models["Random Forest"]
    fi_df = pd.DataFrame({
        "Feature": [f.replace(" (cm)", "").title() for f in feature_names],
        "Importance (%)": rf_model.feature_importances_ * 100
    }).sort_values("Importance (%)", ascending=False)

    fi_chart = alt.Chart(fi_df).mark_bar(
        cornerRadiusTopRight=6,
        cornerRadiusBottomRight=6,
        color="#0284c7"
    ).encode(
        y=alt.Y("Feature:N", title=None, sort="-x"),
        x=alt.X("Importance (%):Q", title="Relative Weight (%)"),
        tooltip=["Feature", "Importance (%)"]
    ).properties(height=240)

    st.altair_chart(fi_chart, use_container_width=True)


# 8. DATA EXPORT TABULAR VIEW

st.divider()
with st.expander("📋 View Summary Table"):
    st.dataframe(results_df, use_container_width=True, hide_index=True)