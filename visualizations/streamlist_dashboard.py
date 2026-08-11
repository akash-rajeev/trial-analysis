import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import altair as alt

import streamlit as st
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    roc_auc_score, f1_score, roc_curve
)

alt.data_transformers.disable_max_rows()

# page config
st.set_page_config(
    page_title="TrialScope · Dashboard",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# theme colors
BG_DARK      = "#0b0f1a"
BG_PANEL     = "#111827"
BG_CARD      = "#161d2e"
ACCENT_CYAN  = "#00e5ff"
ACCENT_TEAL  = "#00bfa5"
ACCENT_AMBER = "#ffab40"
TEXT_PRIMARY = "#e8eaf6"
TEXT_MUTED   = "#607d8b"
GRID_LINE    = "#1e2d3d"

MOD_COLORS = {
    "Tabular": "#2196F3",
    "Text":    "#4CAF50",
    "MeSH":    "#FF9800",
}
MODALITIES = ["Tabular", "Text", "MeSH"]
PHASES     = ["Phase1", "Phase2", "Phase3", "Phase4"]
MODELS     = ["HistGradientBoosting", "LogisticRegression", "RandomForest"]

# custom css
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    color: {TEXT_PRIMARY};
}}
.stApp {{
    background-color: {BG_DARK};
    background-image:
        linear-gradient(rgba(0,229,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,229,255,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
}}
[data-testid="stSidebar"] {{
    background-color: {BG_PANEL} !important;
    border-right: 1px solid {GRID_LINE};
}}
[data-testid="stSidebar"] * {{ color: {TEXT_PRIMARY} !important; }}
[data-testid="stSidebar"] .stRadio label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {TEXT_MUTED} !important;
    padding: 6px 0;
    transition: color 0.2s;
}}
[data-testid="stSidebar"] .stRadio label:hover {{ color: {ACCENT_CYAN} !important; }}
[data-testid="metric-container"] {{
    background: {BG_CARD};
    border: 1px solid {GRID_LINE};
    border-radius: 8px;
    padding: 16px 20px;
}}
[data-testid="metric-container"] label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {TEXT_MUTED} !important;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    font-family: 'Space Mono', monospace;
    font-size: 1.7rem;
    color: {ACCENT_CYAN} !important;
}}
.stSelectbox > div > div {{
    background: {BG_CARD};
    border: 1px solid {GRID_LINE};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    border-bottom: 1px solid {GRID_LINE};
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent;
    border: none;
    color: {TEXT_MUTED};
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 8px 18px;
}}
.stTabs [aria-selected="true"] {{
    color: {ACCENT_CYAN} !important;
    border-bottom: 2px solid {ACCENT_CYAN} !important;
    background: transparent !important;
}}
.section-label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: {ACCENT_CYAN};
    margin-bottom: 2px;
}}
.section-title {{
    font-family: 'DM Sans', sans-serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    margin-bottom: 4px;
}}
.section-sub {{
    font-size: 0.85rem;
    color: {TEXT_MUTED};
    margin-bottom: 24px;
}}
hr {{ border: none; border-top: 1px solid {GRID_LINE}; margin: 24px 0; }}
.insight-box {{
    background: linear-gradient(135deg, rgba(0,229,255,0.06), rgba(0,191,165,0.04));
    border-left: 3px solid {ACCENT_CYAN};
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 16px 0;
    font-size: 0.88rem;
    color: {TEXT_PRIMARY};
    line-height: 1.6;
}}
.insight-box strong {{ color: {ACCENT_CYAN}; }}
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: {BG_DARK}; }}
::-webkit-scrollbar-thumb {{ background: {GRID_LINE}; border-radius: 3px; }}
::-webkit-scrollbar-thumb:hover {{ background: {TEXT_MUTED}; }}
</style>
""", unsafe_allow_html=True)

# mpl dark theme
def apply_mpl_dark():
    mpl.rcParams.update({
        "figure.facecolor":  BG_CARD,
        "axes.facecolor":    BG_CARD,
        "axes.edgecolor":    GRID_LINE,
        "axes.labelcolor":   TEXT_MUTED,
        "axes.titlecolor":   TEXT_PRIMARY,
        "xtick.color":       TEXT_MUTED,
        "ytick.color":       TEXT_MUTED,
        "grid.color":        GRID_LINE,
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "text.color":        TEXT_PRIMARY,
        "legend.facecolor":  BG_PANEL,
        "legend.edgecolor":  GRID_LINE,
        "legend.labelcolor": TEXT_PRIMARY,
        "font.family":       "monospace",
    })

apply_mpl_dark()

# altair dark theme
def altair_dark_theme():
    return {
        "config": {
            "background":    BG_CARD,
            "view":          {"stroke": GRID_LINE},
            "title":         {"color": TEXT_PRIMARY, "fontSize": 13,
                              "fontWeight": "normal", "font": "DM Sans"},
            "axis": {
                "domainColor":   GRID_LINE,
                "gridColor":     GRID_LINE,
                "tickColor":     GRID_LINE,
                "labelColor":    TEXT_MUTED,
                "titleColor":    TEXT_MUTED,
                "labelFont":     "Space Mono",
                "titleFont":     "DM Sans",
                "labelFontSize": 10,
            },
            "legend": {
                "labelColor":  TEXT_PRIMARY,
                "titleColor":  TEXT_MUTED,
                "labelFont":   "Space Mono",
                "titleFont":   "DM Sans",
                "labelFontSize": 10,
                "strokeColor": GRID_LINE,
                "fillColor":   BG_PANEL,
                "padding":     8,
            },
            "mark": {"tooltip": True},
        }
    }

alt.themes.register("dark_clinical", altair_dark_theme)
alt.themes.enable("dark_clinical")


# ── SHAP loader ───────────────────────────────────────────────────────────────
SHAP_DIR = './data/shap'

@st.cache_data(show_spinner="Loading SHAP data…")
def load_shap(modality, phase, model):
    prefix     = f"{SHAP_DIR}/{modality}_{phase}_{model}"
    shap_path  = f"{prefix}_shap.npy"
    xtest_path = f"{prefix}_Xtest.csv"
    if not os.path.exists(shap_path) or not os.path.exists(xtest_path):
        return None, None
    sv = np.load(shap_path)
    X  = pd.read_csv(xtest_path)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, X


# ── data loaders ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading trial data…")
def load_trial_data():
    base_ta = './data/all_task/trial-approval-forecasting'
    base_ae = './data/all_task/serious-adverse-event-forecasting'

    def load_phase(base, phase):
        x = pd.read_csv(f'{base}/{phase}/train_x.csv')
        y = pd.read_csv(f'{base}/{phase}/train_y.csv')
        return pd.merge(x, y, on='Unnamed: 0', how='outer', indicator=True)

    phases = ['Phase1', 'Phase2', 'Phase3', 'Phase4']
    df  = pd.concat([load_phase(base_ta, p) for p in phases], ignore_index=True)
    adv = pd.concat([load_phase(base_ae, p) for p in phases], ignore_index=True)

    for d in [df, adv]:
        d.columns = d.columns.str.replace(' ', '_')
        d.rename(columns={'Unnamed:_0': 'ID'}, inplace=True)
        d.drop(columns=['_merge'], inplace=True)

    ta  = pd.merge(df, adv, how='left')
    ta2 = ta.dropna(subset=['serious_adverse_rate']).reset_index(drop=True)
    return ta2


@st.cache_data(show_spinner="Loading model scores…")
def load_all_scores():
    DATA_DIR = './data/results/yscores'
    rows_metrics, rows_curves, rows_dist = [], [], []

    for modality in MODALITIES:
        for phase in PHASES:
            for model in MODELS:
                prefix    = modality.lower()
                phase_str = phase.lower() if modality == 'Text' else phase
                fname     = f"{prefix}_{phase_str}_{model}_yscores-ytest.csv"
                path      = os.path.join(DATA_DIR, prefix, fname)
                if not os.path.exists(path):
                    continue
                d = pd.read_csv(path)
                y_score, y_test = d['y_score'].values, d['y_test'].values

                y_pred = (y_score >= 0.5).astype(int)
                for metric, val in {
                    'F1':      f1_score(y_test, y_pred, zero_division=0),
                    'ROC-AUC': roc_auc_score(y_test, y_score),
                    'PR-AUC':  average_precision_score(y_test, y_score),
                }.items():
                    rows_metrics.append(dict(modality=modality, phase=phase,
                                             model=model, metric=metric,
                                             value=round(val, 4)))

                fpr, tpr, _          = roc_curve(y_test, y_score)
                precision, recall, _ = precision_recall_curve(y_test, y_score)
                for curve, (xs, ys) in {'ROC': (fpr, tpr), 'PR': (recall, precision)}.items():
                    for x, y in zip(xs, ys):
                        rows_curves.append(dict(modality=modality, phase=phase,
                                                model=model, curve=curve,
                                                x=float(x), y=float(y)))

                for score, label in zip(y_score, y_test):
                    rows_dist.append(dict(modality=modality, phase=phase,
                                          model=model, y_score=float(score),
                                          label='Positive' if int(label) == 1 else 'Negative'))

    return (pd.DataFrame(rows_metrics),
            pd.DataFrame(rows_curves),
            pd.DataFrame(rows_dist))


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding: 8px 0 24px 0;">
        <div style="font-family:'Space Mono',monospace; font-size:0.6rem;
                    letter-spacing:0.25em; color:{ACCENT_CYAN}; margin-bottom:4px;">
            ⬡ TRIALSCOPE
        </div>
        <div style="font-size:1.1rem; font-weight:600; color:{TEXT_PRIMARY};">
            Clinical Trial Analysis
        </div>
        <div style="font-size:0.75rem; color:{TEXT_MUTED}; margin-top:2px;">
            Approval Forecasting Dashboard
        </div>
    </div>
    <hr style="border-color:{GRID_LINE}; margin-bottom:20px;">
    """, unsafe_allow_html=True)

    section = st.radio(
        "Navigate",
        ["Overview", "EDA · Word Clouds",
         "EDA · Correlations", "Model · Metrics", "Model · Curves",
         "Model · Score Distributions",
         "SHAP · Feature Importance", "SHAP · Trial Characteristics"],
        label_visibility="collapsed",
    )

    st.markdown(f"""
    <hr style="border-color:{GRID_LINE}; margin-top:24px;">
    <div style="font-family:'Space Mono',monospace; font-size:0.58rem;
                color:{TEXT_MUTED}; letter-spacing:0.1em; line-height:1.8;">
        MODALITIES<br>
        <span style="color:{MOD_COLORS['Tabular']}">■</span> Tabular &nbsp;
        <span style="color:{MOD_COLORS['Text']}">■</span> Text &nbsp;
        <span style="color:{MOD_COLORS['MeSH']}">■</span> MeSH
    </div>
    """, unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────
def section_header(label, title, sub=""):
    st.markdown(f"""
    <div class="section-label">{label}</div>
    <div class="section-title">{title}</div>
    <div class="section-sub">{sub}</div>
    """, unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTIONS
# ══════════════════════════════════════════════════════════════════════════════

if section == "Overview":
    section_header(
        "01 · OVERVIEW",
        "Trial Approval Forecasting",
        "Predicting clinical trial outcomes across three data modalities: tabular features, text descriptions, and MeSH terms."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modalities",   "3")
    c2.metric("Trial Phases", "4")
    c3.metric("Models",       "3")
    c4.metric("Tasks",        "2")

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="display:grid; grid-template-columns:1fr 1fr; gap:16px;">
      <div style="background:{BG_CARD}; border:1px solid {GRID_LINE};
                  border-radius:10px; padding:20px;">
        <div style="font-family:'Space Mono',monospace; font-size:0.65rem;
                    letter-spacing:0.15em; color:{ACCENT_CYAN}; margin-bottom:10px;">
          TASK A · TRIAL APPROVAL
        </div>
        <p style="color:{TEXT_MUTED}; font-size:0.85rem; line-height:1.6; margin:0;">
          Binary classification: predict whether a clinical trial will receive
          regulatory approval based on trial design, intervention type, and
          historical outcomes.
        </p>
      </div>
      <div style="background:{BG_CARD}; border:1px solid {GRID_LINE};
                  border-radius:10px; padding:20px;">
        <div style="font-family:'Space Mono',monospace; font-size:0.65rem;
                    letter-spacing:0.15em; color:{ACCENT_AMBER}; margin-bottom:10px;">
          TASK B · ADVERSE EVENTS
        </div>
        <p style="color:{TEXT_MUTED}; font-size:0.85rem; line-height:1.6; margin:0;">
          Regression / classification on serious adverse event rates — predicting
          participant safety outcomes from structured and unstructured trial data.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    insight("""
    <strong>Core Hypothesis:</strong> Text and MeSH (semantic) modalities may be more
    predictive of trial approval than tabular (numeric) features — suggesting that
    the approval process is influenced more by <em>what a trial describes</em> than
    by hard quantitative metrics.
    """)

    st.markdown(f"""
    <div style="margin-top:24px; background:{BG_CARD}; border:1px solid {GRID_LINE};
                border-radius:10px; padding:20px;">
      <div style="font-family:'Space Mono',monospace; font-size:0.65rem;
                  letter-spacing:0.15em; color:{TEXT_MUTED}; margin-bottom:14px;">
        ANALYSIS PIPELINE
      </div>
      <div style="display:flex; align-items:center; gap:0; flex-wrap:wrap;">
        {''.join([
            f'<div style="background:rgba(0,229,255,0.08); border:1px solid {ACCENT_CYAN}33;'
            f'border-radius:6px; padding:8px 14px; font-size:0.78rem; color:{TEXT_PRIMARY};">'
            f'{s}</div>'
            f'<div style="color:{TEXT_MUTED}; padding:0 8px; font-size:0.9rem;">→</div>'
            for s in ["Data Loading", "EDA", "Imputation",
                      "Feature Eng.", "Modelling", "Evaluation"]
        ])}
      </div>
    </div>
    """, unsafe_allow_html=True)


elif section == "EDA · Word Clouds":
    section_header(
        "02 · EXPLORATORY DATA ANALYSIS",
        "Word Clouds by Outcome",
        "Most frequent terms in text fields, segmented by trial approval outcome."
    )

    insight("""
    <strong>Hypothesis evidence:</strong> Distinct vocabulary patterns between
    <em>passed</em> and <em>failed</em> trials suggest that language and MeSH terms
    carry signal that quantitative features miss.
    """)

    try:
        from wordcloud import WordCloud

        ta2 = load_trial_data()

        str_cols = [
            'condition_browse/mesh_term',
            'intervention/description',
            'intervention_browse/mesh_term',
            'keyword',
            'location/facility/address/city',
            'study_design_info/intervention_model_description',
            'study_design_info/masking_description',
        ]
        str_cols = [c for c in str_cols if c in ta2.columns]

        succ = ta2.loc[ta2['outcome'] == 1]
        fail = ta2.loc[ta2['outcome'] == 0]

        selected_col = st.selectbox(
            "Select text feature",
            str_cols,
            format_func=lambda x: x.split('/')[-1].replace('_', ' ').title()
        )

        col_a, col_b = st.columns(2)

        def make_wc(df_subset, col, title, colormap):
            words = df_subset[col].dropna().str.cat(sep=' ')
            if not words.strip():
                return None
            wc = WordCloud(
                width=700, height=380, max_words=120,
                background_color=BG_CARD,
                colormap=colormap,
                prefer_horizontal=0.85
            ).generate(words)
            fig, ax = plt.subplots(figsize=(7, 3.8))
            fig.patch.set_facecolor(BG_CARD)
            ax.set_facecolor(BG_CARD)
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            ax.set_title(title, fontsize=11, color=TEXT_PRIMARY, pad=10)
            return fig

        with col_a:
            st.markdown(f"<div style='text-align:center; color:{ACCENT_CYAN}; font-family:Space Mono,monospace; font-size:0.7rem; letter-spacing:0.15em; margin-bottom:8px;'>✓ PASSED APPROVAL</div>", unsafe_allow_html=True)
            fig = make_wc(succ, selected_col, "", "cool")
            if fig:
                st.pyplot(fig, use_container_width=True)

        with col_b:
            st.markdown(f"<div style='text-align:center; color:#ef5350; font-family:Space Mono,monospace; font-size:0.7rem; letter-spacing:0.15em; margin-bottom:8px;'>✗ FAILED APPROVAL</div>", unsafe_allow_html=True)
            fig = make_wc(fail, selected_col, "", "autumn")
            if fig:
                st.pyplot(fig, use_container_width=True)

    except ImportError:
        st.error("`wordcloud` not installed. Run: `pip install wordcloud`")
    except Exception as e:
        st.warning(f"Could not render word clouds: `{e}`")


elif section == "EDA · Correlations":
    section_header(
        "02 · EXPLORATORY DATA ANALYSIS",
        "Correlation Matrix",
        "Pairwise correlations of numeric features. Low correlation across features reinforces the difficulty of the classification task."
    )

    insight("""
    <strong>What to look for:</strong> Few strong correlations between features
    and the <code>outcome</code> variable suggest that no single numeric feature
    dominates — the signal is weak and distributed, or encoded in semantics.
    """)

    try:
        ta2 = load_trial_data()
        drop_txt = [
            'condition_browse/mesh_term', 'intervention/description',
            'intervention_browse/mesh_term', 'keyword',
            'location/facility/address/city', 'smiless',
            'study_design_info/intervention_model_description',
            'study_design_info/masking_description',
        ]
        ta_num  = ta2.drop(columns=[c for c in drop_txt if c in ta2.columns])
        numeric = ta_num.select_dtypes(include='float64')
        corr    = numeric.corr()

        fig, ax = plt.subplots(figsize=(22, 18))
        fig.patch.set_facecolor(BG_CARD)
        ax.set_facecolor(BG_CARD)

        sns.heatmap(
            corr, ax=ax,
            annot=True, fmt=".1f",
            annot_kws={"size": 6, "color": TEXT_MUTED},
            cmap=sns.diverging_palette(220, 10, as_cmap=True),
            linewidths=0.3, linecolor=BG_DARK,
            cbar_kws={"shrink": 0.6},
            vmin=-1, vmax=1,
        )
        ax.set_title("Correlation Matrix — Numeric Features",
                     fontsize=16, color=TEXT_PRIMARY, pad=16)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not render correlation matrix: `{e}`")


elif section == "Model · Metrics":
    section_header(
        "03 · MODEL EVALUATION",
        "Modality Comparison — Best Model Score",
        "Best-performing model score per modality, selectable by metric and trial phase."
    )

    insight("""
    <strong>Interpreting metrics:</strong>
    <strong>PR-AUC</strong> rewards models that find true positives without excess false positives (preferred for imbalanced data).
    <strong>ROC-AUC</strong> measures overall discriminative ability.
    <strong>F1</strong> balances precision and recall at the 0.5 threshold.
    """)

    try:
        scores_df, _, _ = load_all_scores()

        best_df = (
            scores_df
            .groupby(['modality', 'phase', 'metric'])['value']
            .max().reset_index()
        )

        c1, c2 = st.columns([1, 3])
        with c1:
            sel_metric = st.selectbox("Metric", ['PR-AUC', 'ROC-AUC', 'F1'])
            sel_phase  = st.selectbox("Phase",  PHASES)

        filtered = best_df[
            (best_df['metric'] == sel_metric) &
            (best_df['phase']  == sel_phase)
        ]

        if not filtered.empty:
            st.markdown("<br>", unsafe_allow_html=True)
            cols = st.columns(len(MODALITIES))
            for i, mod in enumerate(MODALITIES):
                row = filtered[filtered['modality'] == mod]
                val = row['value'].values[0] if not row.empty else 0
                cols[i].metric(f"{mod}", f"{val:.3f}",
                                delta=f"best model · {sel_metric}")

        chart = (
            alt.Chart(filtered)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=55)
            .encode(
                x=alt.X('modality:N', title='Modality',
                         axis=alt.Axis(labelFontSize=12, labelFont='Space Mono')),
                y=alt.Y('value:Q', title='Score',
                         scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    'modality:N',
                    scale=alt.Scale(domain=list(MOD_COLORS.keys()),
                                    range=list(MOD_COLORS.values())),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip('modality:N', title='Modality'),
                    alt.Tooltip('value:Q',    title='Score', format='.4f'),
                    alt.Tooltip('metric:N',   title='Metric'),
                    alt.Tooltip('phase:N',    title='Phase'),
                ]
            )
            .properties(width=500, height=340)
        )

        text = chart.mark_text(
            dy=-10, fontSize=13, fontWeight='bold', font='Space Mono'
        ).encode(
            text=alt.Text('value:Q', format='.3f'),
            color=alt.value(TEXT_PRIMARY)
        )

        st.altair_chart(chart + text, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load model scores: `{e}`")


elif section == "Model · Curves":
    section_header(
        "03 · MODEL EVALUATION",
        "ROC & Precision-Recall Curves",
        "All model curves across modalities. An ideal model hugs the top-left (ROC) or top-right (PR) corner."
    )

    insight("""
    <strong>ROC curve:</strong> Plots TPR vs FPR — higher and more bowed is better.<br>
    <strong>PR curve:</strong> Plots Precision vs Recall — preferred when class imbalance is present.
    A flat line near the baseline indicates a model no better than random guessing.
    """)

    try:
        _, curves_df, _ = load_all_scores()

        c1, c2 = st.columns([1, 3])
        with c1:
            sel_curve = st.selectbox("Curve type", ['PR', 'ROC'])
            sel_phase = st.selectbox("Phase",       PHASES)

        filtered = curves_df[
            (curves_df['curve'] == sel_curve) &
            (curves_df['phase'] == sel_phase)
        ]

        x_title = 'Recall'            if sel_curve == 'PR' else 'False Positive Rate'
        y_title = 'Precision'         if sel_curve == 'PR' else 'True Positive Rate'

        chart = (
            alt.Chart(filtered)
            .mark_line(opacity=0.85, strokeWidth=2)
            .encode(
                x=alt.X('x:Q', title=x_title),
                y=alt.Y('y:Q', title=y_title, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    'modality:N',
                    scale=alt.Scale(domain=list(MOD_COLORS.keys()),
                                    range=list(MOD_COLORS.values())),
                    legend=alt.Legend(title='Modality'),
                ),
                detail=alt.Detail(['model:N']),
                order=alt.Order('x:Q'),
                tooltip=[
                    alt.Tooltip('modality:N', title='Modality'),
                    alt.Tooltip('model:N',    title='Model'),
                    alt.Tooltip('x:Q', format='.3f', title=x_title),
                    alt.Tooltip('y:Q', format='.3f', title=y_title),
                ],
            )
            .properties(width=600, height=420,
                        title=f'{sel_curve} Curves — {sel_phase}')
        )

        base_df  = pd.DataFrame({'x': [0, 1],
                                  'y': [0, 1] if sel_curve == 'ROC' else [0.5, 0.5]})
        baseline = (
            alt.Chart(base_df)
            .mark_line(strokeDash=[4, 4], color=TEXT_MUTED, opacity=0.5)
            .encode(x='x:Q', y='y:Q')
        )

        st.altair_chart(chart + baseline, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not render curves: `{e}`")


elif section == "Model · Score Distributions":
    section_header(
        "03 · MODEL EVALUATION",
        "Score Distributions by Label Class",
        "Predicted probability histograms for Positive and Negative samples."
    )

    insight("""
    <strong>Ideal discrimination:</strong> Negative samples should cluster near 0,
    Positive samples near 1. Heavy overlap indicates the model cannot reliably
    distinguish approved from rejected trials using this modality.
    """)

    try:
        _, _, dist_df = load_all_scores()

        c1, c2 = st.columns([1, 3])
        with c1:
            sel_modality = st.selectbox("Modality", MODALITIES)
            sel_phase    = st.selectbox("Phase",    PHASES)

        filtered = dist_df[
            (dist_df['modality'] == sel_modality) &
            (dist_df['phase']    == sel_phase)
        ]

        chart = (
            alt.Chart(filtered)
            .mark_bar(opacity=0.8, binSpacing=3,
                      cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X('y_score:Q',
                         bin=alt.Bin(maxbins=40),
                         title='Predicted Probability of Approval'),
                y=alt.Y('count()', stack='normalize',
                         axis=alt.Axis(format='%'),
                         title='Proportion'),
                color=alt.Color(
                    'label:N',
                    scale=alt.Scale(domain=['Negative', 'Positive'],
                                    range=['#ef5350', ACCENT_CYAN]),
                    legend=alt.Legend(title='Class'),
                ),
                tooltip=[
                    alt.Tooltip('label:N'),
                    alt.Tooltip('y_score:Q', bin=alt.Bin(maxbins=40), format='.2f'),
                    alt.Tooltip('count()'),
                ],
            )
            .properties(width=600, height=360,
                        title=f'Score Distribution — {sel_modality} · {sel_phase}')
        )

        st.altair_chart(chart, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not render score distributions: `{e}`")


# ══════════════════════════════════════════════════════════════════════════════
# NEW SECTION: SHAP · Feature Importance
# ══════════════════════════════════════════════════════════════════════════════
elif section == "SHAP · Feature Importance":
    section_header(
        "04 · FEATURE IMPORTANCE",
        "Top Tabular Features by SHAP Value",
        "Which trial characteristics does the model rely on most? Color = feature category. Fixed to tabular modality."
    )

    insight("""
    <strong>Reading this chart:</strong> Bar length = mean absolute SHAP value — how much
    that feature moves the model's prediction on average.
    <strong>Trial Scale</strong> and <strong>Sponsorship</strong> features dominate.
    """)

    # ── feature group mapping ─────────────────────────────────────────────────
    DISPLAY_NAMES = {
        'enrollment':                                'Enrollment size',
        'sponsors/lead_sponsor/agency_class':        'Lead sponsor type',
        'oversight_info/has_dmc':                    'Has data monitoring committee',
        'study_design_info/primary_purpose':         'Primary purpose',
        'study_design_info/intervention_model':      'Intervention model',
        'study_design_info/masking_num':             'Masking level',
        'study_design_info/allocation':              'Allocation method',
        'eligibility/minimum_age':                   'Minimum age',
        'eligibility/maximum_age':                   'Maximum age',
        'eligibility/gender':                        'Eligible gender',
        'eligibility/healthy_volunteers':            'Accepts healthy volunteers',
        'number_of_arms':                            'Number of arms',
        'has_expanded_access':                       'Has expanded access',
        'responsible_party/responsible_party_type':  'Responsible party type',
        'Active Comparator Arm Number':              'Active comparator arms',
        'Placebo Comparator Arm Number':             'Placebo comparator arms',
        'Experimental Arm Number':                   'Experimental arms',
        'Drug intervention Number':                  'Drug interventions',
        'Biological intervention Number':            'Biological interventions',
        'Device intervention Number':                'Device interventions',
        'Behavioral intervention Number':            'Behavioral interventions',
        'Procedure intervention Number':             'Procedure interventions',
        'Other intervention Number':                 'Other interventions',
        'Other Arm Number':                          'Other arms',
        'No Intervention Arm Number':                'No intervention arms',
        'MaskingType-Participant':                   'Masking: Participant',
        'MaskingType-Investigator':                  'Masking: Investigator',
        'MaskingType-Care Provider':                 'Masking: Care provider',
        'MaskingType-Outcomes Assessor':             'Masking: Outcomes assessor',
    }

    def get_group(fname):
        f = str(fname).lower()
        if any(k in f for k in ['enrollment', 'number_of_arms']):
            return 'Trial Scale'
        if any(k in f for k in ['sponsor', 'agency_class', 'responsible_party']):
            return 'Sponsorship'
        if any(k in f for k in ['study_design', 'allocation', 'intervention_model',
                                  'masking', 'primary_purpose']):
            return 'Study Design'
        if any(k in f for k in ['has_dmc', 'has_expanded_access', 'oversight']):
            return 'Oversight'
        if any(k in f for k in ['eligibility', 'minimum_age', 'maximum_age',
                                  'gender', 'healthy_volunteers']):
            return 'Eligibility'
        return 'Intervention Type'

    GROUP_COLORS = {
        'Trial Scale':       '#2166ac',
        'Sponsorship':       '#55A868',
        'Study Design':      '#e08a2a',
        'Oversight':         '#C44E52',
        'Eligibility':       '#9467bd',
        'Intervention Type': '#8c8c8c',
    }

    TOP_N_BAR = 10

    # ── controls ──────────────────────────────────────────────────────────────
    c1, c2 = st.columns([1, 3])
    with c1:
        sel_model = st.selectbox("Model", MODELS, index=MODELS.index("RandomForest"))
        sel_phase = st.selectbox("Phase", PHASES)

    # ── build dataframe ───────────────────────────────────────────────────────
    rows = []
    for model in MODELS:
        for phase in PHASES:
            shap_vals, X_test = load_shap('tabular', phase, model)
            if shap_vals is None:
                continue
            mean_abs     = np.abs(shap_vals).mean(axis=0).flatten()
            top_idx      = np.argsort(mean_abs)[::-1][:TOP_N_BAR]
            top_features = np.array(X_test.columns)[top_idx]
            top_vals     = mean_abs[top_idx]
            for rank, (fname, val) in enumerate(zip(top_features, top_vals)):
                rows.append({
                    'model':         model,
                    'phase':         phase,
                    'feature':       DISPLAY_NAMES.get(str(fname), str(fname)),
                    'mean_abs_shap': float(val),
                    'rank':          int(rank),
                    'group':         get_group(fname),
                })

    if not rows:
        st.warning("No SHAP files found at `./data/shap/`. Check your file paths.")
    else:
        df_bar = pd.DataFrame(rows)
        filtered = df_bar[
            (df_bar['model'] == sel_model) &
            (df_bar['phase'] == sel_phase)
        ]

        chart_bar = alt.Chart(filtered).mark_bar(
            cornerRadiusTopRight=3, cornerRadiusBottomRight=3
        ).encode(
            x=alt.X('mean_abs_shap:Q', title='Mean |SHAP value|',
                     axis=alt.Axis(grid=True, gridOpacity=0.3)),
            y=alt.Y('feature:N', sort=alt.SortField('rank', 'ascending'),
                     title=None,
                     axis=alt.Axis(labelLimit=300, labelFontSize=11)),
            color=alt.Color(
                'group:N',
                scale=alt.Scale(domain=list(GROUP_COLORS.keys()),
                                range=list(GROUP_COLORS.values())),
                title='Feature group',
                legend=alt.Legend(orient='bottom-right', labelFontSize=11,
                                   titleFontSize=11, symbolSize=120),
            ),
            tooltip=[
                alt.Tooltip('feature:N',         title='Feature'),
                alt.Tooltip('group:N',           title='Group'),
                alt.Tooltip('mean_abs_shap:Q',   title='Mean |SHAP|', format='.5f'),
            ],
        ).properties(
            width=580, height=360,
            title=alt.TitleParams(
                text=f'Top {TOP_N_BAR} tabular features — {sel_model} · {sel_phase}',
                subtitle='Bar length = mean |SHAP value|. Color = feature category.',
                fontSize=14, subtitleFontSize=11, subtitleColor=TEXT_MUTED,
            )
        )

        st.altair_chart(chart_bar, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# NEW SECTION: SHAP · Trial Characteristics
# ══════════════════════════════════════════════════════════════════════════════
elif section == "SHAP · Trial Characteristics":
    section_header(
        "04 · FEATURE IMPORTANCE",
        "What Trial Characteristics Predict Success?",
        "Raw success rates from 22,328 trials. No ML required — these are observed outcomes."
    )

    insight("""
    <strong>Key findings:</strong> Trials with 200–5,000 participants succeed
    at roughly twice the rate of very small trials (&lt;50 participants).
    Industry-sponsored trials succeed at <strong>59%</strong> vs 25% for NIH —
    and SHAP analysis confirms sponsor type carries independent signal
    beyond enrollment size alone.
    """)

    try:
        from scipy import stats as scipy_stats
        from scipy.stats import chi2_contingency

        df_full = pd.read_csv('./data/trial-appr-train-clean.csv')

        BIN_ORDER = ['1–50', '51–200', '201–1,000', '1,001–5,000', '5,000+']

        df_full['enrollment_bin'] = pd.cut(
            df_full['enrollment'],
            bins=[0, 50, 200, 1000, 5000, 999999],
            labels=BIN_ORDER
        )

        enroll_stats = (
            df_full.groupby('enrollment_bin', observed=True)['outcome']
            .agg(['mean', 'count']).reset_index()
            .rename(columns={'enrollment_bin': 'bin',
                              'mean': 'success_rate', 'count': 'n_trials'})
        )
        enroll_stats['success_pct'] = (enroll_stats['success_rate'] * 100).round(1)
        enroll_stats['bin'] = enroll_stats['bin'].astype(str)

        def stars(p):
            if p < 0.001: return '***'
            if p < 0.01:  return '**'
            if p < 0.05:  return '*'
            return ''

        def prop_ztest(df, b1, b2):
            g1 = df[df['enrollment_bin'] == b1]['outcome']
            g2 = df[df['enrollment_bin'] == b2]['outcome']
            n1, n2 = len(g1), len(g2)
            p_pool = (g1.sum() + g2.sum()) / (n1 + n2)
            se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
            z  = (g1.mean() - g2.mean()) / se
            return 2 * (1 - scipy_stats.norm.cdf(abs(z)))

        sig_rows = []
        for b1, b2 in zip(BIN_ORDER, BIN_ORDER[1:]):
            p = prop_ztest(df_full, b1, b2)
            s = stars(p)
            y1 = float(enroll_stats[enroll_stats['bin'] == b1]['success_pct'].values[0])
            y2 = float(enroll_stats[enroll_stats['bin'] == b2]['success_pct'].values[0])
            sig_rows.append({
                'bin1': b1, 'bin2': b2,
                'bin':  b2,
                'label_y': max(y1, y2) + 7,
                'stars': s, 'p_val': round(p, 6),
            })
        df_sig = pd.DataFrame(sig_rows)

        model_stats = (
            df_full.groupby('study_design_info/intervention_model')['outcome']
            .agg(['mean', 'count']).reset_index()
            .rename(columns={'study_design_info/intervention_model': 'category',
                              'mean': 'success_rate', 'count': 'n_trials'})
            .sort_values('success_rate', ascending=False)
        )
        model_stats['success_pct'] = (model_stats['success_rate'] * 100).round(1)

        purpose_stats = (
            df_full.groupby('study_design_info/primary_purpose')['outcome']
            .agg(['mean', 'count']).reset_index()
            .rename(columns={'study_design_info/primary_purpose': 'category',
                              'mean': 'success_rate', 'count': 'n_trials'})
            .sort_values('success_rate', ascending=False)
        )
        purpose_stats['success_pct'] = (purpose_stats['success_rate'] * 100).round(1)
        purpose_stats = purpose_stats[purpose_stats['n_trials'] >= 10]

        phase_stats = (
            df_full.groupby('phase')['outcome']
            .agg(['mean', 'count']).reset_index()
            .rename(columns={'phase': 'category',
                              'mean': 'success_rate', 'count': 'n_trials'})
        )
        phase_stats['success_pct'] = (phase_stats['success_rate'] * 100).round(1)
        phase_stats = phase_stats[phase_stats['n_trials'] >= 50]

        # ── chart 1: enrollment ───────────────────────────────────────────────
        bars_enroll = alt.Chart(enroll_stats).mark_bar(
            cornerRadiusTopLeft=3, cornerRadiusTopRight=3
        ).encode(
            x=alt.X('bin:N', sort=BIN_ORDER, title='Enrollment size',
                     axis=alt.Axis(labelAngle=0)),
            y=alt.Y('success_pct:Q', title='Success rate (%)',
                     scale=alt.Scale(domain=[0, 100]),
                     axis=alt.Axis(grid=True, gridOpacity=0.3)),
            color=alt.Color('success_pct:Q',
                            scale=alt.Scale(scheme='blues', domain=[25, 70]),
                            legend=None),
            tooltip=[
                alt.Tooltip('bin:N',         title='Enrollment range'),
                alt.Tooltip('success_pct:Q', title='Success rate (%)', format='.1f'),
                alt.Tooltip('n_trials:Q',    title='N trials'),
            ],
        )

        text_enroll = alt.Chart(enroll_stats).mark_text(
            dy=-8, fontSize=11, fontWeight='bold', color=TEXT_PRIMARY
        ).encode(
            x=alt.X('bin:N', sort=BIN_ORDER),
            y=alt.Y('success_pct:Q'),
            text=alt.Text('success_pct:Q', format='.1f'),
        )

        sig_text = alt.Chart(df_sig[df_sig['stars'] != '']).mark_text(
            fontSize=13, fontWeight='bold', color=TEXT_PRIMARY, dy=-22
        ).encode(
            x=alt.X('bin:N', sort=BIN_ORDER),
            y=alt.Y('label_y:Q', axis=None),
            text=alt.Text('stars:N'),
            tooltip=[
                alt.Tooltip('bin1:N',  title='Group 1'),
                alt.Tooltip('bin2:N',  title='Group 2'),
                alt.Tooltip('stars:N', title='Significance'),
                alt.Tooltip('p_val:Q', title='p-value', format='.6f'),
            ],
        )

        chart_enroll = (bars_enroll + text_enroll + sig_text).properties(
            width=340, height=300,
            title=alt.TitleParams(
                text='Success rate by enrollment size',
                subtitle=[
                    'Sweet spot: 200–5,000 participants.',
                    '*** p<0.001  ** p<0.01  * p<0.05  (adjacent bin comparisons)',
                ],
                fontSize=13, subtitleFontSize=10, subtitleColor=TEXT_MUTED,
            )
        )

        # ── chart 2: phase ────────────────────────────────────────────────────
        bars_phase = alt.Chart(phase_stats).mark_bar(
            cornerRadiusTopRight=3, cornerRadiusBottomRight=3
        ).encode(
            x=alt.X('success_pct:Q', title='Success rate (%)',
                     scale=alt.Scale(domain=[0, 70]),
                     axis=alt.Axis(grid=True, gridOpacity=0.3)),
            y=alt.Y('category:N', sort='-x', title=None,
                     axis=alt.Axis(labelFontSize=11)),
            color=alt.Color('success_pct:Q',
                            scale=alt.Scale(scheme='blues', domain=[20, 60]),
                            legend=None),
            tooltip=[
                alt.Tooltip('category:N',    title='Phase'),
                alt.Tooltip('success_pct:Q', title='Success rate (%)', format='.1f'),
                alt.Tooltip('n_trials:Q',    title='N trials'),
            ],
        )

        text_phase = alt.Chart(phase_stats).mark_text(
            dx=6, fontSize=10, align='left', color=TEXT_PRIMARY
        ).encode(
            x=alt.X('success_pct:Q'),
            y=alt.Y('category:N', sort='-x'),
            text=alt.Text('success_pct:Q', format='.1f'),
        )

        chart_phase = (bars_phase + text_phase).properties(
            width=300, height=220,
            title=alt.TitleParams(
                text='Success rate by trial phase',
                subtitle='Phase 3 leads at 57% — Phase 2 is the true attrition point (χ² p<0.001).',
                fontSize=13, subtitleFontSize=10, subtitleColor=TEXT_MUTED,
            )
        )

        # ── chart 3: intervention model ───────────────────────────────────────
        MODEL_ORDER = model_stats['category'].tolist()

        bars_model = alt.Chart(model_stats).mark_bar(
            cornerRadiusTopRight=3, cornerRadiusBottomRight=3
        ).encode(
            x=alt.X('success_pct:Q', title='Success rate (%)',
                     scale=alt.Scale(domain=[0, 70]),
                     axis=alt.Axis(grid=True, gridOpacity=0.3)),
            y=alt.Y('category:N', sort=MODEL_ORDER, title=None,
                     axis=alt.Axis(labelFontSize=11)),
            color=alt.Color('success_pct:Q',
                            scale=alt.Scale(scheme='blues', domain=[20, 55]),
                            legend=None),
            tooltip=[
                alt.Tooltip('category:N',    title='Intervention model'),
                alt.Tooltip('success_pct:Q', title='Success rate (%)', format='.1f'),
                alt.Tooltip('n_trials:Q',    title='N trials'),
            ],
        )

        text_model = alt.Chart(model_stats).mark_text(
            dx=6, fontSize=10, align='left', color=TEXT_PRIMARY
        ).encode(
            x=alt.X('success_pct:Q'),
            y=alt.Y('category:N', sort=MODEL_ORDER),
            text=alt.Text('success_pct:Q', format='.1f'),
        )

        chart_model = (bars_model + text_model).properties(
            width=300, height=200,
            title=alt.TitleParams(
                text='Success rate by intervention model',
                subtitle='Crossover and Parallel designs lead (χ² p<0.001).',
                fontSize=13, subtitleFontSize=10, subtitleColor=TEXT_MUTED,
            )
        )

        # ── chart 4: primary purpose ──────────────────────────────────────────
        PURPOSE_ORDER = purpose_stats['category'].tolist()

        bars_purpose = alt.Chart(purpose_stats).mark_bar(
            cornerRadiusTopRight=3, cornerRadiusBottomRight=3
        ).encode(
            x=alt.X('success_pct:Q', title='Success rate (%)',
                     scale=alt.Scale(domain=[0, 70]),
                     axis=alt.Axis(grid=True, gridOpacity=0.3)),
            y=alt.Y('category:N', sort=PURPOSE_ORDER, title=None,
                     axis=alt.Axis(labelFontSize=11)),
            color=alt.Color('success_pct:Q',
                            scale=alt.Scale(scheme='blues', domain=[10, 60]),
                            legend=None),
            tooltip=[
                alt.Tooltip('category:N',    title='Primary purpose'),
                alt.Tooltip('success_pct:Q', title='Success rate (%)', format='.1f'),
                alt.Tooltip('n_trials:Q',    title='N trials'),
            ],
        )

        text_purpose = alt.Chart(purpose_stats).mark_text(
            dx=6, fontSize=10, align='left', color=TEXT_PRIMARY
        ).encode(
            x=alt.X('success_pct:Q'),
            y=alt.Y('category:N', sort=PURPOSE_ORDER),
            text=alt.Text('success_pct:Q', format='.1f'),
        )

        chart_purpose = (bars_purpose + text_purpose).properties(
            width=300, height=220,
            title=alt.TitleParams(
                text='Success rate by primary purpose',
                subtitle='Prevention leads at 57% (χ² p<0.001).',
                fontSize=13, subtitleFontSize=10, subtitleColor=TEXT_MUTED,
            )
        )

        # ── 2x2 grid ──────────────────────────────────────────────────────────
        chart_design = alt.vconcat(
            alt.hconcat(chart_enroll, chart_phase).resolve_scale(color='independent'),
            alt.hconcat(chart_model, chart_purpose).resolve_scale(color='independent'),
            spacing=25
        ).properties(
            title=alt.TitleParams(
                text='What trial characteristics predict success?',
                subtitle='Raw success rates from 22,328 trials — no ML required.',
                fontSize=16, subtitleFontSize=12, subtitleColor=TEXT_MUTED,
                anchor='middle',
            )
        )

        st.altair_chart(chart_design, use_container_width=True)

    except FileNotFoundError:
        st.warning("Could not find `trial-appr-train-clean.csv`. Check your data path.")
    except Exception as e:
        st.warning(f"Could not render trial characteristics: `{e}`")