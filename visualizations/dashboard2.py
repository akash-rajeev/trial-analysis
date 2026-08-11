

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

# custom css stuff
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Root reset ── */
html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    color: {TEXT_PRIMARY};
}}

/* ── App background ── */
.stApp {{
    background-color: {BG_DARK};
    background-image:
        linear-gradient(rgba(0,229,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,229,255,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {BG_PANEL} !important;
    border-right: 1px solid {GRID_LINE};
}}
[data-testid="stSidebar"] * {{
    color: {TEXT_PRIMARY} !important;
}}

/* ── Sidebar radio buttons ── */
[data-testid="stSidebar"] .stRadio label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {TEXT_MUTED} !important;
    padding: 6px 0;
    transition: color 0.2s;
}}
[data-testid="stSidebar"] .stRadio label:hover {{
    color: {ACCENT_CYAN} !important;
}}

/* ── Metric cards ── */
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

/* ── Select boxes & dropdowns ── */
.stSelectbox > div > div {{
    background: {BG_CARD};
    border: 1px solid {GRID_LINE};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
}}

/* ── Tabs ── */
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

/* ── Section headers ── */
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

/* ── Dividers ── */
hr {{
    border: none;
    border-top: 1px solid {GRID_LINE};
    margin: 24px 0;
}}

/* ── Insight callout boxes ── */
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
.insight-box strong {{
    color: {ACCENT_CYAN};
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: {BG_DARK}; }}
::-webkit-scrollbar-thumb {{ background: {GRID_LINE}; border-radius: 3px; }}
::-webkit-scrollbar-thumb:hover {{ background: {TEXT_MUTED}; }}
</style>
""", unsafe_allow_html=True)

# mpl dark theme, can change if want different think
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
            "title":         {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": "normal", "font": "DM Sans"},
            "axis": {
                "domainColor":     GRID_LINE,
                "gridColor":       GRID_LINE,
                "tickColor":       GRID_LINE,
                "labelColor":      TEXT_MUTED,
                "titleColor":      TEXT_MUTED,
                "labelFont":       "Space Mono",
                "titleFont":       "DM Sans",
                "labelFontSize":   10,
            },
            "legend": {
                "labelColor":      TEXT_PRIMARY,
                "titleColor":      TEXT_MUTED,
                "labelFont":       "Space Mono",
                "titleFont":       "DM Sans",
                "labelFontSize":   10,
                "strokeColor":     GRID_LINE,
                "fillColor":       BG_PANEL,
                "padding":         8,
            },
            "mark": {"tooltip": True},
        }
    }

alt.themes.register("dark_clinical", altair_dark_theme)
alt.themes.enable("dark_clinical")

# data loaders (cached)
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

                # ── metrics ──
                y_pred = (y_score >= 0.5).astype(int)
                for metric, val in {
                    'F1':      f1_score(y_test, y_pred, zero_division=0),
                    'ROC-AUC': roc_auc_score(y_test, y_score),
                    'PR-AUC':  average_precision_score(y_test, y_score),
                }.items():
                    rows_metrics.append(dict(modality=modality, phase=phase,
                                             model=model, metric=metric,
                                             value=round(val, 4)))

                # ── curves ──
                fpr, tpr, _       = roc_curve(y_test, y_score)
                precision, recall, _ = precision_recall_curve(y_test, y_score)
                for curve, (xs, ys) in {'ROC': (fpr, tpr), 'PR': (recall, precision)}.items():
                    for x, y in zip(xs, ys):
                        rows_curves.append(dict(modality=modality, phase=phase,
                                                model=model, curve=curve,
                                                x=float(x), y=float(y)))

                # ── score distribution ──
                for score, label in zip(y_score, y_test):
                    rows_dist.append(dict(modality=modality, phase=phase,
                                          model=model, y_score=float(score),
                                          label='Positive' if int(label) == 1 else 'Negative'))

    return (pd.DataFrame(rows_metrics),
            pd.DataFrame(rows_curves),
            pd.DataFrame(rows_dist))


#sidebar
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
        ["Overview", "EDA · Distributions", "EDA · Word Clouds",
         "EDA · Correlations", "Model · Metrics", "Model · Curves",
         "Model · Score Distributions"],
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


#helper section header
def section_header(label, title, sub=""):
    st.markdown(f"""
    <div class="section-label">{label}</div>
    <div class="section-title">{title}</div>
    <div class="section-sub">{sub}</div>
    """, unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


# section overview
if section == "Overview":
    section_header(
        "01 · OVERVIEW",
        "Trial Approval Forecasting",
        "Predicting clinical trial outcomes across three data modalities: tabular features, text descriptions, and MeSH terms."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modalities",  "3")
    c2.metric("Trial Phases", "4")
    c3.metric("Models",       "3")
    c4.metric("Tasks",        "2")

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="display:grid; grid-template-columns:1fr 1fr; gap:16px;">

      <div style="background:{BG_CARD}; border:1px solid {GRID_LINE}; border-radius:10px; padding:20px;">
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

      <div style="background:{BG_CARD}; border:1px solid {GRID_LINE}; border-radius:10px; padding:20px;">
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
            for s in ["Data Loading", "EDA", "Imputation", "Feature Eng.", "Modelling", "Evaluation"]
        ])}
      </div>
    </div>
    """, unsafe_allow_html=True)


# eda; distributions
elif section == "EDA · Distributions":
    section_header(
        "02 · EXPLORATORY DATA ANALYSIS",
        "Feature Distributions by Outcome",
        "Kernel density estimates of numeric features, split by trial approval outcome."
    )

    insight("""
    <strong>What to look for:</strong> High overlap between <em>passed</em> and
    <em>failed</em> distributions suggests tabular features alone have weak
    discriminative power — lending support to the semantic modality hypothesis.
    """)

    try:
        ta2 = load_trial_data()
        float_cols = [c for c in ta2.columns if ta2[c].dtype == float]

        ncols = 4
        nrows = int(np.ceil(len(float_cols) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows))
        axes = axes.flatten()

        for i, col in enumerate(float_cols):
            ax = axes[i]
            sns.kdeplot(ta2.loc[ta2['outcome'] == 0, col],
                        color='#ef5350', label='Failed', fill=True, alpha=0.25, ax=ax)
            sns.kdeplot(ta2.loc[ta2['outcome'] == 1, col],
                        color=ACCENT_CYAN, label='Passed', fill=True, alpha=0.25, ax=ax)
            ax.set_title(col, fontsize=8, pad=6)
            ax.set_xlabel(""); ax.set_ylabel("")
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7, framealpha=0.3)
            ax.grid(True, alpha=0.2)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.patch.set_facecolor(BG_CARD)
        plt.tight_layout(pad=1.5)
        st.pyplot(fig, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load trial data: `{e}`")
        st.info("Ensure your data files are available at `./data/all_task/`")


# eda; word clouds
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


# eda correlations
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
        ta_num = ta2.drop(columns=[c for c in drop_txt if c in ta2.columns])
        numeric = ta_num.select_dtypes(include='float64')
        corr = numeric.corr()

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


# model , metrics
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

        # summary metrics row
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


# ═════════════════════════════════════════════
# SECTION: Model · Curves
# ═════════════════════════════════════════════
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

        x_title = 'Recall' if sel_curve == 'PR' else 'False Positive Rate'
        y_title = 'Precision' if sel_curve == 'PR' else 'True Positive Rate'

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

        # baseline reference
        baseline_x = [0, 1]
        baseline_y = [0, 1] if sel_curve == 'ROC' else [0.5, 0.5]
        base_df = pd.DataFrame({'x': baseline_x, 'y': baseline_y})
        baseline = (
            alt.Chart(base_df)
            .mark_line(strokeDash=[4, 4], color=TEXT_MUTED, opacity=0.5)
            .encode(x='x:Q', y='y:Q')
        )

        st.altair_chart(chart + baseline, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not render curves: `{e}`")


#model curves
elif section == "Model · Score Distributions":
    section_header(
        "03 · MODEL EVALUATION",
        "Score Distributions by Label Class",
        "Predicted probability histograms for Positive and Negative samples. A well-calibrated model separates the two distributions."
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