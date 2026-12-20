import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time
import sys
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# =========================================================
# PROJECT PATHS AND PAGE CONFIG
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

/* =========================================================
   CIPHERGUARD THEME - single consolidated stylesheet
   Rule: every light text colour sits on a dark surface.
   ========================================================= */
:root {
  --bg:#090817; --panel:#17132f; --panel2:#211943; --field:#211943; --field-hover:#2b2058;
  --line:#49366f; --line2:#76539a;
  --purple:#a66bff; --pink:#ff69c8; --blue:#4d9dff; --cyan:#7ce7ff;
  --text:#f8f5ff; --soft:#e6dcf5; --muted:#cfc3e6; --accent-text:#ff9de1;
}

/* ---------- Base ---------- */
html, body, .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea { font-family:'Inter',sans-serif; }
.stApp { background:radial-gradient(ellipse at 12% 0%,#382064 0%,#191331 38%,#090817 78%); }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { color:var(--soft) !important; }
[data-testid="stHeader"] { background:rgba(9,8,23,.72); }
[data-testid="stHeader"] *, [data-testid="stToolbar"] *, [data-testid="stStatusWidget"] * { color:var(--soft) !important; }
hr { border-color:#49345f; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background:linear-gradient(180deg,#21143d 0%,#100d25 100%); border-right:1px solid #52366f; }
[data-testid="stSidebar"] * { color:#f4edff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:10px 12px; border-radius:11px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:linear-gradient(90deg,#4a2365,#282052); }

/* ---------- Headings, text, links, code ---------- */
h1 { color:#fff !important; font-size:2.25rem !important; font-weight:900 !important; letter-spacing:-1.1px; }
h2, h3, h4, h5, h6 { color:#f7f0ff !important; font-weight:800 !important; }
[data-testid="stHeading"], [data-testid="stHeading"] * { color:#f7f0ff !important; }
[data-testid="stMarkdownContainer"] a { color:#8fd3ff !important; }
[data-testid="stMarkdownContainer"] code, [data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code {
  background:#1a1436 !important; color:#ffd0f2 !important; border-radius:8px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *, .stCaption, small { color:var(--muted) !important; }
[data-testid="stText"], [data-testid="stText"] * { color:var(--soft) !important; }

/* ---------- Widget labels / help text ---------- */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
.stApp label, .stApp label * { color:#eee5ff !important; }
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] * { color:var(--muted) !important; }

/* ---------- Metrics ---------- */
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(54,34,83,.98),rgba(24,20,52,.99)); padding:17px 19px; border-radius:17px; border:1px solid #63447e; box-shadow:0 12px 32px #05040e77; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color:#d5c4eb !important; font-size:.86rem !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color:#fff !important; font-weight:850 !important; }
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * { color:#82e8ff !important; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius:12px; font-weight:800; min-height:2.8em; border:1px solid #e28bda;
  background:linear-gradient(105deg,#873fe1 0%,#bd4fae 48%,#3d78e9 100%);
  color:#fff !important; box-shadow:0 7px 22px #8b39bd55; transition:.2s ease; }
.stButton > button *, .stDownloadButton > button * { color:#fff !important; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#ffc1ec; color:#fff !important; transform:translateY(-2px); box-shadow:0 10px 28px #bd4fae77; }
.stButton > button:disabled, .stDownloadButton > button:disabled { opacity:.55; }

/* ---------- File uploader (drop zone, instructions, file chips) ---------- */
[data-testid="stFileUploader"] { background:linear-gradient(135deg,rgba(68,35,91,.72),rgba(28,26,66,.92)); border:1.5px dashed #d36bc5; border-radius:18px; padding:16px; box-shadow:inset 0 0 24px #a64dff12,0 10px 28px #05040e55; }
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] { background:#1c1638 !important; border:1px solid #5b477b !important; border-radius:13px !important; }
[data-testid="stFileUploader"] *,
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzoneInstructions"] * { color:#e7d9f5 !important; }
[data-testid="stFileUploader"] small { color:#cfc3e6 !important; }
[data-testid="stFileUploader"] svg { fill:#e7d9f5 !important; }
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button { background:linear-gradient(100deg,#9a4ce3,#d14fae) !important; color:#fff !important; border:1px solid #f0a1e2 !important; border-radius:10px !important; font-weight:800 !important; }
[data-testid="stFileUploader"] button *,
[data-testid="stFileUploaderDropzone"] button * { color:#fff !important; fill:#fff !important; }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div { background:#241a45 !important; border-radius:10px; }
[data-testid="stFileUploaderFileName"], [data-testid="stFileUploaderFile"] * { color:#fff !important; }
[data-testid="stFileUploaderFile"] small, [data-testid="stFileUploaderFile"] [data-testid="stFileUploaderFileData"] small { color:#cfc3e6 !important; }
[data-testid="stFileUploaderDeleteBtn"] button { background:transparent !important; border:none !important; }
[data-testid="stFileUploaderDeleteBtn"] svg { fill:#ffb3e8 !important; color:#ffb3e8 !important; }

/* ---------- Tabs ---------- */
[data-testid="stTabs"] { background:rgba(24,17,48,.84); border:1px solid #4b376d; border-radius:14px; padding:8px 10px 0; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:4px; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { background:#49366f !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:#ff69c8 !important; }
[data-testid="stTabs"] button[data-baseweb="tab"],
[data-testid="stTabs"] button[data-baseweb="tab"] p { color:#d3c6e8 !important; font-weight:750; }
[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
[data-testid="stTabs"] button[data-baseweb="tab"]:hover p { color:#fff !important; }
[data-testid="stTabs"] button[aria-selected="true"],
[data-testid="stTabs"] button[aria-selected="true"] p { color:#ff9de1 !important; border-bottom-color:#ff69c8 !important; }

/* ---------- Dataframes, data editor, tables ---------- */
[data-testid="stDataFrame"] { border:1px solid #594274; border-radius:12px; overflow:hidden; background:#1c1638; }
[data-testid="stElementToolbar"] { background:#2a1f4d !important; border:1px solid #594274 !important; border-radius:8px; }
[data-testid="stElementToolbar"] *, [data-testid="stElementToolbarButton"] * { color:#f3edff !important; }
[data-testid="stTable"] { border:1px solid #594274; border-radius:12px; overflow:hidden; }
[data-testid="stTable"] table, [data-testid="stTable"] th, [data-testid="stTable"] td,
[data-testid="stMarkdownContainer"] table, [data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td {
  background:#211943 !important; color:#f4edff !important; border-color:#594274 !important; }
[data-testid="stTable"] th, [data-testid="stMarkdownContainer"] th { background:#382653 !important; color:#ffb3e8 !important; }

/* ---------- Info / success / warning / error messages ---------- */
[data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius:13px; }
[data-testid="stAlert"] [data-baseweb="notification"], [data-testid="stAlertContainer"] {
  background:#241a45 !important; border:1px solid #76539a !important; border-radius:13px !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-baseweb="notification"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background:#14284a !important; border-color:#4d9dff !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-baseweb="notification"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background:#12352b !important; border-color:#3ddc97 !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-baseweb="notification"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background:#3b2f12 !important; border-color:#ffc857 !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-baseweb="notification"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background:#3d1425 !important; border-color:#ff5c8a !important; }
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * { color:#f7efff !important; }

/* ---------- Text inputs, number inputs, text areas ---------- */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"] {
  background:#211943 !important; border-color:#76539a !important; border-radius:10px; }
input, textarea,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input, [data-testid="stTimeInput"] input,
[data-testid="stTextArea"] textarea, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
  background:#211943 !important; color:#fff !important; border-color:#76539a !important; -webkit-text-fill-color:#fff !important; }
input:disabled, textarea:disabled { color:#bcaed4 !important; -webkit-text-fill-color:#bcaed4 !important; opacity:1 !important; }
input::placeholder, textarea::placeholder { color:#bcaed4 !important; opacity:1 !important; -webkit-text-fill-color:#bcaed4 !important; }
[data-testid="stNumberInput"] button { color:#fff !important; background:#3b285b !important; }
[data-testid="stNumberInput"] button svg { fill:#fff !important; color:#fff !important; }

/* ---------- Dropdowns and option menus ---------- */
[data-baseweb="select"] > div { background:#211943 !important; border-color:#76539a !important; border-radius:10px; }
[data-baseweb="select"] *, [data-baseweb="select"] input { color:#fff !important; -webkit-text-fill-color:#fff !important; }
[data-baseweb="select"] svg { fill:#e6dcf5 !important; color:#e6dcf5 !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="list"], ul[role="listbox"] {
  background:#211943 !important; border:1px solid #76539a !important; border-radius:12px; color:#f7f1ff !important; }
[data-baseweb="popover"] li, [data-baseweb="menu"] li, [role="option"] { background:#211943 !important; }
[data-baseweb="popover"] *, [data-baseweb="menu"] *, [data-baseweb="list"] *, [role="option"], [role="option"] * { color:#f3eaff !important; }
[data-baseweb="menu"] li:hover, [role="option"]:hover { background:#493064 !important; }
[role="option"][aria-selected="true"], [data-baseweb="select"] [aria-selected="true"] { background:#553477 !important; color:#fff !important; }
[data-testid="stMultiSelect"] [data-baseweb="tag"] { background:#593779 !important; color:#fff !important; }
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] * { background:#382653 !important; color:#fff !important; }
[data-testid="stPopover"] button { background:#30204e !important; color:#f8f1ff !important; border-color:#76539a !important; }

/* ---------- Sliders, checkboxes, radios ---------- */
[data-testid="stSlider"] [role="slider"] { background:#ff78d3 !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] { color:#d9cdf0 !important; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stThumbValue"] { color:#ffb3e8 !important; }
[data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label *,
[data-testid="stRadio"] label, [data-testid="stRadio"] label *,
[data-testid="stToggle"] label, [data-testid="stToggle"] label * { color:#eee5ff !important; }

/* ---------- Expanders, forms, spinner ---------- */
[data-testid="stExpander"] details { background:rgba(31,24,59,.88) !important; border:1px solid #594274 !important; border-radius:12px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *, [data-testid="stExpander"] details > div * { color:#eee5ff !important; }
[data-testid="stExpander"] summary:hover { background:#2b2058 !important; }
[data-testid="stForm"] { background:rgba(31,24,59,.88) !important; border-color:#594274 !important; }
[data-testid="stSpinner"], [data-testid="stSpinner"] * { color:var(--soft) !important; }

/* ---------- Custom HTML components ---------- */
.hero { padding:27px 30px; border:1px solid #8050a4; border-radius:22px; background:linear-gradient(112deg,rgba(76,36,119,.96),rgba(91,39,105,.91) 48%,rgba(27,42,105,.94)); margin:8px 0 24px; box-shadow:0 18px 48px #06041199; position:relative; overflow:hidden; }
.hero:after { content:''; position:absolute; width:270px; height:270px; right:-65px; top:-115px; border-radius:50%; background:radial-gradient(circle,#ff72d955,transparent 68%); }
.hero-kicker { color:#a9eaff; font-size:.75rem; font-weight:900; letter-spacing:2.2px; text-transform:uppercase; }
.hero-title { color:#fff; font-size:2.25rem; font-weight:900; margin:5px 0; letter-spacing:-1px; }
.hero-copy { color:#f0dff7 !important; margin:0; max-width:780px; }
.section-label { color:#ff8bd9; font-size:.74rem; font-weight:900; letter-spacing:1.8px; text-transform:uppercase; }
.panel { background:linear-gradient(145deg,rgba(43,29,72,.97),rgba(19,17,43,.98)); border:1px solid #594071; border-radius:18px; padding:18px 20px; box-shadow:0 12px 28px #05040d66; color:var(--soft); }
.panel-title { color:#fff5ff; font-weight:800; font-size:1.02rem; }
.panel-sub { color:#d0c3e3; font-size:.82rem; margin-top:4px; }
.status-pill { display:inline-block; padding:6px 11px; border-radius:99px; background:#35244f; border:1px solid #a75ac3; color:#ffb1e8; font-size:.72rem; font-weight:900; letter-spacing:1px; }
.result-card { padding:20px 22px; border-radius:17px; background:linear-gradient(145deg,#30204e,#1b1735); border:1px solid #85509b; margin:10px 0; color:#f8f1ff !important; line-height:1.7; }
.result-card b { color:#ff9de1 !important; }
.small-note { color:#d0c3e3; font-size:.85rem; }

/* ---------- Wine tables (header + index white-on-wine, cells white-on-dark) ---------- */
:root { --wine:#6e1f43; --wine-dark:#4a1632; }
.cg-table-wrap { max-height:440px; overflow:auto; border:1px solid #594274; border-radius:12px; background:#1c1638; margin:6px 0 14px; }
[data-testid="stMarkdownContainer"] .cg-table { border-collapse:separate; border-spacing:0; width:100%; font-size:.88rem; margin:0; }
[data-testid="stMarkdownContainer"] .cg-table th,
[data-testid="stMarkdownContainer"] .cg-table td { padding:9px 14px; border-right:1px solid #3a2c5c !important; border-bottom:1px solid #3a2c5c !important; white-space:nowrap; }
[data-testid="stMarkdownContainer"] .cg-table thead th { position:sticky; top:0; z-index:2; background:var(--wine) !important; color:#fff !important; font-weight:800; text-align:left; }
[data-testid="stMarkdownContainer"] .cg-table thead th.cg-corner { left:0; z-index:3; }
[data-testid="stMarkdownContainer"] .cg-table tbody th.cg-index { position:sticky; left:0; z-index:1; background:var(--wine-dark) !important; color:#fff !important; font-weight:700; text-align:left; }
[data-testid="stMarkdownContainer"] .cg-table td { background:#1c1638 !important; color:#fff !important; }
[data-testid="stMarkdownContainer"] .cg-table tbody tr:nth-child(even) td { background:#211943 !important; }
[data-testid="stMarkdownContainer"] .cg-table tbody tr:hover td { background:#2d2058 !important; }
[data-testid="stMarkdownContainer"] .cg-table td.num { text-align:right; font-variant-numeric:tabular-nums; }
.cg-table-note { color:#cfc3e6; font-size:.8rem; padding:0 4px 10px; }

/* ---------- Remove remaining white strips: dropdown arrow area, radios, checkboxes ---------- */
[data-baseweb="select"] { background:#211943 !important; border-radius:10px; }
[data-baseweb="select"] > div { border:1px solid #76539a !important; }
[data-baseweb="select"] > div, [data-baseweb="select"] > div > div, [data-baseweb="select"] > div > div > div { background-color:#211943 !important; }
[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child,
[data-testid="stRadio"] [data-baseweb="radio"] > span:first-child { background-color:#211943 !important; border-color:#d36bc5 !important; }
[data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) > div:first-child,
[data-testid="stRadio"] [data-baseweb="radio"]:has(input:checked) > span:first-child { background-color:#ff69c8 !important; border-color:#ffc1ec !important; }
[data-baseweb="checkbox"] > span:first-child { background-color:#211943 !important; border-color:#d36bc5 !important; }
[data-baseweb="checkbox"]:has(input:checked) > span:first-child { background-color:#ff69c8 !important; border-color:#ffc1ec !important; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD EXISTING TRAINED MODEL AND RESULTS
# =========================================================
required_files = [
    "model_results.csv", "confusion_matrix.csv",
    "scaler.pkl", "pca.pkl", "svm_model.pkl"
]
missing_files = [name for name in required_files if not (BASE_DIR / name).is_file()]

if missing_files:
    st.error("Required project files are missing from the app folder:")
    for name in missing_files:
        st.write(f"• {name}")
    st.info("Keep all five files in the same Credit_Card_Fraud_QML folder as app.py.")
    st.stop()

try:
    results = pd.read_csv(BASE_DIR / "model_results.csv")
    cm = pd.read_csv(BASE_DIR / "confusion_matrix.csv")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    pca_model = joblib.load(BASE_DIR / "pca.pkl")
    svm_model = joblib.load(BASE_DIR / "svm_model.pkl")
except Exception as error:
    st.error(f"Could not load the saved project files: {error}")
    st.stop()

# =========================================================
# QUANTUM MODEL (created by train_quantum_model.py) - optional but preferred
# =========================================================
ENGINE_QUANTUM = "Quantum SVM (QSVM)"
ENGINE_CLASSICAL = "Classical SVM"
QUANTUM_FILES = ["qsvm_model.joblib", "qsvm_results.csv", "qsvm_confusion_matrix.csv"]
legacy_results, legacy_cm = results, cm
qbundle = None
quantum_note = None

try:
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    import quantum_utils as qutil
except Exception:
    qutil = None
    quantum_note = "quantum_utils.py was not found next to app.py."

if qutil is not None:
    missing_quantum = [name for name in QUANTUM_FILES if not (BASE_DIR / name).is_file()]
    if missing_quantum:
        quantum_note = "Quantum model not trained yet. Run: python train_quantum_model.py --data creditcard.csv"
    else:
        try:
            qbundle = joblib.load(BASE_DIR / "qsvm_model.joblib")
            results = pd.read_csv(BASE_DIR / "qsvm_results.csv")
            cm = pd.read_csv(BASE_DIR / "qsvm_confusion_matrix.csv")
        except Exception as error:
            qbundle = None
            results, cm = legacy_results, legacy_cm
            quantum_note = f"Could not load the quantum model: {error}"

QUANTUM_READY = qbundle is not None
ACTIVE_ENGINE = ENGINE_QUANTUM if QUANTUM_READY else ENGINE_CLASSICAL

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


# ---------------------------------------------------------
# CHART THEME: dark surface + light text so nothing is invisible
# ---------------------------------------------------------
CHART_BG = "#17132f"
CHART_TEXT = "#f2eaff"
CHART_TICK = "#e6dcf5"
CHART_EDGE = "#68527f"

for _key, _value in {
    "figure.facecolor": CHART_BG,
    "axes.facecolor": CHART_BG,
    "axes.edgecolor": CHART_EDGE,
    "axes.labelcolor": CHART_TEXT,
    "axes.titlecolor": "#fff4ff",
    "text.color": CHART_TEXT,
    "xtick.color": CHART_TICK,
    "ytick.color": CHART_TICK,
    "legend.facecolor": "#211943",
    "legend.edgecolor": CHART_EDGE,
    "legend.labelcolor": CHART_TEXT,
    "savefig.facecolor": CHART_BG,
}.items():
    try:
        plt.rcParams[_key] = _value
    except Exception:
        pass


def style_chart(fig, ax):
    """Apply the CIPHERGUARD purple/pink/blue chart palette consistently.

    Titles, axis labels, tick labels, legends, bar/pie text and colorbars are
    all forced to light colours on the dark chart background.
    """
    fig.patch.set_facecolor(CHART_BG)
    ax.tick_params(axis="both", labelsize=9)
    for axis in fig.axes:
        axis.set_facecolor(CHART_BG)
        axis.tick_params(axis="both", colors=CHART_TICK)
        for tick_label in axis.get_xticklabels() + axis.get_yticklabels():
            tick_label.set_color(CHART_TICK)
        axis.xaxis.label.set_color("#f0e7ff")
        axis.yaxis.label.set_color("#f0e7ff")
        axis.title.set_color("#fff4ff")
        for spine in axis.spines.values():
            spine.set_color(CHART_EDGE)
        for text_item in axis.texts:
            text_item.set_color("#ffffff")
        legend = axis.get_legend()
        if legend:
            legend.get_frame().set_facecolor("#211943")
            legend.get_frame().set_edgecolor(CHART_EDGE)
            if legend.get_title():
                legend.get_title().set_color("#f2eaff")
            for item in legend.get_texts():
                item.set_color("#f2eaff")
    ax.grid(axis="y", color="#a78acb", alpha=.20, linewidth=.8)
    ax.set_axisbelow(True)
    return fig, ax


# ---------------------------------------------------------
# DATAFRAME HELPERS: dark cells with light text
# ---------------------------------------------------------
DARK_CELL_STYLE = {
    "background-color": "#1c1638",
    "color": "#f4edff",
    "border-color": "#594274",
}


def dark_styler(data):
    """Return a dark-cell Styler for small tables; otherwise the data unchanged."""
    try:
        if isinstance(data, pd.DataFrame) and data.size <= 60000:
            return data.style.set_properties(**DARK_CELL_STYLE)
    except Exception:
        pass
    return data


def _fmt_cell(value):
    """Compact, readable number formatting for table cells."""
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value == 0 or abs(value) >= 0.001:
            text = f"{value:.4f}".rstrip("0").rstrip(".")
            return "0" if text in ("", "-0") else text
        return f"{value:.3e}"
    return str(value)


def table_html(data, max_rows=1000):
    """Build a dark table with a wine header/index and white text (single-line HTML)."""
    from html import escape
    shown = data.head(max_rows)
    columns = list(shown.columns)
    numeric = [pd.api.types.is_numeric_dtype(shown.iloc[:, i]) for i in range(len(columns))]
    head = "<th class='cg-corner'></th>" + "".join(f"<th>{escape(str(c))}</th>" for c in columns)
    body = []
    for row in shown.itertuples(index=True, name=None):
        cells = "".join(
            f"<td class='{'num' if numeric[i] else 'txt'}'>{escape(_fmt_cell(v))}</td>"
            for i, v in enumerate(row[1:])
        )
        body.append(f"<tr><th class='cg-index'>{escape(str(row[0]))}</th>{cells}</tr>")
    note = ""
    if len(data) > max_rows:
        note = f"<div class='cg-table-note'>Showing the first {max_rows:,} of {len(data):,} rows.</div>"
    return (
        "<div class='cg-table-wrap'><table class='cg-table'><thead><tr>" + head +
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>" + note
    )


def show_df(container, data, **kwargs):
    """Show a dataframe as a wine-header dark table; fall back to the plain table."""
    try:
        return container.markdown(table_html(data), unsafe_allow_html=True)
    except Exception:
        return container.dataframe(data, **kwargs)


def editor_with_fallback(styled, plain, **kwargs):
    """st.data_editor with dark cells; falls back if Styler input is unsupported."""
    try:
        return st.data_editor(styled, **kwargs)
    except Exception:
        return st.data_editor(plain, **kwargs)


def engine_predict(reduced, engine=None):
    """Predict PCA-reduced rows with the selected engine. Returns (labels, decision_scores).

    Classical: saved svm_model.pkl.
    Quantum:   angle encoding -> ZZ feature map (4 qubits) -> quantum kernel -> SVM.
    """
    engine = engine or ACTIVE_ENGINE
    reduced = np.asarray(reduced, dtype=float)
    if engine == ENGINE_QUANTUM and QUANTUM_READY:
        angles = qbundle["minmax"].transform(reduced)
        return qutil.predict_with_bundle(qbundle, angles)
    labels = svm_model.predict(reduced)
    scores = None
    if hasattr(svm_model, "decision_function"):
        try:
            scores = svm_model.decision_function(reduced)
        except Exception:
            scores = None
    return labels, scores


def predict_one_with_reason(row_df):
    """Return the selected engine's prediction plus cautious local sensitivity hints.

    The V-feature perturbation is a what-if sensitivity check, not a causal
    explanation and not a calibrated probability.
    """
    quantum_active = ACTIVE_ENGINE == ENGINE_QUANTUM and QUANTUM_READY
    model_name = "quantum-kernel SVM" if quantum_active else "model"
    boundary = "decision boundary in the quantum feature space" if quantum_active else "decision boundary"

    scaled_row = scaler.transform(row_df[FEATURE_COLUMNS])
    reduced_row = pca_model.transform(scaled_row)
    labels, scores = engine_predict(reduced_row)
    pred = int(labels[0])
    score = float(scores[0]) if scores is not None else None

    sensitivity = []
    if score is not None:
        try:
            variants = []
            variant_names = []
            for feature in [f"V{i}" for i in range(1, 29)]:
                changed = row_df[FEATURE_COLUMNS].copy()
                changed.loc[changed.index[0], feature] = 0.0
                variants.append(changed.iloc[0].to_dict())
                variant_names.append(feature)
            variants_df = pd.DataFrame(variants, columns=FEATURE_COLUMNS)
            changed_reduced = pca_model.transform(scaler.transform(variants_df))
            changed_scores = engine_predict(changed_reduced)[1]
            sensitivity = [(name, abs(score - float(changed_score)))
                           for name, changed_score in zip(variant_names, changed_scores)]
        except Exception:
            sensitivity = []
    sensitivity.sort(key=lambda item: item[1], reverse=True)
    top_features = [name for name, impact in sensitivity[:3] if impact > 1e-9]

    if pred == 1:
        reason = f"The {model_name} placed this transaction on the Fraud side of its learned {boundary}."
        detail = ("Local what-if sensitivity was strongest for: " + ", ".join(top_features) + "."
                  if top_features else "The saved model did not expose enough information for feature-level sensitivity details.")
        action = "Review the transaction; this is an alert, not proof of fraud."
    else:
        reason = f"The {model_name} placed this transaction on the Genuine side of its learned {boundary}."
        detail = ("The strongest local what-if sensitivity indicators were: " + ", ".join(top_features) + "."
                  if top_features else "No reliable feature-level sensitivity details are available from this saved model.")
        action = "No fraud flag from this model; this does not guarantee the transaction is safe."
    return pred, score, reason, detail, action


def reason_for_label(label):
    if label == "Fraud":
        return "Model matched a learned fraud-side pattern; review required (not proof of fraud)."
    return "Model matched a learned genuine-side pattern; not a guarantee of safety."

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("💳 PROJECT MENU")
page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Model Comparison",
        "Confusion Matrix",
        "Quantum Lab",
        "About Project",
        "Fraud Prediction"
    ]
)
st.sidebar.markdown("---")
if QUANTUM_READY:
    ACTIVE_ENGINE = st.sidebar.selectbox(
        "Prediction engine",
        [ENGINE_QUANTUM, ENGINE_CLASSICAL],
        key="prediction_engine"
    )
    st.sidebar.caption("Quantum SVM (simulated) is the main model | Classical SVM is the baseline")
else:
    ACTIVE_ENGINE = ENGINE_CLASSICAL
    if quantum_note:
        st.sidebar.info(quantum_note)
    st.sidebar.caption("Classical SVM prediction model | QSVM comparison")

QUANTUM_ACTIVE = QUANTUM_READY and ACTIVE_ENGINE == ENGINE_QUANTUM
if QUANTUM_ACTIVE:
    HERO_STATUS = "QUANTUM MODEL LOADED"
    ENGINE_SUB = "Quantum-kernel SVM (exact simulation)"
    ENGINE_PIPELINE = "StandardScaler → PCA (4) → ZZ feature map (4 qubits) → Quantum kernel → SVM"
    OTHER_ENGINE, OTHER_NOTE = "Classical SVM", "Baseline for comparison"
    WORKFLOW_TAIL = ('<span class="status-pill">PCA</span><span style="color:#9b83d5">➜</span>'
                     '<span class="status-pill">ANGLE ENCODING</span><span style="color:#9b83d5">➜</span>'
                     '<span class="status-pill">QUANTUM KERNEL</span><span style="color:#9b83d5">➜</span>'
                     '<span class="status-pill">SVM DECISION</span>')
    ENGINE_INFO = (f"The uploaded CSV and manual test use the selected engine: {ACTIVE_ENGINE}. "
                   "Transactions are encoded into 4-qubit quantum states and compared with a quantum kernel, "
                   "which is simulated exactly on a classical computer (no real quantum hardware). "
                   "Real-time payment-provider integration is not connected yet.")
    FOOTER_TEXT = "CIPHERGUARD • Credit Card Fraud Intelligence | Quantum SVM (QSVM) + Classical SVM baseline"
else:
    HERO_STATUS = "MODEL ARTIFACTS LOADED"
    ENGINE_SUB = "Saved Classical SVM pipeline"
    ENGINE_PIPELINE = "StandardScaler → PCA (4) → SVM"
    if QUANTUM_READY:
        OTHER_ENGINE, OTHER_NOTE = "Quantum SVM (QSVM)", "Available - switch engine in the sidebar"
    else:
        OTHER_ENGINE, OTHER_NOTE = "Quantum SVM", "Experimental comparison only"
    WORKFLOW_TAIL = ('<span class="status-pill">PCA</span><span style="color:#9b83d5">➜</span>'
                     '<span class="status-pill">SVM DECISION</span>')
    ENGINE_INFO = ("The uploaded CSV and manual test use the saved Classical SVM. QSVM is displayed for academic comparison. "
                   "Real-time payment-provider integration is not connected yet.")
    FOOTER_TEXT = "CIPHERGUARD • Credit Card Fraud Intelligence | Classical SVM + Experimental QSVM"

st.markdown("""
<div class="hero">
  <div class="hero-kicker">✦ AI-powered financial protection · Risk intelligence</div>
  <div class="hero-title">CIPHER<span style="color:#a985ff">GUARD</span></div>
  <p class="hero-copy">A transaction intelligence workspace for screening suspicious card activity, understanding model decisions and monitoring prediction results.</p>
  <div style="margin-top:17px"><span class="status-pill">● __HERO_STATUS__</span></div>
</div>
""".replace("__HERO_STATUS__", HERO_STATUS), unsafe_allow_html=True)

# =========================================================
# PAGE 1: DASHBOARD
# =========================================================
if page == "Dashboard":
    st.markdown('<div class="section-label">Command center / overview</div>', unsafe_allow_html=True)
    st.header("Security Operations Dashboard")
    st.caption("A consolidated view of saved model evaluation results. This page does not represent a live bank feed.")

    # Classical SVM is the deployed prediction model; QSVM is shown only for comparison.
    classical_row = results.iloc[0] if len(results) else None
    quantum_row = results.iloc[1] if len(results) > 1 else None
    if QUANTUM_READY and quantum_row is not None:
        quantum_cols_row = st.columns(4)
        for col, metric_name in zip(quantum_cols_row, ["Accuracy", "Precision", "Recall", "F1 Score"]):
            if metric_name in results.columns:
                col.metric(f"QSVM {metric_name}", f"{float(quantum_row[metric_name]) * 100:.2f}%")
            else:
                col.metric(f"QSVM {metric_name}", "N/A")
    classical_prefix = "Classical SVM" if QUANTUM_READY else "SVM"
    if classical_row is not None:
        metric_cols = st.columns(4)
        metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
        for col, metric_name in zip(metric_cols, metric_names):
            if metric_name in results.columns:
                col.metric(f"{classical_prefix} {metric_name}", f"{float(classical_row[metric_name]) * 100:.2f}%")
            else:
                col.metric(f"{classical_prefix} {metric_name}", "N/A")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel"><div class="section-label">Performance analytics</div><div class="panel-title">Model accuracy comparison</div><div class="panel-sub">Evaluation scores loaded from model_results.csv</div></div>', unsafe_allow_html=True)
        if {"Model", "Accuracy"}.issubset(results.columns):
            fig, ax = plt.subplots(figsize=(8, 3.6))
            fig.patch.set_facecolor('#17152f')
            ax.set_facecolor('#17152f')
            bars = ax.bar(results["Model"].astype(str), results["Accuracy"], color=['#b56cff','#ff72c8','#4d9dff','#8b7cff'][:len(results)], width=.52)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Accuracy", color="#c9c3e4")
            ax.tick_params(colors="#c9c3e4")
            ax.spines['bottom'].set_color('#554b7d'); ax.spines['left'].set_color('#554b7d')
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            ax.grid(axis="y", alpha=.18, color="#b9a5ff")
            for bar, value in zip(bars, results["Accuracy"]):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.025, f"{value*100:.1f}%", ha='center', color='white', fontsize=10, fontweight='bold')
            style_chart(fig, ax)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.warning("The results CSV must contain 'Model' and 'Accuracy' columns.")
    with right:
        st.markdown(f'<div class="panel"><div class="section-label">Model status</div><div class="panel-title">Prediction engine</div><div class="panel-sub">{ENGINE_SUB}</div><br><span class="status-pill">● READY</span><br><br><div style="color:#eeeaff;font-size:1.8rem;font-weight:900">{ACTIVE_ENGINE}</div><div style="color:#aaa2ca;font-size:.86rem">{ENGINE_PIPELINE}</div><hr style="border-color:#40366f"><div style="color:#aaa2ca;font-size:.82rem">{OTHER_ENGINE}</div><div style="color:#b99aff;font-weight:800">{OTHER_NOTE}</div></div>', unsafe_allow_html=True)
        if quantum_row is not None and "Accuracy" in results.columns:
            st.metric("QSVM comparison accuracy", f"{float(quantum_row['Accuracy'])*100:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown('<div class="panel"><div class="section-label">Workflow</div><div class="panel-title">Transaction screening pipeline</div><div class="panel-sub">The current model processing sequence</div><br><div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center"><span class="status-pill">INPUT FEATURES</span><span style="color:#9b83d5">➜</span><span class="status-pill">SCALING</span><span style="color:#9b83d5">➜</span>' + WORKFLOW_TAIL + '</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel"><div class="section-label">Decision transparency</div><div class="panel-title">Understand every prediction</div><div class="panel-sub">Prediction pages provide a model-side reason, local what-if sensitivity hints and a review recommendation. These are not proof of fraud.</div></div>', unsafe_allow_html=True)

    st.info(ENGINE_INFO)

# =========================================================
# PAGE 2: MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":
    st.header("Model Performance Comparison")
    show_df(st, results, use_container_width=True)
    if QUANTUM_READY:
        st.caption("Quantum SVM and Classical SVM were trained and evaluated on the same balanced subset (details in Quantum Lab).")
        with st.expander("Previously saved results (model_results.csv)"):
            show_df(st, legacy_results, use_container_width=True)

    available_metrics = [
        metric for metric in ["Accuracy", "Precision", "Recall", "F1 Score", "PR-AUC"]
        if metric in results.columns
    ]
    if available_metrics and "Model" in results.columns:
        metric = st.selectbox("Choose evaluation metric", available_metrics)
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(
            results["Model"].astype(str), results[metric],
            color=["#b56cff", "#ff72c8", "#4d9dff", "#8b7cff"][:len(results)], width=.52
        )
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} Comparison")
        for bar, value in zip(bars, results[metric]):
            try:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .02,
                        f"{float(value) * 100:.1f}%", ha="center", color="#ffffff",
                        fontsize=10, fontweight="bold")
            except Exception:
                pass
        style_chart(fig, ax)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning("Please check the column names in model_results.csv.")

# =========================================================
# PAGE 3: CONFUSION MATRIX
# =========================================================
elif page == "Confusion Matrix":
    st.header("Confusion Matrix Analysis")
    classical_cols = ["Classical_Genuine", "Classical_Fraud"]
    quantum_cols = ["Quantum_Genuine", "Quantum_Fraud"]

    if all(col in cm.columns for col in classical_cols + quantum_cols) and len(cm) >= 2:
        left, right = st.columns(2)
        left.subheader("Classical SVM")
        show_df(left, 
            pd.DataFrame(
                cm[classical_cols].values,
                index=["Actual Genuine", "Actual Fraud"],
                columns=["Predicted Genuine", "Predicted Fraud"]
            ),
            use_container_width=True
        )
        right.subheader("Quantum SVM")
        show_df(right, 
            pd.DataFrame(
                cm[quantum_cols].values,
                index=["Actual Genuine", "Actual Fraud"],
                columns=["Predicted Genuine", "Predicted Fraud"]
            ),
            use_container_width=True
        )
    else:
        st.error("confusion_matrix.csv does not have the expected columns or rows.")

    if QUANTUM_READY and all(col in legacy_cm.columns for col in classical_cols + quantum_cols) and len(legacy_cm) >= 2:
        with st.expander("Previously saved confusion matrices (confusion_matrix.csv)"):
            old_left, old_right = st.columns(2)
            old_left.markdown("**Classical SVM**")
            show_df(old_left, pd.DataFrame(
                legacy_cm[classical_cols].values,
                index=["Actual Genuine", "Actual Fraud"],
                columns=["Predicted Genuine", "Predicted Fraud"]
            ), use_container_width=True)
            old_right.markdown("**Quantum SVM**")
            show_df(old_right, pd.DataFrame(
                legacy_cm[quantum_cols].values,
                index=["Actual Genuine", "Actual Fraud"],
                columns=["Predicted Genuine", "Predicted Fraud"]
            ), use_container_width=True)

# =========================================================
# PAGE: QUANTUM LAB
# =========================================================
elif page == "Quantum Lab":
    st.markdown('<div class="section-label">Quantum machine learning / kernel methods</div>', unsafe_allow_html=True)
    st.header("Quantum Lab")
    st.caption("How the Quantum SVM (QSVM) turns transaction features into quantum states and compares them.")

    if not QUANTUM_READY:
        st.warning(quantum_note or "The quantum model is not available.")
        st.code("pip install qiskit\npython train_quantum_model.py --data creditcard.csv", language="bash")
    else:
        n_qubits = int(qbundle["n_qubits"])
        reps = int(qbundle["reps"])
        entanglement = qbundle["entanglement"]
        qsvc_model = qbundle["svc"]
        bandwidth = qbundle.get("bandwidth", 1.0)

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Qubits", n_qubits)
        q2.metric("Feature-map repetitions", reps)
        q3.metric("Entanglement", str(entanglement).capitalize())
        q4.metric("Support vectors", int(qsvc_model.n_support_.sum()))
        q5, q6, q7, q8 = st.columns(4)
        q5.metric("Training transactions", f"{qbundle['n_train']:,}")
        q6.metric("Test transactions", f"{qbundle['n_test']:,}")
        q7.metric("SVM regularisation C", f"{qbundle['best_C']:g}")
        q8.metric("Kernel bandwidth", f"{bandwidth:g}")

        st.markdown("<br>", unsafe_allow_html=True)
        h1, h2, h3 = st.columns(3)
        h1.markdown('<div class="panel"><div class="section-label">Step 1</div><div class="panel-title">Encode</div><div class="panel-sub">Each transaction is reduced to 4 PCA features and rescaled to rotation angles. Every feature becomes the rotation of one qubit.</div></div>', unsafe_allow_html=True)
        h2.markdown('<div class="panel"><div class="section-label">Step 2</div><div class="panel-title">Entangle &amp; compare</div><div class="panel-sub">A ZZ feature map entangles the qubits. The kernel value K(x, y) is the overlap between two transactions\' quantum states (0 = different, 1 = identical).</div></div>', unsafe_allow_html=True)
        h3.markdown('<div class="panel"><div class="section-label">Step 3</div><div class="panel-title">Classify</div><div class="panel-sub">A support vector machine uses the quantum kernel to draw the Genuine / Fraud boundary in the quantum feature space.</div></div>', unsafe_allow_html=True)

        st.markdown("#### 1. Quantum feature-map circuit")
        kind, payload = qutil.draw_feature_map(n_qubits, reps, entanglement)
        if kind == "figure":
            st.pyplot(payload)
            plt.close(payload)
        elif kind == "text":
            st.code(payload, language="text")
            st.caption("Install pylatexenc (pip install pylatexenc) for the graphical circuit diagram.")
        else:
            st.info(payload)
        st.caption("H = Hadamard gate, P = phase rotation by the (scaled) transaction feature, CX = entangling gate. The circuit is repeated " + str(reps) + " time(s).")

        st.markdown("#### 2. Quantum kernel matrix (training transactions)")
        kernel_matrix = np.asarray(qbundle["kernel_train"], dtype=float)
        y_train_q = np.asarray(qbundle["y_train"])
        order = np.argsort(y_train_q, kind="stable")
        sorted_kernel = kernel_matrix[np.ix_(order, order)]
        n_genuine_train = int((y_train_q == 0).sum())
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        image = ax.imshow(sorted_kernel, cmap="magma", vmin=0, vmax=1, aspect="auto")
        ax.axhline(n_genuine_train - .5, color="#7ce7ff", linewidth=1)
        ax.axvline(n_genuine_train - .5, color="#7ce7ff", linewidth=1)
        ax.set_title("Quantum kernel K(x, x') - genuine first, then fraud")
        ax.set_xlabel("Training transaction")
        ax.set_ylabel("Training transaction")
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("State overlap (fidelity)")
        style_chart(fig, ax)
        ax.grid(False)
        st.pyplot(fig)
        plt.close(fig)

        gen_idx = np.where(y_train_q == 0)[0]
        fr_idx = np.where(y_train_q == 1)[0]
        within_genuine = float(kernel_matrix[np.ix_(gen_idx, gen_idx)].mean()) if len(gen_idx) else float("nan")
        within_fraud = float(kernel_matrix[np.ix_(fr_idx, fr_idx)].mean()) if len(fr_idx) else float("nan")
        between = float(kernel_matrix[np.ix_(gen_idx, fr_idx)].mean()) if len(gen_idx) and len(fr_idx) else float("nan")
        k1, k2, k3 = st.columns(3)
        k1.metric("Avg similarity: genuine-genuine", f"{within_genuine:.3f}")
        k2.metric("Avg similarity: fraud-fraud", f"{within_fraud:.3f}")
        k3.metric("Avg similarity: genuine-fraud", f"{between:.3f}")
        st.caption("A useful quantum kernel gives brighter blocks on the diagonal (same class) and darker off-diagonal blocks (different classes).")

        st.markdown("#### 3. Quantum vs classical results")
        show_df(st, results, use_container_width=True)
        st.caption(f"Both models use the same {qbundle['per_class'] * 2:,} balanced transactions "
                   f"({qbundle['n_train']:,} train / {qbundle['n_test']:,} test). Kernel bandwidth and C were chosen by cross-validation on the training data only.")

        st.warning(
            "Honest note: the quantum kernel is simulated exactly on a normal computer using Qiskit-style statevector "
            "simulation (" + str(qbundle.get("simulator", "statevector simulator")) + "). No real quantum hardware is used. "
            "The test set is balanced, so precision on real, highly imbalanced card data would be lower. "
            "A quantum kernel is not guaranteed to beat a classical kernel."
        )

# =========================================================
# PAGE 4: ABOUT PROJECT
# =========================================================
elif page == "About Project":
    st.header("About the Project")
    st.subheader("Objective")
    st.write("To identify potentially fraudulent credit-card transactions using machine-learning classification and compare a classical SVM with an experimental quantum-kernel SVM.")

    st.subheader("Algorithms")
    st.write("• Classical Support Vector Machine (SVM)")
    st.write("• Quantum Support Vector Machine (QSVM) using a quantum kernel")

    st.subheader("Technologies")
    st.write("Python, Pandas, Scikit-learn, Qiskit, Matplotlib and Streamlit")

    st.subheader("Existing Model Pipeline")
    st.write("Original transaction features → StandardScaler → PCA (4 components) → Classical SVM prediction")
    if QUANTUM_READY:
        st.write("Quantum path: StandardScaler → PCA (4 components) → angle encoding → ZZ feature map (4 qubits, Qiskit) → fidelity quantum kernel → SVM prediction")

    if QUANTUM_READY:
        st.warning(
            "The Quantum SVM is the main prediction model. Its quantum kernel is simulated exactly on a classical computer; "
            "no real quantum hardware is used. It was trained on a small balanced subset, so results on real imbalanced data may differ. "
            "The Classical SVM remains available as a baseline. "
            "The current automatic monitor replays uploaded CSV rows; it is not a live bank/payment feed."
        )
    else:
        st.warning(
            "The QSVM comparison was performed as a small academic experiment. "
            "The deployed prediction pipeline uses the saved Classical SVM model. "
            "The current automatic monitor replays uploaded CSV rows; it is not a live bank/payment feed."
        )
    st.info("Reason transparency: the app reports the SVM decision side and local what-if sensitivity of anonymised V-features. These are model-behaviour indicators, not causal explanations or proof of fraud.")

# =========================================================
# PAGE 5: FRAUD PREDICTION + FEATURE SELECTION + LIVE DEMO
# =========================================================
elif page == "Fraud Prediction":
    st.header("Transaction Intelligence Center")
    st.caption("Batch screening • Feature intelligence • Manual analysis • Stream replay")

    prediction_tab, feature_tab, manual_tab, live_tab = st.tabs([
        "📁 CSV Prediction",
        "🧠 Feature Selection Lab",
        "✍️ Manual Transaction Test",
        "⚡ Automatic Live Simulation"
    ])

    # -----------------------------------------------------
    # TAB 1: EXISTING CSV PREDICTION
    # -----------------------------------------------------
    with prediction_tab:
        st.subheader("Batch Transaction Prediction")
        st.info("Upload a CSV with the 30 original features: Time, V1–V28 and Amount. A Class column is optional and will be excluded from prediction.")

        st.markdown("""
        <div class="panel" style="margin:12px 0 10px;border-style:dashed;border-color:#d36bc5;background:linear-gradient(110deg,#2b1b49,#1b1b42)">
          <div style="font-size:1.8rem">✦　⬆</div>
          <div style="font-size:1.08rem;font-weight:850;color:#fff2ff">Drop your transaction file here</div>
          <div style="font-size:.84rem;color:#e0d2f1;margin-top:5px">CSV format · 30 model features · Secure local processing in this app</div>
          <div style="font-size:.75rem;color:#ff9de1;margin-top:9px;font-weight:800;letter-spacing:1px">CIPHERGUARD FILE INTAKE</div>
        </div>
        """, unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a transaction CSV",
            type=["csv"],
            key="prediction_upload"
        )

        if uploaded_file is not None:
            try:
                input_df = pd.read_csv(uploaded_file)
                if "Class" in input_df.columns:
                    input_df = input_df.drop(columns=["Class"])

                missing = [col for col in FEATURE_COLUMNS if col not in input_df.columns]
                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                else:
                    input_df = input_df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
                    if input_df.empty or input_df.isna().any().any():
                        st.error("The uploaded file is empty or contains missing/non-numeric values.")
                    else:
                        scaled = scaler.transform(input_df)
                        reduced = pca_model.transform(scaled)
                        with st.spinner(f"Running {ACTIVE_ENGINE}..."):
                            predictions, _scores = engine_predict(reduced)

                        output = input_df.copy()
                        output["Prediction"] = ["Fraud" if int(value) == 1 else "Genuine" for value in predictions]
                        output["Reason"] = [reason_for_label(label) for label in output["Prediction"]]
                        genuine_count = int((predictions == 0).sum())
                        fraud_count = int((predictions == 1).sum())

                        st.success(f"Prediction completed successfully using {ACTIVE_ENGINE}.")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Total Transactions", len(output))
                        m2.metric("Genuine", genuine_count)
                        m3.metric("Fraud", fraud_count)

                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.pie(
                            [genuine_count, fraud_count],
                            labels=["Genuine", "Fraud"],
                            autopct="%1.1f%%",
                            startangle=90,
                            colors=["#a66bff", "#ff69c8"],
                            wedgeprops={"edgecolor": "#17132f", "linewidth": 2},
                            textprops={"color": "#ffffff", "fontsize": 11}
                        )
                        ax.set_title("Predicted Transaction Distribution", color="#fff4ff")
                        for text_item in ax.texts:
                            text_item.set_color("#ffffff")
                        style_chart(fig, ax)
                        st.pyplot(fig)
                        plt.close(fig)

                        if fraud_count:
                            st.error(f"⚠️ {fraud_count} transaction(s) were flagged as potentially fraudulent.")
                        else:
                            st.success("No transactions were flagged by this model.")

                        st.subheader("Prediction Details")
                        show_df(st, output, use_container_width=True)

                        st.download_button(
                            "⬇️ Download Prediction Results",
                            data=output.to_csv(index=False).encode("utf-8"),
                            file_name="fraud_prediction_results.csv",
                            mime="text/csv"
                        )
            except Exception as error:
                st.error(f"Prediction error: {error}")

    # -----------------------------------------------------
    # TAB 2: ADVANCED FEATURE SELECTION LAB
    # -----------------------------------------------------
    with feature_tab:
        st.subheader("Advanced Feature Selection & Analysis")
        st.write(
            "Upload a labelled training dataset containing the 30 transaction features "
            "and a target column named Class (0 = Genuine, 1 = Fraud). "
            "This analysis is separate from the already-trained prediction model."
        )
        feature_file = st.file_uploader(
            "Upload labelled dataset for feature analysis",
            type=["csv"],
            key="feature_upload"
        )

        if feature_file is not None:
            try:
                feature_df = pd.read_csv(feature_file)
                if "Class" not in feature_df.columns:
                    st.error("A target column named 'Class' is required for supervised feature selection.")
                else:
                    usable_features = [col for col in FEATURE_COLUMNS if col in feature_df.columns]
                    missing_features = [col for col in FEATURE_COLUMNS if col not in feature_df.columns]

                    if not usable_features:
                        st.error("No expected transaction feature columns were found.")
                    else:
                        analysis_df = feature_df[usable_features + ["Class"]].copy()
                        for col in usable_features + ["Class"]:
                            analysis_df[col] = pd.to_numeric(analysis_df[col], errors="coerce")
                        analysis_df = analysis_df.dropna()

                        if analysis_df.empty or analysis_df["Class"].nunique() < 2:
                            st.error("After removing invalid rows, at least two Class categories are required.")
                        else:
                            X = analysis_df[usable_features]
                            y = analysis_df["Class"].astype(int)

                            st.success(f"Analysis dataset ready: {len(analysis_df):,} valid rows and {len(usable_features)} available features.")
                            if missing_features:
                                st.warning("Not present in this uploaded file: " + ", ".join(missing_features))

                            f1, f2, f3 = st.columns(3)
                            f1.metric("Valid Rows", f"{len(analysis_df):,}")
                            f2.metric("Input Features", len(usable_features))
                            f3.metric("Target Classes", y.nunique())

                            # Correlation with target
                            st.markdown("#### 1. Feature–Target Correlation")
                            correlations = X.corrwith(y).abs().sort_values(ascending=False)
                            corr_df = correlations.rename("Absolute correlation with Class").reset_index()
                            corr_df.columns = ["Feature", "Absolute correlation with Class"]
                            show_df(st, corr_df, use_container_width=True)

                            top_n = min(15, len(usable_features))
                            fig, ax = plt.subplots(figsize=(9, 5))
                            corr_df.head(top_n).sort_values(
                                "Absolute correlation with Class"
                            ).plot(
                                kind="barh", x="Feature",
                                y="Absolute correlation with Class",
                                ax=ax, legend=False, color="#c16bdf"
                            )
                            ax.set_title("Top Features by Absolute Target Correlation")
                            ax.set_xlabel("Absolute correlation")
                            style_chart(fig, ax)
                            st.pyplot(fig)
                            plt.close(fig)

                            # Correlation heatmap
                            st.markdown("#### 2. Feature Correlation Heatmap")
                            corr_matrix = X.corr()
                            fig, ax = plt.subplots(figsize=(11, 8))
                            image = ax.imshow(corr_matrix, aspect="auto", vmin=-1, vmax=1)
                            ax.set_xticks(range(len(usable_features)))
                            ax.set_yticks(range(len(usable_features)))
                            ax.set_xticklabels(usable_features, rotation=90, fontsize=7)
                            ax.set_yticklabels(usable_features, fontsize=7)
                            ax.set_title("Feature-to-Feature Correlation")
                            colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.03)
                            colorbar.ax.yaxis.set_tick_params(color="#e6dcf5")
                            plt.setp(colorbar.ax.get_yticklabels(), color="#e6dcf5")
                            style_chart(fig, ax)
                            st.pyplot(fig)
                            plt.close(fig)

                            # Random Forest importance
                            st.markdown("#### 3. Random Forest Feature Importance")
                            with st.spinner("Calculating feature importance..."):
                                forest = RandomForestClassifier(
                                    n_estimators=120,
                                    random_state=42,
                                    class_weight="balanced",
                                    n_jobs=-1
                                )
                                forest.fit(X, y)
                                importance_df = pd.DataFrame({
                                    "Feature": usable_features,
                                    "Importance": forest.feature_importances_
                                }).sort_values("Importance", ascending=False)

                            show_df(st, importance_df, use_container_width=True)
                            fig, ax = plt.subplots(figsize=(9, 5))
                            plot_importance = importance_df.head(top_n).sort_values("Importance")
                            ax.barh(plot_importance["Feature"], plot_importance["Importance"], color="#a66bff")
                            ax.set_title("Top Random Forest Feature Importances")
                            ax.set_xlabel("Importance score")
                            style_chart(fig, ax)
                            st.pyplot(fig)
                            plt.close(fig)

                            # Mutual information
                            st.markdown("#### 4. Mutual Information Ranking")
                            with st.spinner("Calculating mutual information..."):
                                mi_values = mutual_info_classif(X, y, random_state=42)
                            mi_df = pd.DataFrame({
                                "Feature": usable_features,
                                "Mutual Information": mi_values
                            }).sort_values("Mutual Information", ascending=False)
                            show_df(st, mi_df, use_container_width=True)

                            # SelectKBest
                            st.markdown("#### 5. SelectKBest Feature Selection")
                            max_k = len(usable_features)
                            default_k = min(10, max_k)
                            selected_k = st.slider(
                                "Choose number of top features (K)",
                                min_value=1,
                                max_value=max_k,
                                value=default_k
                            )
                            selector = SelectKBest(score_func=f_classif, k=selected_k)
                            selector.fit(X, y)
                            selected_features = list(X.columns[selector.get_support()])
                            st.success(f"{len(selected_features)} features selected.")
                            st.write(", ".join(selected_features))

                            # PCA exploratory analysis (not feature selection)
                            st.markdown("#### 6. PCA Dimensionality Reduction Analysis")
                            st.caption("PCA creates components from the original features; it is dimensionality reduction, not feature selection.")
                            scaled_for_pca = StandardScaler().fit_transform(X)
                            max_components = min(scaled_for_pca.shape[0], scaled_for_pca.shape[1])
                            pca_count = st.slider(
                                "Number of PCA components to inspect",
                                min_value=1,
                                max_value=max_components,
                                value=min(4, max_components)
                            )
                            exploratory_pca = PCA(n_components=pca_count, random_state=42)
                            exploratory_pca.fit(scaled_for_pca)
                            cumulative = exploratory_pca.explained_variance_ratio_.cumsum()
                            pca_df = pd.DataFrame({
                                "Component": [f"PC{i+1}" for i in range(pca_count)],
                                "Explained Variance": exploratory_pca.explained_variance_ratio_,
                                "Cumulative Variance": cumulative
                            })
                            show_df(st, pca_df, use_container_width=True)
                            fig, ax = plt.subplots(figsize=(8, 4))
                            ax.plot(range(1, pca_count + 1), cumulative, marker="o", color="#ff69c8", linewidth=2.5, markerfacecolor="#7ce7ff")
                            ax.set_xlabel("Number of components")
                            ax.set_ylabel("Cumulative explained variance")
                            ax.set_ylim(0, 1.05)
                            ax.grid(alpha=0.25)
                            ax.set_title("PCA Explained Variance")
                            style_chart(fig, ax)
                            st.pyplot(fig)
                            plt.close(fig)

                            # Download selected feature list
                            selected_download = pd.DataFrame({"Selected Feature": selected_features})
                            st.download_button(
                                "⬇️ Download Selected Feature List",
                                data=selected_download.to_csv(index=False).encode("utf-8"),
                                file_name="selected_features.csv",
                                mime="text/csv"
                            )
                            st.warning(
                                "Important: these are analysis results from the dataset uploaded in this tab. "
                                "They do not automatically change the saved SVM/PCA model. "
                                "To use a new selected-feature set for prediction, retrain and save a matching model pipeline."
                            )
            except Exception as error:
                st.error(f"Feature analysis error: {error}")
        else:
            st.info("Upload your labelled credit-card dataset to run correlation, Random Forest importance, Mutual Information, SelectKBest and PCA analysis.")

    # -----------------------------------------------------
    # TAB 3: MANUAL TRANSACTION TEST
    # -----------------------------------------------------
    with manual_tab:
        st.subheader("Manual Transaction Testing")
        st.write("Enter the transaction's original 30 model features and run an immediate prediction.")
        st.info(
            "Important: Amount and Time alone are not enough for this trained model. "
            "It also requires V1–V28, which are anonymised numerical features from the dataset."
        )

        default_manual = pd.DataFrame(
            [[0.0 for _ in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS
        )
        manual_values = editor_with_fallback(
            dark_styler(default_manual),
            default_manual,
            key="manual_transaction_editor",
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Time": st.column_config.NumberColumn(
                    "Time", help="Seconds elapsed from the first transaction in the dataset."
                ),
                "Amount": st.column_config.NumberColumn(
                    "Amount", min_value=0.0, format="%.2f"
                )
            }
        )

        if st.button("🔍 Predict Manual Transaction", type="primary", key="manual_predict"):
            try:
                manual_input = manual_values[FEATURE_COLUMNS].apply(
                    pd.to_numeric, errors="coerce"
                )
                if manual_input.isna().any().any():
                    st.error("Please enter valid numeric values in all 30 feature fields.")
                else:
                    manual_prediction, decision_score, reason, detail, action = predict_one_with_reason(manual_input)
                    manual_label = "Fraud" if manual_prediction == 1 else "Genuine"

                    st.subheader("AI Assessment")
                    st.caption(f"Prediction engine: {ACTIVE_ENGINE}")
                    if manual_prediction == 1:
                        st.error("🚨 POTENTIAL FRAUD — MANUAL REVIEW RECOMMENDED")
                    else:
                        st.success("✓ PREDICTED GENUINE — NO MODEL ALERT")

                    result_col1, result_col2, result_col3 = st.columns(3)
                    result_col1.metric("Model Decision", manual_label)
                    result_col2.metric("Transaction Amount", f"{float(manual_input.iloc[0]['Amount']):,.2f}")
                    result_col3.metric("SVM Decision Score", f"{decision_score:.4f}" if decision_score is not None else "Unavailable")
                    st.markdown(f"<div class='result-card'><b>Why this result?</b><br>{reason}<br><br><b>Local feature sensitivity</b><br>{detail}<br><br><b>Recommended interpretation</b><br>{action}</div>", unsafe_allow_html=True)
                    st.caption("Feature sensitivity is a local what-if test (setting one anonymised V-feature to zero at a time). It is not causal proof. SVM decision score is not a fraud probability. This is not a bank authorisation decision.")
            except Exception as error:
                st.error(f"Manual prediction error: {error}")

    # -----------------------------------------------------
    # TAB 4: AUTOMATIC TRANSACTION SIMULATION
    # -----------------------------------------------------
    with live_tab:
        st.subheader("Automatic Transaction Simulation")
        st.warning(
            "Simulation mode: the app automatically selects transaction rows from your uploaded CSV "
            "and processes them one by one. It is not connected to a bank, card network or payment gateway."
        )
        st.markdown("""
        <div class="panel" style="margin:12px 0 10px;border-style:dashed;border-color:#d36bc5;background:linear-gradient(110deg,#2b1b49,#1b1b42)">
          <div style="font-size:1.8rem">⚡　⬆</div>
          <div style="font-size:1.08rem;font-weight:850;color:#fff2ff">Load a transaction stream file</div>
          <div style="font-size:.84rem;color:#e0d2f1;margin-top:5px">CSV replay demo · Automatic row-by-row screening</div>
          <div style="font-size:.75rem;color:#ff9de1;margin-top:9px;font-weight:800;letter-spacing:1px">SIMULATION DATA INTAKE</div>
        </div>
        """, unsafe_allow_html=True)
        live_file = st.file_uploader(
            "Choose a CSV for monitoring",
            type=["csv"],
            key="live_upload"
        )

        if live_file is not None:
            try:
                live_df = pd.read_csv(live_file)
                if "Class" in live_df.columns:
                    live_df = live_df.drop(columns=["Class"])

                missing = [col for col in FEATURE_COLUMNS if col not in live_df.columns]
                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                else:
                    live_df = live_df[FEATURE_COLUMNS].apply(
                        pd.to_numeric, errors="coerce"
                    ).dropna()

                    if live_df.empty:
                        st.error("No valid transaction rows found.")
                    else:
                        st.success(f"Ready: {len(live_df):,} valid transaction rows loaded.")
                        replay_count = st.slider(
                            "Number of transactions to simulate",
                            min_value=1,
                            max_value=min(500, max(1, len(live_df) * 5)),
                            value=min(20, max(1, len(live_df) * 5))
                        )
                        interval = st.slider(
                            "Delay between transactions (seconds)",
                            min_value=0.1,
                            max_value=2.0,
                            value=0.5,
                            step=0.1
                        )
                        random_order = st.checkbox(
                            "Randomly select transactions (with replacement)",
                            value=True
                        )

                        if st.button("▶ Start Automatic Monitoring", type="primary"):
                            if random_order:
                                stream_df = live_df.sample(
                                    n=replay_count, replace=True, random_state=None
                                ).reset_index(drop=True)
                            else:
                                repeats = (replay_count // len(live_df)) + 1
                                stream_df = pd.concat(
                                    [live_df] * repeats, ignore_index=True
                                ).head(replay_count).reset_index(drop=True)

                            status_area = st.empty()
                            metric_area = st.empty()
                            alert_area = st.empty()
                            table_area = st.empty()
                            chart_area = st.empty()
                            progress = st.progress(0)

                            history = []
                            genuine_total = 0
                            fraud_total = 0

                            for index in range(replay_count):
                                row = stream_df.iloc[[index]][FEATURE_COLUMNS]
                                prediction, decision_score, reason, detail, action = predict_one_with_reason(row)
                                label = "Fraud" if prediction == 1 else "Genuine"

                                if prediction == 1:
                                    fraud_total += 1
                                else:
                                    genuine_total += 1

                                history.append({
                                    "Transaction No.": index + 1,
                                    "Amount": float(row.iloc[0]["Amount"]),
                                    "Prediction": label,
                                    "Reason": reason,
                                    "Status": "⚠️ REVIEW" if prediction == 1 else "✅ NORMAL"
                                })

                                status_area.markdown(
                                    f"### Processing transaction {index + 1} of {replay_count}"
                                )
                                m1, m2, m3 = metric_area.columns(3)
                                m1.metric("Processed", index + 1)
                                m2.metric("Genuine", genuine_total)
                                m3.metric("Fraud Alerts", fraud_total)

                                if prediction == 1:
                                    alert_area.error(
                                        f"🚨 Potential fraud in transaction #{index + 1}. {reason} {detail}"
                                    )
                                else:
                                    alert_area.success(
                                        f"Transaction #{index + 1}: Genuine-side prediction. {reason}"
                                    )

                                show_df(table_area, 
                                    pd.DataFrame(history), use_container_width=True
                                )

                                fig, ax = plt.subplots(figsize=(7, 3))
                                ax.bar(
                                    ["Genuine", "Fraud"],
                                    [genuine_total, fraud_total]
                                )
                                ax.set_title("Automatic Monitoring Counts")
                                ax.set_ylabel("Transactions")
                                for bar, color in zip(ax.patches, ["#a66bff", "#ff69c8"]):
                                    bar.set_color(color)
                                style_chart(fig, ax)
                                chart_area.pyplot(fig)
                                plt.close(fig)

                                progress.progress((index + 1) / replay_count)
                                time.sleep(interval)

                            st.success("Automatic transaction simulation completed.")
                            st.download_button(
                                "⬇️ Download Monitoring Log",
                                data=pd.DataFrame(history).to_csv(index=False).encode("utf-8"),
                                file_name="automatic_monitoring_log.csv",
                                mime="text/csv"
                            )
            except Exception as error:
                st.error(f"Automatic simulation error: {error}")
        else:
            st.info(
                "Upload your existing creditcard.csv file here. The app will automatically "
                f"select transaction rows and send them through the selected {ACTIVE_ENGINE} model."
            )

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(FOOTER_TEXT)
