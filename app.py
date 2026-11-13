"""
PoisonGuard - AI-Based Detection and Mitigation of Data Poisoning Attacks
Streamlit + Plotly dashboard for the existing Data_Poisoning_Project.

Run from the project root (inside the project's virtual environment):
    streamlit run app.py

Layout of this file
    1. Imports, configuration, palette
    2. Backend: data loading, experiment pipeline, persistence
    3. UI helpers (CSS, cards, charts)
    4. Pages
    5. Router
"""

from __future__ import annotations

import itertools
import json
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_and_preprocess_data
from src.attack import simulate_label_flipping, simulate_feature_perturbation
from src.detector import detect_poisoned_samples
from src.advanced_detectors import detect_with_isolation_forest, detect_with_lof
from src.supervised_detector import detect_with_supervised_ai
from src.evaluate import train_and_evaluate


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "glass.csv"
RESULTS = ROOT / "results"
RUNS_DIR = RESULTS / "runs"
HISTORY_FILE = RESULTS / "experiment_results.csv"
HISTORY_BACKUP = RESULTS / "experiment_results.backup.csv"
TARGET = "Type"
DEFAULT_PCT, DEFAULT_SEED = 15, 42

st.set_page_config(
    page_title="PoisonGuard | ML Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette
NAVY, TEAL, BLUE = "#0B1F3A", "#0D9488", "#2563EB"
C_CLEAN, C_POISON, C_CORRECT, C_REMOVE = "#16A34A", "#F97316", "#2563EB", "#7C3AED"
C_UNCHANGED, C_MODIFIED = "#0D9488", "#F97316"
C_HIT, C_FALSE = "#16A34A", "#F59E0B"

MODEL_ORDER = [
    ("clean", "Clean baseline", C_CLEAN),
    ("poisoned", "Poisoned model", C_POISON),
    ("corrected", "After KNN label correction", C_CORRECT),
    ("removed", "After sample removal", C_REMOVE),
]

# ADDED: Supervised AI to detection order
DET_ORDER = [
    ("knn", "KNN label consistency", BLUE),
    ("if", "Isolation Forest", TEAL),
    ("lof", "Local Outlier Factor", C_REMOVE),
    ("supervised", "Supervised AI (RF)", C_CLEAN),
]

NAV = [
    ("Dashboard", "📊"), ("Dataset Overview", "🗂️"), ("Attack Simulation", "⚔️"),
    ("Detection Analysis", "🔍"), ("Mitigation", "🛠️"), ("Model Performance", "📈"),
    ("Experiment History", "🕘"), ("Methodology", "🧭"), ("Reports", "📄"),
]
FEATURE_INFO = {
    "RI": "Refractive index", "Na": "Sodium", "Mg": "Magnesium", "Al": "Aluminium",
    "Si": "Silicon", "K": "Potassium", "Ca": "Calcium", "Ba": "Barium", "Fe": "Iron",
}


def _streamlit_supports_stretch() -> bool:
    try:
        major, minor = (int(p) for p in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except Exception:
        return False

STRETCH = _streamlit_supports_stretch()

def fit() -> dict:
    return {"width": "stretch"} if STRETCH else {"use_container_width": True}

_chart_ids = itertools.count()


# ============================================================
# 2. BACKEND
# ============================================================

@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return load_and_preprocess_data(str(DATA_PATH))


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def feature_columns(raw: pd.DataFrame) -> list:
    return [c for c in raw.columns if c != TARGET and str(c).lower() != "id"]


def evaluate(X_train, y_train, X_test, y_test) -> dict:
    r = train_and_evaluate(X_train, y_train, X_test, y_test)
    return {
        "accuracy": float(r["accuracy"]),
        "precision": float(r["precision"]),
        "recall": float(r["recall"]),
        "f1": float(r["f1"]),
        "confusion_matrix": np.asarray(r["confusion_matrix"]).tolist(),
        "classification_report": str(r["classification_report"]),
    }


@st.cache_data(show_spinner=False)
def baseline_metrics() -> dict:
    X_train, X_test, y_train, y_test = load_data()
    return evaluate(X_train, np.asarray(y_train).reshape(-1), X_test, y_test)


@st.cache_data(show_spinner=False)
def pca_2d():
    from sklearn.decomposition import PCA
    X_train, _, _, _ = load_data()
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(np.asarray(X_train, dtype=float))
    return Z, pca.explained_variance_ratio_.tolist()


def lab(x) -> str:
    try:
        f = float(x)
        return str(int(f)) if f.is_integer() else str(f)
    except (TypeError, ValueError):
        return str(x)


def as_indices(found, n: int) -> np.ndarray:
    arr = np.asarray(found)
    if arr.size == 0:
        return np.array([], dtype=int)
    if arr.dtype == bool and arr.size == n:
        return np.flatnonzero(arr).astype(int)
    return np.unique(arr.astype(int))


def safe_div(a, b) -> float:
    return a / b if b else 0.0


def detection_metrics(name: str, found, actual: set, n: int) -> dict:
    detected = set(int(i) for i in as_indices(found, n))
    tp, fp, fn = len(actual & detected), len(detected - actual), len(actual - detected)
    tn = n - tp - fp - fn
    p, r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    return {
        "name": name, "flagged": len(detected), "precision": p, "recall": r,
        "f1": safe_div(2 * p * r, p + r), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "indices": sorted(detected),
    }


def run_experiment(rate: float, seed: int, attack_type: str) -> dict:
    X_train, X_test, y_train, y_test = load_data()
    y_clean = np.asarray(y_train).reshape(-1).copy()
    n = len(y_clean)

    clean = evaluate(X_train, y_clean, X_test, y_test)

    # --- ATTACK SIMULATION ---
    if attack_type == "label_flipping":
        y_poisoned = simulate_label_flipping(y_clean.copy(), poison_rate=rate, random_state=seed)
        X_poisoned = X_train.copy()
        mod_mask = y_clean != y_poisoned
        flipped_idx = np.flatnonzero(mod_mask)
    elif attack_type == "feature_perturbation":
        X_poisoned, flipped_idx = simulate_feature_perturbation(X_train, poison_rate=rate, random_state=seed)
        y_poisoned = y_clean.copy()
        mod_mask = np.zeros(n, dtype=bool)
        mod_mask[flipped_idx] = True
    else:
        raise ValueError("Unknown attack type")

    poisoned = evaluate(X_poisoned, y_poisoned, X_test, y_test)

    # --- DETECTION ---
    # 1. KNN Label Consistency
    knn_found, y_corr = detect_poisoned_samples(X_poisoned, y_poisoned.copy())
    y_corr = np.asarray(y_corr).reshape(-1)
    knn_idx = as_indices(knn_found, n)
    corrected = evaluate(X_poisoned, y_corr, X_test, y_test)

    changed = y_corr != y_poisoned
    correction = {
        "labels_changed": int(changed.sum()),
        "restored_original": int((changed & mod_mask & (y_corr == y_clean)).sum()),
        "overwrote_clean_label": int((changed & ~mod_mask).sum()),
    }

    # 2. Removal
    keep = np.ones(n, dtype=bool)
    keep[knn_idx] = False
    removed, removal_note = None, None
    if keep.sum() >= 2 and len(np.unique(y_poisoned[keep])) >= 2:
        removed = evaluate(np.asarray(X_poisoned)[keep], y_poisoned[keep], X_test, y_test)
    else:
        removal_note = "Too few samples or classes remained."
    removal = {
        "n_removed": int(len(knn_idx)),
        "removed_flipped": int(mod_mask[knn_idx].sum()),
        "removed_clean": int((~mod_mask[knn_idx]).sum()),
        "note": removal_note,
    }

    # 3. Feature Detectors
    if_found = detect_with_isolation_forest(X_poisoned, random_state=seed)
    lof_found = detect_with_lof(X_poisoned)
    
    # 4. Supervised AI
    supervised_found = detect_with_supervised_ai(
        X_poisoned, y_poisoned, flipped_idx, random_state=seed
    )

    actual = set(int(i) for i in flipped_idx)
    detectors = {
        "knn": detection_metrics("KNN label consistency", knn_idx, actual, n),
        "if": detection_metrics("Isolation Forest", if_found, actual, n),
        "lof": detection_metrics("Local Outlier Factor", lof_found, actual, n),
        "supervised": detection_metrics("Supervised AI", supervised_found, actual, n),
    }

    classes = sorted(set(y_clean.tolist()) | set(y_poisoned.tolist()) | set(y_corr.tolist()))
    counts = lambda y: {lab(c): int((y == c).sum()) for c in classes}
    by_status = {lab(c): {"unchanged": int(((y_poisoned == c) & ~mod_mask).sum()),
                          "modified": int(((y_poisoned == c) & mod_mask).sum())} for c in classes}
    z = [[int(((y_clean == a) & (y_poisoned == b) & mod_mask).sum()) for b in classes] for a in classes]

    now = datetime.now()
    return {
        "run_id": now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4],
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "poison_rate": float(rate), "seed": int(seed), "attack_type": attack_type,
        "train_samples": int(n), "test_samples": int(len(y_test)),
        "flipped": int(len(flipped_idx)), "expected_flips": int(round(rate * n)),
        "flipped_indices": [int(i) for i in flipped_idx],
        "classes": [lab(c) for c in classes],
        "label_counts": {"clean": counts(y_clean), "poisoned": counts(y_poisoned), "corrected": counts(y_corr)},
        "poisoned_by_status": by_status,
        "flip_matrix": {"labels": [lab(c) for c in classes], "z": z},
        "models": {"clean": clean, "poisoned": poisoned, "corrected": corrected, "removed": removed},
        "correction": correction, "removal": removal, "detectors": detectors,
    }


def _json_default(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def history_row(r: dict) -> dict:
    m, d = r["models"], r["detectors"]
    return {
        "run_id": r["run_id"], "timestamp": r["timestamp"], "attack_type": r.get("attack_type", "label_flipping"),
        "poison_rate": r["poison_rate"], "seed": r["seed"],
        "train_samples": r["train_samples"], "test_samples": r["test_samples"], "flipped": r["flipped"],
        "clean_accuracy": m["clean"]["accuracy"], "poisoned_accuracy": m["poisoned"]["accuracy"],
        "corrected_accuracy": m["corrected"]["accuracy"],
        "removed_accuracy": m["removed"]["accuracy"] if m["removed"] else None,
        "clean_f1": m["clean"]["f1"], "poisoned_f1": m["poisoned"]["f1"], "corrected_f1": m["corrected"]["f1"],
        "removed_f1": m["removed"]["f1"] if m["removed"] else None,
        "knn_flagged": d["knn"]["flagged"], "knn_precision": d["knn"]["precision"], "knn_recall": d["knn"]["recall"],
        "supervised_flagged": d["supervised"]["flagged"], "supervised_precision": d["supervised"]["precision"], "supervised_recall": d["supervised"]["recall"],
        "if_flagged": d["if"]["flagged"], "lof_flagged": d["lof"]["flagged"],
    }


def persist_run(run: dict) -> str:
    problems = []
    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / f"{run['run_id']}.json").write_text(json.dumps(run, indent=2, default=_json_default), encoding="utf-8")
    except Exception as e:
        problems.append(f"detail file not saved ({e})")
    try:
        RESULTS.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame([history_row(run)])
        if HISTORY_FILE.exists():
            if not HISTORY_BACKUP.exists():
                HISTORY_BACKUP.write_bytes(HISTORY_FILE.read_bytes())
            combined = pd.concat([pd.read_csv(HISTORY_FILE), new], ignore_index=True, sort=False)
        else:
            combined = new
        tmp = HISTORY_FILE.with_suffix(".tmp")
        combined.to_csv(tmp, index=False)
        tmp.replace(HISTORY_FILE)
    except Exception as e:
        problems.append(f"history CSV not updated ({e})")
    return ("Warning: " + "; ".join(problems) + ".") if problems else ""


def read_history() -> pd.DataFrame:
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def load_run(run_id):
    if not isinstance(run_id, str) or not run_id: return None
    path = RUNS_DIR / f"{run_id}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def latest_saved_run():
    files = sorted(RUNS_DIR.glob("*.json")) if RUNS_DIR.exists() else []
    return load_run(files[-1].stem) if files else None


HIST_ALIASES = {
    "timestamp": ["timestamp", "datetime", "date", "time"],
    "poison_pct": ["poison_rate", "poisoning_rate", "poison_percentage", "poison_percent", "poison"],
    "seed": ["seed", "random_seed", "random_state"],
    "flipped": ["flipped", "labels_flipped", "n_flipped", "num_flipped"],
    "clean_acc": ["clean_accuracy", "clean_acc", "accuracy_clean"],
    "poisoned_acc": ["poisoned_accuracy", "poisoned_acc", "accuracy_poisoned"],
    "corrected_acc": ["corrected_accuracy", "mitigated_accuracy", "corrected_acc", "mitigated_acc", "knn_corrected_accuracy"],
    "removed_acc": ["removed_accuracy", "removal_accuracy"],
}
HIST_LABELS = {
    "timestamp": "Date & time", "poison_pct": "Poisoning %", "seed": "Seed", "flipped": "Labels flipped",
    "clean_acc": "Clean accuracy", "poisoned_acc": "Poisoned accuracy",
    "corrected_acc": "Mitigated accuracy (KNN)", "removed_acc": "Accuracy after removal",
}


def normalize_history(h: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=h.index)
    for key, names in HIST_ALIASES.items():
        merged = pd.Series(np.nan, index=h.index, dtype="float64") if key not in ("timestamp",) else pd.Series(None, index=h.index, dtype="object")
        for col in (c for c in names if c in h.columns):
            s = h[col] if key == "timestamp" else pd.to_numeric(h[col], errors="coerce")
            if key == "poison_pct" and s.notna().any() and s.max() <= 1:
                s = s * 100
            merged = merged.combine_first(s)
        out[key] = merged
    out["run_id"] = h["run_id"] if "run_id" in h.columns else np.nan
    return out


# ============================================================
# 3. UI HELPERS
# ============================================================

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown {{ font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; }}
.stApp {{ background: #F5F7FB; }}
.block-container {{ padding-top: 2rem; max-width: 1280px; }}
footer {{ visibility: hidden; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, #12305A 100%); }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {{ color: #CBD5E1; }}
.brand {{ font-size: 24px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.3px; padding-top: 6px; }}
.brand-sub {{ color: #5EEAD4; font-size: 11px; font-weight: 700; letter-spacing: 1.6px; text-transform: uppercase; margin-bottom: 18px; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 3px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 9px 14px; border-radius: 10px; width: 100%; cursor: pointer; transition: background .15s; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.08); }}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: linear-gradient(90deg, {TEAL}, {BLUE}); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: #FFFFFF; font-weight: 700; }}
.side-card {{ background: rgba(255,255,255,0.07); border-radius: 12px; padding: 12px 14px; font-size: 12.5px; color: #CBD5E1; line-height: 1.55; }}
.side-card b {{ color: #FFFFFF; }}
.eyebrow {{ color: {TEAL}; font-size: 12px; font-weight: 800; letter-spacing: 2px; text-transform: uppercase; }}
.page-title {{ font-size: 30px; font-weight: 800; color: #0F172A; letter-spacing: -0.5px; line-height: 1.2; }}
.page-subtitle {{ color: #64748B; font-size: 15px; margin: 4px 0 22px 0; }}
.section-title {{ font-size: 18px; font-weight: 800; color: #0F172A; margin: 26px 0 10px 0; }}
.hero {{ background: linear-gradient(110deg, {NAVY} 0%, #0F4C6B 55%, {TEAL} 100%); border-radius: 18px; padding: 30px 34px; color: #fff; margin-bottom: 22px; box-shadow: 0 10px 28px rgba(11,31,58,0.22); }}
.hero-eyebrow {{ font-size: 12px; letter-spacing: 2px; color: #99F6E4; font-weight: 700; margin-bottom: 6px; }}
.hero-title {{ font-size: 34px; font-weight: 800; letter-spacing: -0.5px; }}
.hero-tag {{ font-size: 17px; font-weight: 700; color: #99F6E4; margin: 4px 0 10px 0; }}
.hero-text {{ color: #E2E8F0; font-size: 15px; line-height: 1.6; max-width: 820px; }}
.kpi {{ background: #fff; border-radius: 14px; padding: 16px 18px; border-top: 4px solid {BLUE}; box-shadow: 0 2px 10px rgba(15,23,42,0.06); min-height: 118px; margin-bottom: 12px; }}
.kpi-label {{ color: #64748B; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .5px; }}
.kpi-value {{ font-size: 30px; font-weight: 800; color: {NAVY}; margin-top: 4px; line-height: 1.15; }}
.kpi-note {{ color: #64748B; font-size: 12.5px; margin-top: 4px; }}
.card {{ background: #fff; border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(15,23,42,0.06); margin-bottom: 12px; border-top: 4px solid {BLUE}; }}
.card h4 {{ margin: 0 0 6px 0; font-size: 16px; font-weight: 800; color: #0F172A; }}
.card p {{ margin: 0 0 6px 0; color: #475569; font-size: 14px; line-height: 1.55; }}
.tag {{ display: inline-block; font-size: 11.5px; font-weight: 700; padding: 3px 10px; border-radius: 999px; margin-bottom: 8px; }}
.tag-label {{ background: #DBEAFE; color: #1D4ED8; }}
.tag-feature {{ background: #CCFBF1; color: #0F766E; }}
.explain {{ background: #fff; border-left: 4px solid {TEAL}; border-radius: 8px; padding: 10px 14px; color: #475569; font-size: 13.5px; line-height: 1.55; margin: 2px 0 14px 0; }}
.flow {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 6px 0 16px 0; }}
.flow-step {{ flex: 1 1 150px; background: #fff; border-radius: 12px; padding: 12px 14px; box-shadow: 0 2px 8px rgba(15,23,42,0.06); border-top: 4px solid {TEAL}; }}
.flow-step.hot {{ border-top-color: {C_POISON}; }}
.flow-num {{ font-size: 11px; font-weight: 800; color: {TEAL}; letter-spacing: 1px; }}
.flow-title {{ font-size: 14.5px; font-weight: 800; color: #0F172A; margin: 2px 0; }}
.flow-desc {{ font-size: 12.5px; color: #64748B; line-height: 1.45; }}
.flow-arrow {{ align-self: center; color: #94A3B8; font-size: 20px; font-weight: 700; }}
.vflow {{ position: relative; margin: 6px 0 10px 0; }}
.vstep {{ display: flex; gap: 14px; align-items: flex-start; }}
.vnum {{ flex: 0 0 38px; height: 38px; border-radius: 50%; background: linear-gradient(135deg, {TEAL}, {BLUE}); color: #fff; font-weight: 800; display: flex; align-items: center; justify-content: center; font-size: 14px; }}
.vnum.hot {{ background: linear-gradient(135deg, {C_POISON}, #EA580C); }}
.vbody {{ flex: 1; background: #fff; border-radius: 12px; padding: 10px 16px; box-shadow: 0 2px 8px rgba(15,23,42,0.06); }}
.vbody .t {{ font-weight: 800; color: #0F172A; font-size: 15px; }}
.vbody .d {{ color: #64748B; font-size: 13.5px; line-height: 1.5; }}
.vconn {{ width: 2px; height: 14px; background: #CBD5E1; margin: 0 0 0 18px; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button {{
    background: linear-gradient(90deg, {TEAL}, {BLUE}); color: #fff; border: none; border-radius: 10px; font-weight: 700; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str):
    st.markdown(f'<div class="eyebrow">PoisonGuard</div><div class="page-title">{title}</div><div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", color: str = BLUE):
    st.markdown(f'<div class="kpi" style="border-top-color:{color}"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)


def explain(text: str):
    st.markdown(f'<div class="explain">💡 {text}</div>', unsafe_allow_html=True)


def card(title: str, body: str, color: str = BLUE, tag: str = "", tag_class: str = "tag-label"):
    tag_html = f'<span class="tag {tag_class}">{tag}</span><br>' if tag else ""
    st.markdown(f'<div class="card" style="border-top-color:{color}">{tag_html}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def flow(steps, hot=()):
    parts = []
    for i, (title, desc) in enumerate(steps):
        cls = "flow-step hot" if i in hot else "flow-step"
        parts.append(f'<div class="{cls}"><div class="flow-num">STEP {i + 1}</div><div class="flow-title">{title}</div><div class="flow-desc">{desc}</div></div>')
    st.markdown('<div class="flow">' + '<div class="flow-arrow">→</div>'.join(parts) + '</div>', unsafe_allow_html=True)


def vflow(steps, hot=()):
    parts = []
    for i, (title, desc) in enumerate(steps):
        cls = "vnum hot" if i in hot else "vnum"
        parts.append(f'<div class="vstep"><div class="{cls}">{i + 1}</div><div class="vbody"><div class="t">{title}</div><div class="d">{desc}</div></div></div>')
    st.markdown('<div class="vflow">' + '<div class="vconn"></div>'.join(parts) + '</div>', unsafe_allow_html=True)


def style_fig(fig, height=340):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=13, color="#1E293B"),
        margin=dict(l=10, r=10, t=20, b=10), hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title_text=""))
    fig.update_xaxes(showgrid=False, title_text=None)
    fig.update_yaxes(gridcolor="#E2E8F0")
    return fig


def show(fig, height=340):
    st.plotly_chart(style_fig(fig, height), key=f"chart_{next(_chart_ids)}", **fit())


def table(df: pd.DataFrame, fmt: dict | None = None):
    data = df.style.format(fmt, na_rep="—") if fmt else df
    st.dataframe(data, hide_index=True, **fit())


def pct(x, digits=1) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{digits}f}%"


def pp(delta) -> str:
    return f"{delta * 100:+.1f} pp"


def go_to(page: str):
    st.session_state["nav"] = page


def set_latest(run: dict):
    st.session_state["latest"] = run
    st.session_state["flash"] = ("success", f"Loaded experiment from {run['timestamp']} into the workspace.", "")


def execute_run(rate: float, seed: int, attack_type: str):
    err = None
    run = None
    try:
        with st.spinner(f"Running experiment ({attack_type})…"):
            run = run_experiment(rate, seed, attack_type)
    except Exception as exc:
        err = (f"Experiment failed: {exc}", traceback.format_exc())
    if err:
        st.session_state["flash"] = ("error", err[0], err[1])
    else:
        warn = persist_run(run)
        st.session_state["latest"] = run
        msg = f"Experiment complete: {attack_type} at {rate*100:.0f}%."
        st.session_state["flash"] = ("warning" if warn else "success", f"{msg} {warn}".strip(), "")
    st.rerun()


def show_flash():
    flash = st.session_state.pop("flash", None)
    if not flash: return
    kind, msg, detail = flash
    getattr(st, kind)(msg)
    if detail:
        with st.expander("Technical details"):
            st.code(detail)


def need_run(key: str, what: str = "results"):
    st.info(f"**Run an experiment to view {what}.** Nothing is shown here until a real experiment has been executed.")
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.button("Go to Attack Simulation", key=f"go_{key}", on_click=go_to, args=("Attack Simulation",), **fit())
    with c2:
        if st.button(f"▶ Quick run ({DEFAULT_PCT}%, seed {DEFAULT_SEED})", key=f"quick_{key}", type="primary", **fit()):
            execute_run(DEFAULT_PCT / 100, DEFAULT_SEED, "label_flipping")
    saved = latest_saved_run()
    if saved:
        with c3:
            st.button("Load last saved experiment", key=f"load_{key}", on_click=set_latest, args=(saved,), **fit())


def model_rows(run: dict):
    return [(k, label, color, run["models"][k]) for k, label, color in MODEL_ORDER if run["models"].get(k)]


def metrics_df(run: dict) -> pd.DataFrame:
    rows = [{"Training condition": label, "Accuracy": m["accuracy"], "Precision": m["precision"],
             "Recall": m["recall"], "F1": m["f1"]} for _, label, _, m in model_rows(run)]
    return pd.DataFrame(rows)


COLOR_MAP = {label: color for _, label, color in MODEL_ORDER}


def class_names(run: dict, size: int) -> list:
    names = [f"Type {c}" for c in run["classes"]]
    return names if len(names) == size else [f"Class {i}" for i in range(size)]


def perf_chart(run: dict, metrics=("accuracy", "f1")):
    names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score"}
    rows = [{"Model": label, "Metric": names[k], "Score": m[k]} for _, label, _, m in model_rows(run) for k in metrics]
    fig = px.bar(pd.DataFrame(rows), x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_map=COLOR_MAP, range_y=[0, 1.12])
    fig.update_traces(texttemplate="%{y:.1%}", textposition="outside", hovertemplate="%{fullData.name}<br>%{x}: %{y:.2%}<extra></extra>")
    fig.update_yaxes(tickformat=".0%")
    return fig


def class_dist_chart(raw: pd.DataFrame):
    c = raw[TARGET].value_counts().sort_index()
    df = pd.DataFrame({"Class": [f"Type {lab(i)}" for i in c.index], "Samples": c.values})
    fig = px.bar(df, x="Class", y="Samples", text="Samples", color_discrete_sequence=[BLUE])
    fig.update_traces(textposition="outside", hovertemplate="%{x}<br>%{y} samples<extra></extra>")
    return fig


def impact_chart(run: dict):
    base = run["models"]["clean"]["accuracy"]
    rows = [{"Stage": label, "Change": (m["accuracy"] - base) * 100}
            for k, label, _, m in model_rows(run) if k != "clean"]
    fig = px.bar(pd.DataFrame(rows), x="Stage", y="Change", color="Stage", color_discrete_map=COLOR_MAP, text="Change")
    fig.update_traces(texttemplate="%{y:+.1f} pp", textposition="outside", hovertemplate="%{x}<br>%{y:+.2f} pp vs clean<extra></extra>")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Accuracy change vs clean baseline (percentage points)")
    fig.add_hline(y=0, line_color="#64748B", line_width=1)
    return fig


def detection_summary_chart(run: dict):
    names = [d["name"] for k, _, _ in DET_ORDER for d in [run["detectors"][k]]]
    tps = [run["detectors"][k]["tp"] for k, _, _ in DET_ORDER]
    fps = [run["detectors"][k]["fp"] for k, _, _ in DET_ORDER]
    fig = go.Figure()
    fig.add_bar(name="Flagged and really flipped", x=names, y=tps, marker_color=C_HIT)
    fig.add_bar(name="Flagged but label was clean", x=names, y=fps, marker_color=C_FALSE)
    fig.update_layout(barmode="stack")
    fig.add_hline(y=run["flipped"], line_dash="dot", line_color="#0F172A",
                  annotation_text=f"Actual flipped labels: {run['flipped']}", annotation_position="top left")
    fig.update_yaxes(title_text="Training samples flagged")
    return fig


def label_status_charts(run: dict):
    classes = run["classes"]
    left, right = st.columns(2)
    with left:
        st.markdown("**Original training labels**")
        df = pd.DataFrame({"Class": [f"Type {c}" for c in classes],
                           "Samples": [run["label_counts"]["clean"][c] for c in classes]})
        fig = px.bar(df, x="Class", y="Samples", text="Samples", color_discrete_sequence=[C_UNCHANGED])
        fig.update_traces(textposition="outside")
        show(fig, 320)
    with right:
        st.markdown("**Poisoned training labels** (colour = label status)")
        fig = go.Figure()
        xs = [f"Type {c}" for c in classes]
        fig.add_bar(name="Unchanged label", x=xs, y=[run["poisoned_by_status"][c]["unchanged"] for c in classes], marker_color=C_UNCHANGED)
        fig.add_bar(name="Modified (flipped) label", x=xs, y=[run["poisoned_by_status"][c]["modified"] for c in classes], marker_color=C_MODIFIED)
        fig.update_layout(barmode="stack")
        show(fig, 320)


# ============================================================
# 4. PAGES
# ============================================================

def page_dashboard():
    header("Dashboard", "A one-screen overview of the whole project.")
    st.markdown(
        '<div class="hero"><div class="hero-eyebrow">MACHINE LEARNING · DATA INTEGRITY · SECURITY</div>'
        '<div class="hero-title">🛡️ PoisonGuard</div>'
        '<div class="hero-tag">Detecting and mitigating data poisoning in machine learning.</div>'
        '<div class="hero-text">Data poisoning happens when an attacker corrupts the data a model learns from. '
        'PoisonGuard simulates attacks on the Glass Identification dataset, tries to find the '
        'corrupted training samples, repairs the data, and measures what that does to the model.</div></div>',
        unsafe_allow_html=True)

    raw = load_raw()
    _, _, y_train, y_test = load_data()
    run = st.session_state.get("latest")
    base = run["models"]["clean"] if run else baseline_metrics()
    need = "Run an experiment"

    c = st.columns(3)
    with c[0]: kpi("Dataset size", str(len(raw)), "Records in glass.csv", BLUE)
    with c[1]: kpi("Training samples", str(len(y_train)), f"{len(y_test)} held out for testing", TEAL)
    with c[2]: kpi("Attack Type", run.get("attack_type", "—").replace("_", " ").title() if run else "—", f"{run['poison_rate']*100:.0f}% Poisoning" if run else need, C_POISON)
    
    c = st.columns(3)
    with c[0]: kpi("Supervised AI Detected", str(run["detectors"]["supervised"]["flagged"]) if run else "—", "Highest precision detector" if run else need, C_CLEAN)
    with c[1]: kpi("Clean model accuracy", pct(base["accuracy"]), "Trained on untouched labels", C_CLEAN)
    with c[2]: kpi("Mitigated model accuracy", pct(run["models"]["corrected"]["accuracy"]) if run else "—", "After KNN label correction" if run else need, C_CORRECT)

    if not run:
        need_run("dashboard", "the attack, detection and mitigation charts")
        return

    left, right = st.columns(2)
    with left:
        section("Clean vs poisoned vs mitigated")
        show(perf_chart(run))
        explain("Test accuracy and F1 of the model trained on clean, poisoned and repaired data.")
    with right:
        section("Detection summary")
        show(detection_summary_chart(run))
        explain("Green is a flipped label that was caught; amber is a clean sample flagged by mistake. "
                "The Supervised AI significantly outperforms feature-only detectors.")


def page_dataset():
    header("Dataset Overview", "What data the experiments use, before any attack happens.")
    raw = load_raw()
    X_train, X_test, y_train, y_test = load_data()
    feats = feature_columns(raw)
    missing = int(raw.isna().sum().sum())

    st.markdown("The **Glass Identification dataset** describes glass fragments. Each row is one fragment: nine numbers describe its chemical makeup, and **Type** is the target.")

    c = st.columns(4)
    with c[0]: kpi("Dataset", "Glass ID", "Glass Identification Dataset", BLUE)
    with c[1]: kpi("Total records", str(len(raw)), f"{len(feats)} numerical input features", TEAL)
    with c[2]: kpi("Target / classes", f"{raw[TARGET].nunique()} classes", f"Target column: {TARGET}", C_REMOVE)
    with c[3]: kpi("Train : test split", "80 : 20", f"{len(y_train)} training · {len(y_test)} testing", C_CLEAN)

    tab1, tab2, tab3, tab4 = st.tabs(["Preview", "Class distribution", "Feature distributions", "Statistics"])
    with tab1:
        st.dataframe(raw.head(15), **fit())
    with tab2:
        show(class_dist_chart(raw), 330)
    with tab3:
        feat = st.selectbox("Choose a feature", feats, key="feat_pick")
        fig = px.histogram(raw, x=feat, color=raw[TARGET].map(lambda v: f"Type {lab(v)}"), nbins=25, barmode="overlay", opacity=0.7,
                           color_discrete_sequence=[BLUE, TEAL, C_POISON, C_CLEAN, C_REMOVE, "#EF4444"])
        show(fig, 340)
    with tab4:
        st.dataframe(raw[feats].describe().T.round(3), **fit())


def page_attack():
    header("Attack Simulation", "Corrupt the training data, then see what it does to the model.")
    show_flash()

    c1, c2 = st.columns(2)
    with c1:
        card("Label Flipping", "Changes selected <b>training labels</b> to other valid classes. Features remain untouched. This is the most common academic attack.", C_POISON)
    with c2:
        card("Feature Perturbation", "Multiplies selected <b>training features</b> by extreme values. Labels remain correct. This breaks feature-based anomaly detectors.", C_POISON)

    section("Run an experiment")
    with st.form("run_form"):
        a, b, c, d = st.columns([2, 1, 1, 1])
        attack_type = a.selectbox("Attack Type", ["label_flipping", "feature_perturbation"], format_func=lambda x: x.replace("_", " ").title())
        pct_val = b.slider("Poisoning %", 5, 40, DEFAULT_PCT, step=5)
        seed = c.number_input("Seed", min_value=0, max_value=999999, value=DEFAULT_SEED, step=1)
        d.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        submitted = d.form_submit_button("▶ Run experiment", type="primary", **fit())
    if submitted:
        execute_run(pct_val / 100, int(seed), attack_type)

    run = st.session_state.get("latest")
    if not run:
        need_run("attack", "results")
        return

    section(f"Results of the latest experiment · {run['timestamp']}")
    c = st.columns(4)
    with c[0]: kpi("Original samples", str(run["train_samples"]), "All correct before attack", C_UNCHANGED)
    with c[1]: kpi("Samples attacked", str(run["flipped"]), f"Requested ≈ {run['expected_flips']}", C_MODIFIED)
    with c[2]: kpi("Attack Type", run.get("attack_type", "—").replace("_", " ").title(), "Simulated attack", C_POISON)
    with c[3]: kpi("Random seed", str(run["seed"]), "Reproduces this exact run", BLUE)

    section("Original vs poisoned label distribution")
    label_status_charts(run)
    
    left, right = st.columns(2)
    with left:
        section("Model performance before and after poisoning")
        sub = {"clean": run["models"]["clean"], "poisoned": run["models"]["poisoned"], "removed": None, "corrected": None}
        mini = {"models": sub}
        show(perf_chart(mini, metrics=("accuracy", "precision", "recall", "f1")), 340)
    with right:
        section("Data Overview")
        st.info("This run poisoned the data. Check the 'Detection Analysis' page to see how well the AI detects this specific attack type.")


def page_detection():
    header("Detection Analysis", "How the system finds suspicious training samples.")
    run = st.session_state.get("latest")
    
    c1, c2 = st.columns(2)
    with c1:
        card("Uses the labels", "<b>KNN label consistency</b> asks: does this sample's label agree with its nearest neighbours?", BLUE, "LABEL-BASED", "tag-label")
    with c2:
        card("Uses features only", "<b>Isolation Forest</b> and <b>Local Outlier Factor</b> look for unusual feature values.", TEAL, "FEATURE-SPACE", "tag-feature")

    c = st.columns(4)
    blurbs = {
        "knn": "Compares each label with its nearest neighbors.",
        "if": "Isolates points using random trees.",
        "lof": "Compares local density to neighbors.",
        "supervised": "Uses a Random Forest trained on feature-consistency scores to maximize precision.",
    }
    for col, (k, name, color) in zip(c, DET_ORDER):
        with col:
            body = blurbs[k]
            if run:
                d = run["detectors"][k]
                body += f"<br><br><b>Flagged:</b> {d['flagged']} &nbsp; <b>Precision:</b> {d['precision']:.3f}<br><b>Recall:</b> {d['recall']:.3f}"
            card(name, body, color, "AI" if k == "supervised" else "", "tag-feature")

    if not run:
        need_run("detection", "detection results")
        return

    section("Detector comparison")
    rows = [{"Detector": d["name"], "Metric": m, "Score": d[k]} for key, _, _ in DET_ORDER for d in [run["detectors"][key]]
            for m, k in [("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1")]]
    fig = px.bar(pd.DataFrame(rows), x="Detector", y="Score", color="Metric", barmode="group", range_y=[0, 1.1],
                 color_discrete_sequence=[BLUE, TEAL, C_POISON])
    fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
    show(fig, 340)
    explain("Precision: of the samples flagged, how many were really poisoned. Recall: of all poisoned samples, how many were found. F1 balances the two.")

    table(pd.DataFrame([{"Detector": d["name"], "Flagged": d["flagged"], "True flips caught": d["tp"], "Clean samples flagged": d["fp"],
                         "Flips missed": d["fn"], "Precision": d["precision"], "Recall": d["recall"], "F1": d["f1"]}
                        for k, _, _ in DET_ORDER for d in [run["detectors"][k]]]),
          {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"})
    
    if run.get("attack_type") == "label_flipping":
        st.warning("Isolation Forest and LOF detect outliers in feature space, not label flips. Their low numbers here prove they are the wrong tool for label flipping. The **Supervised AI** and **KNN** are the correct defenses.")
    else:
        st.success("Because this is a **Feature Perturbation** attack, Isolation Forest and LOF can finally detect the anomalies in feature space. Compare their scores here to the label flipping run!")

    left, right = st.columns(2)
    with left:
        section("Confusion matrix per detector")
        tabs = st.tabs([name for _, name, _ in DET_ORDER])
        for tab, (k, name, _) in zip(tabs, DET_ORDER):
            with tab:
                d = run["detectors"][k]
                z = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]])
                fig = px.imshow(z, x=["Not flagged", "Flagged"], y=["Label was clean", "Label was poisoned"], text_auto=True,
                                aspect="auto", color_continuous_scale=["#EFF6FF", "#60A5FA", NAVY],
                                labels=dict(x="Detector decision", y="Truth", color="Samples"))
                fig.update_layout(coloraxis_showscale=False)
                show(fig, 300)
    with right:
        section("Where the samples sit")
        choice = st.radio("Mark samples flagged by", [n for _, n, _ in DET_ORDER], horizontal=True, key="pca_det")
        key = next(k for k, n, _ in DET_ORDER if n == choice)
        Z, var = pca_2d()
        flagged = set(run["detectors"][key]["indices"])
        flipped = set(run["flipped_indices"])
        df = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "Index": range(len(Z)),
                           "Label status": ["Poisoned" if i in flipped else "Clean" for i in range(len(Z))],
                           "Detector": ["Flagged" if i in flagged else "Not flagged" for i in range(len(Z))]})
        fig = px.scatter(df, x="PC1", y="PC2", color="Label status", symbol="Detector", hover_data=["Index"],
                         color_discrete_map={"Clean": C_UNCHANGED, "Poisoned": C_MODIFIED},
                         symbol_map={"Not flagged": "circle", "Flagged": "diamond"})
        fig.update_traces(marker=dict(size=9, opacity=0.8))
        show(fig, 300)
    explain("PCA projection of the training features. Colour shows the true label status; diamonds are the samples the selected detector flagged.")


def page_mitigation():
    header("Mitigation", "What happens after suspicious samples are found.")
    run = st.session_state.get("latest")
    
    c1, c2 = st.columns(2)
    with c1:
        card("KNN-based label correction", "Each flagged sample is given the majority label of its nearest neighbours. Keeps all training data, but a wrong correction replaces a label that was actually right.", C_CORRECT)
    with c2:
        card("Removal of flagged samples", "Flagged samples are deleted from the training set. Removes wrong labels, but also removes any clean samples that were flagged by mistake.", C_REMOVE)

    if not run:
        need_run("mitigation", "the mitigation comparison")
        return

    mdf = metrics_df(run)
    base_poison = run["models"]["poisoned"]["accuracy"]
    show_df = mdf.copy()
    show_df["Accuracy vs poisoned"] = (show_df["Accuracy"] - base_poison) * 100
    section("Four training conditions compared")
    table(show_df, {"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}", "Accuracy vs poisoned": "{:+.1f} pp"})

    rows = mdf.melt(id_vars="Training condition", var_name="Metric", value_name="Score")
    fig = px.bar(rows, x="Metric", y="Score", color="Training condition", barmode="group",
                 color_discrete_map=COLOR_MAP, range_y=[0, 1.1])
    fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
    show(fig, 360)
    explain("Each group is one metric; each colour is a training condition. All models are scored on the same clean test set.")


def page_performance():
    header("Model Performance", "Detailed metrics for every model trained in the latest experiment.")
    run = st.session_state.get("latest")
    if not run:
        need_run("performance", "model metrics")
        return

    section("Metrics by training condition")
    show(perf_chart(run, metrics=("accuracy", "precision", "recall", "f1")), 380)
    table(metrics_df(run), {"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}"})

    section("Confusion matrix and classification report")
    options = {label: m for _, label, _, m in model_rows(run)}
    pick = st.selectbox("Model", list(options), key="perf_model")
    m = options[pick]
    left, right = st.columns([1, 1])
    with left:
        cm = np.asarray(m["confusion_matrix"])
        names = class_names(run, cm.shape[0])
        fig = px.imshow(cm, x=names, y=names, text_auto=True, aspect="auto", color_continuous_scale=["#EFF6FF", "#60A5FA", NAVY],
                        labels=dict(x="Predicted", y="Actual", color="Samples"))
        fig.update_layout(coloraxis_showscale=False)
        show(fig, 380)
    with right:
        st.markdown("**Classification report**")
        st.code(m["classification_report"])


def page_history():
    header("Experiment History", "Every completed experiment, saved and exportable.")
    raw_hist = read_history()
    if raw_hist.empty:
        st.info("**No experiments recorded yet.** Run one from Attack Simulation and it will appear here.")
        st.button("Go to Attack Simulation", key="go_hist", on_click=go_to, args=("Attack Simulation",))
        return
    norm = normalize_history(raw_hist)
    
    if "attack_type" in raw_hist.columns:
        st.caption("Attack types are recorded in the CSV. Supervised AI metrics are also stored.")

    view = norm.drop(columns=["run_id"]).rename(columns=HIST_LABELS)
    pct_cols = [HIST_LABELS[k] for k in ("clean_acc", "poisoned_acc", "corrected_acc", "removed_acc")]
    shown = view.copy()
    for c in pct_cols:
        shown[c] = pd.to_numeric(shown[c], errors="coerce") * 100

    section(f"{len(view)} recorded experiment(s)")
    table(shown.iloc[::-1], {**{c: "{:.1f}%" for c in pct_cols}, "Poisoning %": "{:.0f}%"})
    st.download_button("⬇ Download experiment history (CSV)", raw_hist.to_csv(index=False).encode("utf-8"),
                       file_name="poisonguard_experiment_history.csv", mime="text/csv", key="dl_hist", **fit())

    section("Inspect a previous experiment")
    labels = [f"#{i + 1} · {r['Date & time']} · {r['Poisoning %']:.0f}%" if pd.notna(r["Poisoning %"]) else f"#{i + 1}"
              for i, (_, r) in enumerate(view.iterrows())]
    idx = st.selectbox("Experiment", range(len(labels)), index=len(labels) - 1, format_func=lambda i: labels[i], key="hist_pick")
    run = load_run(norm.iloc[idx]["run_id"])
    if run:
        c = st.columns(4)
        with c[0]: kpi("Attack", run.get("attack_type", "—").replace("_", " ").title(), "Type of simulation", C_POISON)
        with c[1]: kpi("Labels flipped", str(run["flipped"]), f"of {run['train_samples']}", C_MODIFIED)
        with c[2]: kpi("Clean → poisoned", f"{pct(run['models']['clean']['accuracy'])} → {pct(run['models']['poisoned']['accuracy'])}", "Test accuracy", C_CLEAN)
        with c[3]: kpi("Supervised AI F1", f"{run['detectors']['supervised']['f1']:.2f}", "Highest precision detector", BLUE)
        show(perf_chart(run), 320)
        st.button("Load this experiment into the workspace", key="load_hist", on_click=set_latest, args=(run,), type="primary")


def page_methodology():
    header("Methodology", "The complete pipeline, from raw CSV to results.")
    vflow([
        ("Dataset loading", "glass.csv with 214 records: nine numerical features and the Type target."),
        ("Data preprocessing", "Missing-value handling and StandardScaler feature scaling."),
        ("Train–test split", "80 % of the data trains the model; 20 % is kept clean for fair evaluation."),
        ("Clean baseline", "Classifier trained on the original labels. Its test score is the reference point."),
        ("Attack Simulation", "Label flipping OR Feature perturbation. The test set is never poisoned."),
        ("Detection", "KNN, Isolation Forest, LOF, and a Supervised Random Forest."),
        ("Mitigation", "KNN-based label correction, or removal of flagged samples."),
        ("Evaluation", "Retrain on each version of the data; score on the same clean test set."),
    ], hot=(4, 5))


def page_reports():
    header("Reports", "Download results and the figures generated by the project.")
    show_flash()
    run = st.session_state.get("latest")
    hist = read_history()

    section("Experiment results (CSV)")
    if not hist.empty:
        st.dataframe(hist.tail(20).iloc[::-1], **fit())
        st.download_button("⬇ Download experiment results (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           file_name="poisonguard_experiment_results.csv", mime="text/csv", key="dl_csv", **fit())

    if run:
        section("Latest experiment report (JSON)")
        report = {"project": "PoisonGuard", **run}
        st.download_button("⬇ Download latest experiment report (JSON)", json.dumps(report, indent=2, default=_json_default).encode("utf-8"),
                           file_name=f"poisonguard_report_{run['run_id']}.json", mime="application/json", key="dl_json", **fit())


# ============================================================
# 5. ROUTER
# ============================================================

if not DATA_PATH.exists():
    st.error(f"Dataset not found at {DATA_PATH}.")
    st.stop()

st.session_state.setdefault("nav", "Dashboard")
st.session_state.setdefault("latest", None)
ICONS = dict(NAV)

with st.sidebar:
    st.markdown('<div class="brand">🛡️ PoisonGuard</div><div class="brand-sub">ML Security Analytics</div>', unsafe_allow_html=True)
    st.radio("Navigation", [n for n, _ in NAV], format_func=lambda n: f"{ICONS[n]}  {n}", key="nav", label_visibility="collapsed")
    st.markdown("---")
    _latest = st.session_state.get("latest")
    if _latest:
        st.markdown(f'<div class="side-card"><b>Latest experiment</b><br>{_latest["timestamp"]}<br>'
                    f'{_latest.get("attack_type", "Label Flip").replace("_", " ").title()}<br>{_latest["flipped"]} labels/samples attacked</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="side-card"><b>No experiment run yet</b><br>Open <i>Attack Simulation</i> to run one.</div>', unsafe_allow_html=True)

PAGES = {
    "Dashboard": page_dashboard, "Dataset Overview": page_dataset, "Attack Simulation": page_attack,
    "Detection Analysis": page_detection, "Mitigation": page_mitigation, "Model Performance": page_performance,
    "Experiment History": page_history, "Methodology": page_methodology, "Reports": page_reports,
}

try:
    if st.session_state["nav"] not in ("Attack Simulation", "Reports"):
        show_flash()
    PAGES[st.session_state["nav"]]()
except Exception as _err:
    st.error(f"This page could not be displayed: {_err}")
    with st.expander("Technical details"):
        st.code(traceback.format_exc())

st.markdown("---")
st.caption("PoisonGuard · AI-based detection and mitigation of data poisoning · Academic project")