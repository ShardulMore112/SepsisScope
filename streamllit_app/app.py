# ============================================================
# SepsisScope (X-FedSepsis) - Streamlit Research Prototype
# ============================================================
#
# Upload one PhysioNet/CinC Sepsis Challenge .psv patient file
# and perform strictly causal hour-by-hour inference using:
#
#   1. GRU5
#   2. LSTM4
#   3. TR1 Causal Transformer
#
# Decision rule:
#   OR rule:
#   If ANY model crosses its alert threshold (defaulting to
#   the frozen validation thresholds), raise a sepsis alert.
#
# Also surfaces saved Stage 4 and F0 evaluation artifacts from
# reports/final_evaluation/ and results/model_result/.
#
# IMPORTANT:
#   Academic research prototype only.
#   NOT a clinical diagnostic system.
#
# ============================================================

import hashlib
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn


# ============================================================
# PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
GRU_CHECKPOINT = CHECKPOINT_DIR / "gru_family" / "gru-5.pt"
LSTM_CHECKPOINT = CHECKPOINT_DIR / "lstm_family" / "lstm-4.pt"
TRANSFORMER_CHECKPOINT = CHECKPOINT_DIR / "transformer_family" / "TR-1.pt"

MEDIAN_FILE = PROJECT_ROOT / "results" / "preprocessing_result" / "training_medians.csv"
FINAL_EVAL_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
MODEL_RESULT_DIR = PROJECT_ROOT / "results" / "model_result"


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# ORIGINAL 40 PHYSIONET FEATURES
# ============================================================

BASE_FEATURES = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
    "ICULOS",
]

INPUT_SIZE = 80
MAX_TR1_SEQUENCE_LENGTH = 512


# ============================================================
# FROZEN VALIDATION THRESHOLDS
# ============================================================

GRU_THRESHOLD = 0.86
LSTM_THRESHOLD = 0.84
TRANSFORMER_THRESHOLD = 0.80

DEFAULT_THRESHOLDS = {
    "GRU5": GRU_THRESHOLD,
    "LSTM4": LSTM_THRESHOLD,
    "TR1": TRANSFORMER_THRESHOLD,
}

MODEL_COLORS = {
    "GRU5": "#1f77b4",
    "LSTM4": "#ff7f0e",
    "TR1": "#2ca02c",
}


# ============================================================
# CHECKPOINT LOADER
# ============================================================

def clean_state_dict(state_dict):
    """Remove common DataParallel prefix if present."""
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key[len("module."):] if key.startswith("module.") else key
        cleaned[new_key] = value
    return cleaned


def load_checkpoint(model, checkpoint_path):
    """
    Load a trained checkpoint and provide a useful error
    message if the architecture does not match.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found:\n{checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    state_dict = clean_state_dict(state_dict)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            "\n\nCheckpoint architecture mismatch.\n\n"
            f"Checkpoint:\n{checkpoint_path}\n\n"
            f"Model class:\n{model.__class__.__name__}\n\n"
            f"Original error:\n{e}\n"
        )

    model.to(DEVICE)
    model.eval()
    return model


# ============================================================
# MODEL DEFINITIONS (UNCHANGED)
# ============================================================

class GRU5(nn.Module):
    """
    GRU5:
        input_size = 80
        hidden_size = 256
        num_layers = 2
        dropout = 0.2
    """

    def __init__(self, input_size=80, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.gru(x)
        return self.output(output).squeeze(-1)


class LSTM4(nn.Module):
    """
    LSTM4:
        input_size = 80
        hidden_size = 128
        num_layers = 2
        dropout = 0.2
    """

    def __init__(self, input_size=80, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.output(output).squeeze(-1)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.
    The TR-1 checkpoint contains positional_encoding.pe of shape [1, 512, 64],
    so max_len MUST be 512.
    """

    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        sequence_length = x.size(1)
        if sequence_length > self.pe.size(1):
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"maximum supported length {self.pe.size(1)}."
            )
        return x + self.pe[:, :sequence_length, :]


class CausalTransformer(nn.Module):
    """
    TR1:
        input_size = 80, d_model = 64, nhead = 4, num_layers = 2,
        dim_feedforward = 128, dropout = 0.1, max_len = 512.
    Strict causal attention prevents future information from being used at time t.
    """

    def __init__(
        self,
        input_size=80,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
        max_len=512,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model=d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        seq_len = x.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.encoder(x, mask=causal_mask)
        x = self.dropout(x)
        return self.output_layer(x).squeeze(-1)


# ============================================================
# DATA & MODEL LOADERS
# ============================================================

@st.cache_data
def load_training_medians():
    """Load training-set imputation medians from results/preprocessing_result."""
    if not MEDIAN_FILE.exists():
        raise FileNotFoundError(f"Training median file not found:\n\n{MEDIAN_FILE}")

    medians_df = pd.read_csv(MEDIAN_FILE)
    if "feature" not in medians_df.columns:
        raise ValueError("training_medians.csv does not contain a 'feature' column.")

    possible_value_columns = ["training_median_after_causal_ffill", "median"]
    value_column = next(
        (col for col in possible_value_columns if col in medians_df.columns),
        None,
    )
    if value_column is None:
        raise ValueError(
            "Could not find median value column. Expected one of: "
            + ", ".join(possible_value_columns)
        )

    medians = medians_df.set_index("feature")[value_column].reindex(BASE_FEATURES)
    missing_features = medians[medians.isna()].index.tolist()
    if missing_features:
        raise ValueError("Training medians missing for:\n" + "\n".join(missing_features))

    return medians.astype(float)


def preprocess_patient(raw_df, training_medians):
    """
    F0 representation: 40 raw variables + 40 missingness indicators = 80 features.
    Causal forward fill + training-only median imputation.
    """
    df = raw_df.copy()
    missing_columns = [f for f in BASE_FEATURES if f not in df.columns]
    if missing_columns:
        raise ValueError(
            "Uploaded PSV is missing required columns:\n\n" + ", ".join(missing_columns)
        )

    values = df[BASE_FEATURES].copy()
    for feature in BASE_FEATURES:
        values[feature] = pd.to_numeric(values[feature], errors="coerce")

    values = values.replace(-1, np.nan)
    missingness = values.isna().astype(np.float32)
    values = values.ffill().fillna(training_medians)

    values = values[BASE_FEATURES]
    missingness = missingness[BASE_FEATURES]

    values_array = values.to_numpy(dtype=np.float32)
    missingness_array = missingness.to_numpy(dtype=np.float32)
    return np.concatenate([values_array, missingness_array], axis=1)


def get_missing_checkpoints():
    """Return list of (model_name, path) for any missing local checkpoint files."""
    expected = [
        ("GRU5", GRU_CHECKPOINT),
        ("LSTM4", LSTM_CHECKPOINT),
        ("TR1", TRANSFORMER_CHECKPOINT),
    ]
    return [(name, path) for name, path in expected if not path.exists()]


@st.cache_resource
def load_models():
    """Load the three frozen F0 architecture checkpoints."""
    gru = load_checkpoint(
        GRU5(input_size=80, hidden_size=256, num_layers=2, dropout=0.2),
        GRU_CHECKPOINT,
    )
    lstm = load_checkpoint(
        LSTM4(input_size=80, hidden_size=128, num_layers=2, dropout=0.2),
        LSTM_CHECKPOINT,
    )
    transformer = load_checkpoint(
        CausalTransformer(
            input_size=80,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            max_len=512,
        ),
        TRANSFORMER_CHECKPOINT,
    )
    return {"GRU5": gru, "LSTM4": lstm, "TR1": transformer}


# ============================================================
# CAUSAL INFERENCE & DECISION LOGIC
# ============================================================

def compute_file_fingerprint(file_bytes):
    """Return a SHA-256 content fingerprint for an uploaded PSV payload."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_sequence_length(sequence_length, max_len=MAX_TR1_SEQUENCE_LENGTH):
    """Validate trajectory length against TR1 positional encoding capacity."""
    if sequence_length <= 0:
        raise ValueError("Patient trajectory contains no hourly observations.")
    if sequence_length > max_len:
        raise ValueError(
            f"Patient trajectory has {sequence_length} hourly rows, which exceeds "
            f"the TR1 Causal Transformer positional encoding limit of {max_len} hours. "
            "To preserve full-trajectory fidelity, this prototype does not truncate "
            "patient data."
        )


def thresholds_are_frozen(thresholds):
    """Return True when active thresholds match the frozen validation defaults."""
    return (
        abs(thresholds["GRU5"] - GRU_THRESHOLD) < 1e-9
        and abs(thresholds["LSTM4"] - LSTM_THRESHOLD) < 1e-9
        and abs(thresholds["TR1"] - TRANSFORMER_THRESHOLD) < 1e-9
    )


def run_causal_inference(X, models):
    """
    At hour t, only rows 0:t are supplied. Future rows are never supplied.
    The probability for hour t is the model's output at the final timestep t.
    """
    sequence_length = X.shape[0]
    validate_sequence_length(sequence_length)
    results = {"GRU5": [], "LSTM4": [], "TR1": []}

    progress = st.progress(0, text="Running causal inference...")
    try:
        for t in range(sequence_length):
            current_sequence = X[: t + 1]
            tensor = torch.tensor(current_sequence, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            with torch.no_grad():
                for model_name, model in models.items():
                    logits = model(tensor)
                    probability = torch.sigmoid(logits[0, -1]).item()
                    results[model_name].append(probability)

            progress.progress(
                (t + 1) / sequence_length,
                text=f"Running causal inference: hour {t + 1}/{sequence_length}",
            )
    finally:
        progress.empty()

    return {key: np.asarray(value, dtype=np.float32) for key, value in results.items()}


def calculate_or_decision(probabilities, thresholds=None):
    """Compute per-model threshold crossings and OR ensemble alert vector."""
    active_thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    gru_positive = probabilities["GRU5"] >= active_thresholds["GRU5"]
    lstm_positive = probabilities["LSTM4"] >= active_thresholds["LSTM4"]
    transformer_positive = probabilities["TR1"] >= active_thresholds["TR1"]
    any_positive = gru_positive | lstm_positive | transformer_positive

    return {
        "GRU5": gru_positive,
        "LSTM4": lstm_positive,
        "TR1": transformer_positive,
        "OR": any_positive,
    }


def get_first_alert(decisions):
    """Return zero-based index of first OR alert, or None if no alert fired."""
    alert_indices = np.where(decisions["OR"])[0]
    if len(alert_indices) == 0:
        return None
    return int(alert_indices[0])


# ============================================================
# INTERACTIVE TRAJECTORY VISUALIZATION HELPERS
# ============================================================

def build_trajectory_dataframe(probabilities, thresholds):
    """Build a long-form DataFrame for interactive Altair trajectory plotting."""
    n_hours = len(probabilities["GRU5"])
    hours = np.arange(1, n_hours + 1)
    frames = []
    for model_name in ("GRU5", "LSTM4", "TR1"):
        probs = np.asarray(probabilities[model_name], dtype=float)
        thresh = float(thresholds[model_name])
        frames.append(
            pd.DataFrame(
                {
                    "Hour": hours,
                    "Model": model_name,
                    "Probability": probs,
                    "Threshold": thresh,
                    "Status": np.where(probs >= thresh, "POSITIVE", "NEGATIVE"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_trajectory_chart(probabilities, thresholds, first_alert):
    """Create an interactive Altair chart of causal probability trajectories and thresholds."""
    traj_df = build_trajectory_dataframe(probabilities, thresholds)
    n_hours = len(probabilities["GRU5"])
    thresh_df = pd.DataFrame(
        [
            {"Model": name, "Threshold": float(thresholds[name]), "Label": f"{name} threshold ({thresholds[name]:.2f})"}
            for name in ("GRU5", "LSTM4", "TR1")
        ]
    )

    color_scale = alt.Scale(
        domain=["GRU5", "LSTM4", "TR1"],
        range=[MODEL_COLORS["GRU5"], MODEL_COLORS["LSTM4"], MODEL_COLORS["TR1"]],
    )

    nearest = alt.selection_point(
        nearest=True,
        on="pointerover",
        fields=["Hour"],
        empty=False,
    )

    if n_hours == 1:
        x_encoding = alt.X(
            "Hour:Q",
            title="ICU Hour",
            scale=alt.Scale(domain=[0.5, 1.5]),
            axis=alt.Axis(values=[1], format="d"),
        )
    else:
        x_encoding = alt.X(
            "Hour:Q",
            title="ICU Hour",
            scale=alt.Scale(domain=[1, n_hours]),
            axis=alt.Axis(tickMinStep=1),
        )

    base = alt.Chart(traj_df).encode(
        x=x_encoding,
        y=alt.Y(
            "Probability:Q",
            title="Predicted Sepsis Probability",
            scale=alt.Scale(domain=[0.0, 1.0]),
        ),
        color=alt.Color("Model:N", scale=color_scale, title="Model"),
    )

    lines = base.mark_line(strokeWidth=2.5)
    point_opacity = alt.value(1.0) if n_hours == 1 else alt.condition(nearest, alt.value(1.0), alt.value(0.35))
    points = base.mark_circle(size=90 if n_hours == 1 else 55).encode(
        opacity=point_opacity,
        tooltip=[
            alt.Tooltip("Hour:Q", title="Hour", format="d"),
            alt.Tooltip("Model:N", title="Model"),
            alt.Tooltip("Probability:Q", title="Probability", format=".4f"),
            alt.Tooltip("Threshold:Q", title="Threshold", format=".2f"),
            alt.Tooltip("Status:N", title="Decision"),
        ],
    ).add_params(nearest)

    threshold_rules = alt.Chart(thresh_df).mark_rule(
        strokeDash=[6, 4],
        strokeWidth=1.5,
        opacity=0.8,
    ).encode(
        y="Threshold:Q",
        color=alt.Color("Model:N", scale=color_scale, legend=None),
        tooltip=[alt.Tooltip("Label:N", title="Active threshold")],
    )

    layers = [lines, points, threshold_rules]

    if first_alert is not None:
        alert_hour_num = first_alert + 1
        alert_df = pd.DataFrame(
            [{"Hour": alert_hour_num, "Label": f"First OR alert (Hour {alert_hour_num})"}]
        )
        alert_rule = alt.Chart(alert_df).mark_rule(
            color="#d62728",
            strokeDash=[3, 3],
            strokeWidth=2.2,
        ).encode(
            x="Hour:Q",
            tooltip=[alt.Tooltip("Label:N", title="OR Alert")],
        )
        if n_hours == 1:
            text_align, text_dx = "center", 0
        elif alert_hour_num > n_hours * 0.7:
            text_align, text_dx = "right", -6
        else:
            text_align, text_dx = "left", 6

        alert_text = alt.Chart(alert_df).mark_text(
            align=text_align,
            dx=text_dx,
            dy=0,
            color="#d62728",
            fontWeight="bold",
        ).encode(
            x="Hour:Q",
            y=alt.value(18),
            text="Label:N",
        )
        layers.extend([alert_rule, alert_text])

    return (
        alt.layer(*layers)
        .properties(height=380, title="Strictly Causal Model Probability Trajectories")
        .interactive()
    )


# ============================================================
# SAVED EVALUATION ARTIFACT LOADERS
# ============================================================

@st.cache_data
def load_final_evaluation_data():
    """Load existing Stage 4 evaluation JSON and CSV summaries if present."""
    data = {}
    metrics_path = FINAL_EVAL_DIR / "final_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            data["final_metrics"] = json.load(f)

    csv_files = {
        "component_metrics": FINAL_EVAL_DIR / "component_and_ensemble_test_metrics.csv",
        "alert_categories": FINAL_EVAL_DIR / "alert_category_counts.csv",
        "early_warning": FINAL_EVAL_DIR / "early_warning_statistics.csv",
        "calibration_bins": FINAL_EVAL_DIR / "calibration_bins.csv",
        "bootstrap_ci": FINAL_EVAL_DIR / "patient_bootstrap_95ci.csv",
        "patient_cm": FINAL_EVAL_DIR / "patient_confusion_matrix.csv",
        "timestep_cm": FINAL_EVAL_DIR / "timestep_confusion_matrix.csv",
    }
    for key, path in csv_files.items():
        if path.exists():
            if key in ("patient_cm", "timestep_cm"):
                data[key] = pd.read_csv(path, index_col=0)
            elif key == "early_warning":
                ew = pd.read_csv(path, index_col=0)
                data[key] = ew.iloc[:, 0].to_dict()
            else:
                data[key] = pd.read_csv(path)
    return data


@st.cache_data
def load_f0_model_summaries():
    """
    Load recorded validation and test metrics for the three demo models
    (GRU-5, LSTM-4, TR-1 on F0) from results/model_result/.
    """
    rows = []

    gru_path = MODEL_RESULT_DIR / "gru_family" / "gru_family_summary.json"
    if gru_path.exists():
        with open(gru_path, "r", encoding="utf-8") as f:
            gru_data = json.load(f)
        for exp in gru_data.get("experiments", []):
            if exp.get("experiment", {}).get("id") == "GRU-5":
                val = exp["validation"]
                tst = exp["test"]
                rows.append(
                    {
                        "Model": "GRU5 (F0)",
                        "Frozen Threshold": float(val["Threshold"]),
                        "Val AUPRC": float(val["AUPRC"]),
                        "Val AUROC": float(val["AUROC"]),
                        "Val F1": float(val["F1"]),
                        "Test AUPRC": float(tst["AUPRC"]),
                        "Test AUROC": float(tst["AUROC"]),
                        "Test F1": float(tst["F1"]),
                        "Test Sensitivity": float(tst["Sensitivity"]),
                        "Test Specificity": float(tst["Specificity"]),
                    }
                )

    lstm_path = MODEL_RESULT_DIR / "lstm_family" / "lstm_family_summary.json"
    if lstm_path.exists():
        with open(lstm_path, "r", encoding="utf-8") as f:
            lstm_data = json.load(f)
        for exp in lstm_data.get("experiments", []):
            if exp.get("experiment", {}).get("id") == "LSTM-4":
                val = exp["validation"]
                tst = exp["test"]
                rows.append(
                    {
                        "Model": "LSTM4 (F0)",
                        "Frozen Threshold": float(val["Threshold"]),
                        "Val AUPRC": float(val["AUPRC"]),
                        "Val AUROC": float(val["AUROC"]),
                        "Val F1": float(val["F1"]),
                        "Test AUPRC": float(tst["AUPRC"]),
                        "Test AUROC": float(tst["AUROC"]),
                        "Test F1": float(tst["F1"]),
                        "Test Sensitivity": float(tst["Sensitivity"]),
                        "Test Specificity": float(tst["Specificity"]),
                    }
                )

    tr_path = MODEL_RESULT_DIR / "transformer_family" / "transformer_family_summary.json"
    if tr_path.exists():
        with open(tr_path, "r", encoding="utf-8") as f:
            tr_data = json.load(f)
        tr1 = tr_data.get("experiments", {}).get("TR-1")
        if tr1:
            val = tr1["validation"]
            tst = tr1["test"]
            rows.append(
                {
                    "Model": "TR1 (F0)",
                    "Frozen Threshold": float(val["threshold"]),
                    "Val AUPRC": float(val["auprc"]),
                    "Val AUROC": float(val["auroc"]),
                    "Val F1": float(val["f1"]),
                    "Test AUPRC": float(tst["auprc"]),
                    "Test AUROC": float(tst["auroc"]),
                    "Test F1": float(tst["f1"]),
                    "Test Sensitivity": float(tst["sensitivity"]),
                    "Test Specificity": float(tst["specificity"]),
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# UI SECTIONS
# ============================================================

def _reset_thresholds():
    """Reset sidebar threshold sliders back to the frozen validation defaults."""
    st.session_state["threshold_gru5"] = GRU_THRESHOLD
    st.session_state["threshold_lstm4"] = LSTM_THRESHOLD
    st.session_state["threshold_tr1"] = TRANSFORMER_THRESHOLD


def render_sidebar():
    """Render system metadata and interactive alert threshold controls."""
    st.session_state.setdefault("threshold_gru5", GRU_THRESHOLD)
    st.session_state.setdefault("threshold_lstm4", LSTM_THRESHOLD)
    st.session_state.setdefault("threshold_tr1", TRANSFORMER_THRESHOLD)

    with st.sidebar:
        st.header("System Information")
        st.write(f"Device: `{DEVICE}`")
        st.write(f"Input features: `{INPUT_SIZE}`")
        st.write("Representation: `F0`")
        st.write("Inference: `Strictly causal`")
        st.write("Decision rule: `OR`")

        st.divider()
        st.subheader("Alert Thresholds (Live Demo)")
        st.caption(
            "Defaults are the frozen validation thresholds (max validation F1). "
            "Adjust sliders only for exploratory sensitivity analysis on an uploaded trajectory."
        )

        gru_t = st.slider(
            "GRU5 threshold",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="threshold_gru5",
        )
        lstm_t = st.slider(
            "LSTM4 threshold",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="threshold_lstm4",
        )
        tr_t = st.slider(
            "TR1 threshold",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="threshold_tr1",
        )

        st.button(
            "Reset to frozen thresholds",
            on_click=_reset_thresholds,
            width="stretch",
        )

        thresholds = {"GRU5": gru_t, "LSTM4": lstm_t, "TR1": tr_t}
        if thresholds_are_frozen(thresholds):
            st.caption("Active mode: `Frozen validation thresholds`")
        else:
            st.caption(
                "Active mode: `Exploratory custom thresholds` (not frozen evaluation settings; "
                f"frozen defaults: {GRU_THRESHOLD:.2f} / {LSTM_THRESHOLD:.2f} / {TRANSFORMER_THRESHOLD:.2f})"
            )

    return thresholds


def render_live_inference_tab(thresholds):
    """Render the single-patient .psv causal inference workflow."""
    st.markdown(
        """
Upload a **single PhysioNet/CinC Sepsis Challenge `.psv` patient file** to inspect
hour-by-hour causal risk trajectories from the three `F0` models (`GRU5`, `LSTM4`, `TR1`)
combined with an **OR decision rule**.
"""
    )

    missing_ckpts = get_missing_checkpoints()
    if missing_ckpts:
        missing_lines = "\n".join(f"- `{name}`: `{path}`" for name, path in missing_ckpts)
        st.info(
            "Local PyTorch model checkpoints are not present in this clone "
            "(checkpoints are excluded via `.gitignore`).\n\n"
            "Missing files:\n"
            f"{missing_lines}\n\n"
            "You can still explore all recorded validation and test metrics in the "
            "**Evaluation Overview** tab, or place the trained `.pt` files under `checkpoints/` "
            "to enable live `.psv` inference."
        )
        return

    uploaded_file = st.file_uploader("Upload a patient PSV file", type=["psv"])
    if uploaded_file is None:
        st.session_state.pop("inference_cache", None)
        st.info("Upload a `.psv` file to run strictly causal trajectory inference.")
        return

    file_bytes = uploaded_file.getvalue()
    try:
        raw_df = pd.read_csv(uploaded_file, sep="|")
    except Exception as e:
        st.error(f"Could not read PSV file:\n\n{e}")
        return

    if len(raw_df) == 0:
        st.error("Uploaded PSV contains no rows.")
        return

    st.success(f"Loaded patient trajectory with **{len(raw_df)} hourly rows**.")
    with st.expander("View uploaded patient data"):
        st.dataframe(raw_df, width="stretch")

    try:
        validate_sequence_length(len(raw_df))
    except ValueError as e:
        st.error(str(e))
        return

    try:
        training_medians = load_training_medians()
    except Exception as e:
        st.error("Failed to load training medians.")
        st.exception(e)
        return

    try:
        X = preprocess_patient(raw_df, training_medians)
    except Exception as e:
        st.error("Preprocessing failed.")
        st.exception(e)
        return

    if X.shape[1] != INPUT_SIZE:
        st.error(
            f"Unexpected model input dimension.\n\nExpected: {INPUT_SIZE}\nReceived: {X.shape[1]}"
        )
        return

    try:
        with st.spinner("Loading trained models..."):
            models = load_models()
    except Exception as e:
        st.error("Model loading failed.")
        st.exception(e)
        return

    file_key = compute_file_fingerprint(file_bytes)
    cache = st.session_state.get("inference_cache")

    run_prediction = st.button(
        "🚀 Run Causal Sepsis Prediction",
        type="primary",
        width="stretch",
    )

    if run_prediction:
        try:
            probabilities = run_causal_inference(X, models)
            st.session_state["inference_cache"] = {
                "file_key": file_key,
                "probabilities": probabilities,
            }
            cache = st.session_state["inference_cache"]
        except Exception as e:
            st.error("Inference failed.")
            st.exception(e)
            return

    if not cache or cache.get("file_key") != file_key:
        st.info("Click **Run Causal Sepsis Prediction** to process the patient trajectory.")
        return

    probabilities = cache["probabilities"]
    decisions = calculate_or_decision(probabilities, thresholds)
    first_alert = get_first_alert(decisions)
    is_frozen = thresholds_are_frozen(thresholds)

    # Final alert status
    st.divider()
    if is_frozen:
        st.caption(
            "Using **frozen validation thresholds** "
            f"(GRU5: {GRU_THRESHOLD:.2f}, LSTM4: {LSTM_THRESHOLD:.2f}, TR1: {TRANSFORMER_THRESHOLD:.2f})."
        )
    else:
        st.info(
            "**Exploratory threshold mode active** — alerts below reflect user-adjusted settings "
            f"(GRU5: {thresholds['GRU5']:.2f}, LSTM4: {thresholds['LSTM4']:.2f}, TR1: {thresholds['TR1']:.2f}), "
            f"not the original frozen validation thresholds ({GRU_THRESHOLD:.2f} / {LSTM_THRESHOLD:.2f} / {TRANSFORMER_THRESHOLD:.2f})."
        )

    if first_alert is not None:
        st.error(f"🚨 SEPSIS ALERT — first alert at hour **{first_alert + 1}**")
        st.write(
            "At least one model crossed its "
            + ("frozen validation threshold." if is_frozen else "exploratory alert threshold.")
        )
    else:
        st.success("✅ NO ALERT during the observed trajectory.")
        st.write(
            "None of the three models crossed its "
            + ("frozen validation threshold." if is_frozen else "exploratory alert threshold.")
        )

    # Model status cards
    st.subheader("Model Status (Latest Hour & Trajectory Peak)")
    latest_index = len(raw_df) - 1
    cols = st.columns(3)
    for col, model_name in zip(cols, ("GRU5", "LSTM4", "TR1")):
        with col:
            latest_prob = float(probabilities[model_name][latest_index])
            peak_prob = float(np.max(probabilities[model_name]))
            thresh = float(thresholds[model_name])
            delta_vs_thresh = latest_prob - thresh
            st.metric(
                label=f"{model_name} latest probability",
                value=f"{latest_prob:.3f}",
                delta=f"{delta_vs_thresh:+.3f} vs {thresh:.2f}",
                delta_color="inverse",
            )
            st.caption(f"Trajectory peak: `{peak_prob:.3f}`")
            if latest_prob >= thresh:
                st.error(f"POSITIVE (≥ {thresh:.2f})")
            else:
                st.success(f"NEGATIVE (< {thresh:.2f})")

    # Interactive Altair chart
    st.divider()
    st.subheader("Interactive Causal Probability Trajectories")
    st.caption("Hover over points for per-hour values; scroll or drag to zoom and pan.")
    chart = build_trajectory_chart(probabilities, thresholds, first_alert)
    st.altair_chart(chart, width="stretch")

    # Alert details
    st.divider()
    st.subheader("Alert Details")
    if first_alert is not None:
        alerting_models = [
            name for name in ("GRU5", "LSTM4", "TR1") if decisions[name][first_alert]
        ]
        total_or_hours = int(np.sum(decisions["OR"]))
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("First alert hour", first_alert + 1)
        with c2:
            st.metric("Total OR alert hours", f"{total_or_hours} / {len(raw_df)}")
        with c3:
            st.write("**Models alerting at first alert:**")
            for model_name in alerting_models:
                st.write(f"- {model_name}")
    else:
        st.info("No model crossed its active threshold.")

    # Hour-by-hour decisions table
    st.divider()
    st.subheader("Hour-by-Hour Decisions")
    hours = np.arange(1, len(raw_df) + 1)
    decision_df = pd.DataFrame(
        {
            "Hour": hours,
            "GRU5 Probability": np.round(probabilities["GRU5"], 4),
            "LSTM4 Probability": np.round(probabilities["LSTM4"], 4),
            "TR1 Probability": np.round(probabilities["TR1"], 4),
            "GRU5 Positive": decisions["GRU5"],
            "LSTM4 Positive": decisions["LSTM4"],
            "TR1 Positive": decisions["TR1"],
            "OR Alert": decisions["OR"],
        }
    )
    st.dataframe(decision_df, width="stretch", hide_index=True)

    # Active threshold table
    st.divider()
    st.subheader("Active Model Thresholds")
    threshold_df = pd.DataFrame(
        {
            "Model": ["GRU5", "LSTM4", "TR1"],
            "Frozen Threshold": [GRU_THRESHOLD, LSTM_THRESHOLD, TRANSFORMER_THRESHOLD],
            "Active Threshold": [thresholds["GRU5"], thresholds["LSTM4"], thresholds["TR1"]],
            "Latest Probability": [
                float(probabilities["GRU5"][-1]),
                float(probabilities["LSTM4"][-1]),
                float(probabilities["TR1"][-1]),
            ],
            "Latest Decision": [
                "POSITIVE" if probabilities[m][-1] >= thresholds[m] else "NEGATIVE"
                for m in ("GRU5", "LSTM4", "TR1")
            ],
        }
    )
    st.dataframe(threshold_df, width="stretch", hide_index=True)

    with st.expander("Technical details"):
        st.markdown(
            f"""
### F0 Representation
- 40 original PhysioNet variables + 40 missingness indicators = **80 features**

### Preprocessing
1. `-1` → missing
2. Missingness indicators generated before imputation
3. Within-patient causal forward fill
4. Remaining missing values filled using training-set medians

### Architectures
- **GRU5**: 2 layers, hidden size 256, dropout 0.2
- **LSTM4**: 2 layers, hidden size 128, dropout 0.2
- **TR1**: d_model 64, 4 attention heads, 2 layers, FFN dim 128, dropout 0.1, max_len 512, strict causal mask

### Decision Rule
`GRU5 ≥ {thresholds['GRU5']:.2f}` **OR** `LSTM4 ≥ {thresholds['LSTM4']:.2f}` **OR** `TR1 ≥ {thresholds['TR1']:.2f}` → **SEPSIS ALERT**
"""
        )


def render_evaluation_overview_tab():
    """Render readable evaluation metric cards and saved Stage 4 / F0 benchmark summaries."""
    eval_data = load_final_evaluation_data()
    f0_df = load_f0_model_summaries()

    if not eval_data and f0_df.empty:
        st.warning(
            "No saved evaluation artifacts were found under "
            "`reports/final_evaluation/` or `results/model_result/`."
        )
        return

    # 1. Demo F0 Models
    st.subheader("Live Demo Models (`F0` Representation Winners)")
    st.caption(
        "Metrics recorded in `results/model_result/*_family/*_summary.json` for the three "
        "F0 architectures available in the Live Trajectory Inference tab."
    )
    if not f0_df.empty:
        cols = st.columns(len(f0_df))
        for col, (_, row) in zip(cols, f0_df.iterrows()):
            with col:
                st.markdown(f"**{row['Model']}**")
                st.metric("Test AUPRC", f"{row['Test AUPRC']:.5f}")
                st.caption(f"Val AUPRC: `{row['Val AUPRC']:.5f}`")
                st.metric("Test AUROC", f"{row['Test AUROC']:.4f}")
                st.caption(f"Frozen threshold: `{row['Frozen Threshold']:.2f}`")
                st.caption(
                    f"Test F1: `{row['Test F1']:.4f}` · "
                    f"Sens: `{row['Test Sensitivity']*100:.2f}%` · "
                    f"Spec: `{row['Test Specificity']*100:.2f}%`"
                )
        st.dataframe(f0_df, width="stretch", hide_index=True)

    # 2. Frozen Final Ensemble (Stage 4.0)
    final_metrics = eval_data.get("final_metrics")
    if final_metrics:
        st.divider()
        protocol = final_metrics.get("protocol", {})
        val_m = final_metrics.get("validation", {})
        test_t = final_metrics.get("test_timestep", {})
        test_p = final_metrics.get("test_patient", {})
        cal_m = final_metrics.get("calibration", {})

        st.subheader("Stage 4.0 Frozen Ensemble Evaluation")
        st.caption(
            f"Candidate: **{protocol.get('primary_candidate', 'TR1 F0+F1+F2+F3')}** · "
            f"Selection metric: `{protocol.get('selection_metric', 'validation AUPRC')}` · "
            f"Frozen validation threshold: `{protocol.get('frozen_threshold', 'N/A')}`"
        )

        # Test timestep cards
        st.markdown("#### Test Timestep Metrics")
        t_cols = st.columns(6)
        t_cols[0].metric("AUPRC", f"{test_t['AUPRC']:.5f}")
        t_cols[0].caption(f"Val: `{val_m['AUPRC']:.5f}`")
        t_cols[1].metric("AUROC", f"{test_t['AUROC']:.4f}")
        t_cols[1].caption(f"Val: `{val_m['AUROC']:.4f}`")
        t_cols[2].metric("F1", f"{test_t['F1']:.4f}")
        t_cols[3].metric("Sensitivity", f"{test_t['sensitivity'] * 100:.2f}%")
        t_cols[4].metric("Specificity", f"{test_t['specificity'] * 100:.2f}%")
        t_cols[5].metric("Precision", f"{test_t['precision'] * 100:.2f}%")

        # Test patient-level cards with 95% bootstrap CI if available
        st.markdown(
            f"#### Test Patient-Level Metrics "
            f"({test_p['n_patients']:,} patients · {test_p['positive_patients']:,} sepsis-positive · "
            f"{test_p['patient_prevalence']*100:.2f}% prevalence)"
        )
        ci_lookup = {}
        if "bootstrap_ci" in eval_data:
            ci_lookup = eval_data["bootstrap_ci"].set_index("metric").to_dict(orient="index")

        def _ci_caption(metric_key):
            if metric_key in ci_lookup:
                row = ci_lookup[metric_key]
                return f"95% CI: `[{row['ci95_lower']:.3f}, {row['ci95_upper']:.3f}]`"
            return None

        p_cols = st.columns(6)
        p_cols[0].metric("Patient AUROC", f"{test_p['AUROC_max_probability']:.4f}")
        if _ci_caption("patient_AUROC"):
            p_cols[0].caption(_ci_caption("patient_AUROC"))
        p_cols[1].metric("Patient AUPRC", f"{test_p['AUPRC_max_probability']:.4f}")
        if _ci_caption("patient_AUPRC"):
            p_cols[1].caption(_ci_caption("patient_AUPRC"))
        p_cols[2].metric("Sensitivity", f"{test_p['sensitivity'] * 100:.2f}%")
        if _ci_caption("patient_sensitivity"):
            p_cols[2].caption(_ci_caption("patient_sensitivity"))
        p_cols[3].metric("Specificity", f"{test_p['specificity'] * 100:.2f}%")
        if _ci_caption("patient_specificity"):
            p_cols[3].caption(_ci_caption("patient_specificity"))
        p_cols[4].metric("Precision", f"{test_p['precision'] * 100:.2f}%")
        p_cols[5].metric("F1", f"{test_p['F1']:.4f}")

    # 3. Component vs Ensemble comparison
    comp_df = eval_data.get("component_metrics")
    if comp_df is not None and not comp_df.empty:
        st.divider()
        st.subheader("TR1 Representation Components vs. Frozen Ensemble (Test Set)")
        comp_long = comp_df.melt(
            id_vars=["model"],
            value_vars=["AUPRC", "AUROC", "F1"],
            var_name="Metric",
            value_name="Score",
        )
        comp_chart = (
            alt.Chart(comp_long)
            .mark_bar()
            .encode(
                x=alt.X("model:N", title="Model", sort=None),
                y=alt.Y("Score:Q", title="Score"),
                color=alt.Color("Metric:N"),
                xOffset="Metric:N",
                tooltip=[
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip("Metric:N", title="Metric"),
                    alt.Tooltip("Score:Q", title="Score", format=".4f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(comp_chart, width="stretch")
        st.dataframe(comp_df, width="stretch", hide_index=True)

    # 4. Alert categories & Early-warning timing
    alert_df = eval_data.get("alert_categories")
    ew = eval_data.get("early_warning")
    if alert_df is not None or ew is not None:
        st.divider()
        left, right = st.columns([1.2, 1.0])
        if alert_df is not None and not alert_df.empty:
            with left:
                st.subheader("Patient-Level Alert Categories (n = 8,068)")
                alert_chart = (
                    alt.Chart(alert_df)
                    .mark_bar(color="#4c78a8")
                    .encode(
                        x=alt.X("category:N", title="Outcome Category", sort="-y"),
                        y=alt.Y("count:Q", title="Patients"),
                        tooltip=[
                            alt.Tooltip("category:N", title="Category"),
                            alt.Tooltip("count:Q", title="Patients", format=","),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(alert_chart, width="stretch")
        if ew is not None:
            with right:
                st.subheader("Label-Relative Early Warning (EARLY Patients)")
                st.caption(
                    "Measured relative to the first positive Challenge `SepsisLabel`, "
                    "not independently verified clinical onset."
                )
                ew_r1 = st.columns(3)
                ew_r1[0].metric("EARLY patients", f"{int(ew['n_early'])}")
                ew_r1[1].metric("Median lead", f"{ew['median_lead_hours']:.1f} h")
                ew_r1[2].metric("Mean lead", f"{ew['mean_lead_hours']:.2f} h")
                ew_r2 = st.columns(3)
                ew_r2[0].metric("P25–P75", f"{ew['p25_lead_hours']:.2f}–{ew['p75_lead_hours']:.2f} h")
                ew_r2[1].metric("Min lead", f"{ew['min_lead_hours']:.1f} h")
                ew_r2[2].metric("Max lead", f"{ew['max_lead_hours']:.1f} h")

    # 5. Confusion matrices & Calibration
    cal_df = eval_data.get("calibration_bins")
    t_cm = eval_data.get("timestep_cm")
    p_cm = eval_data.get("patient_cm")
    if cal_df is not None or t_cm is not None or p_cm is not None:
        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Calibration Reliability (Test Timesteps)")
            if final_metrics and "calibration" in final_metrics:
                cal_m = final_metrics["calibration"]
                m1, m2 = st.columns(2)
                m1.metric("Brier score", f"{cal_m['brier_score']:.4f}")
                m2.metric("ECE (10 equal-width bins)", f"{cal_m['ECE_10_equal_width_bins']:.4f}")
            if cal_df is not None and not cal_df.empty:
                diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
                cal_line = (
                    alt.Chart(cal_df)
                    .mark_line(point=True, color="#1f77b4")
                    .encode(
                        x=alt.X("mean_pred:Q", title="Mean Predicted Probability", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("fraction_positive:Q", title="Observed Positive Fraction", scale=alt.Scale(domain=[0, 1])),
                        tooltip=[
                            alt.Tooltip("mean_pred:Q", title="Mean Predicted", format=".3f"),
                            alt.Tooltip("fraction_positive:Q", title="Observed Positive", format=".4f"),
                            alt.Tooltip("count:Q", title="Timesteps", format=","),
                        ],
                    )
                )
                diag = alt.Chart(diag_df).mark_line(strokeDash=[5, 5], color="gray").encode(x="x:Q", y="y:Q")
                st.altair_chart((diag + cal_line).properties(height=280), width="stretch")

        with c_right:
            st.subheader("Test Confusion Matrices (Threshold = 0.764)")
            if t_cm is not None:
                st.caption("Timestep-level confusion matrix")
                st.dataframe(t_cm, width="stretch")
            if p_cm is not None:
                st.caption("Patient-level confusion matrix")
                st.dataframe(p_cm, width="stretch")

    # 6. Research caveats
    with st.expander("Stage 4 Evaluation Caveats & Scope"):
        st.markdown(
            """
1. **Academic research prototype:** Not clinically validated and not intended for diagnosis or treatment.
2. **Dataset scope:** Evaluated on a single public benchmark (PhysioNet/CinC Challenge 2019); no external clinical validation.
3. **Label-relative timing:** Early-warning lead times are measured against the Challenge `SepsisLabel`, not independently verified clinical onset.
4. **Protocol notes:** F1/F2/F3 feature-ablation models were screened at 5 epochs, whereas F0 family winners used the 15-epoch protocol.
"""
        )


def main():
    st.set_page_config(
        page_title="SepsisScope — Research Prototype",
        page_icon="🫀",
        layout="wide",
    )

    st.title("🫀 SepsisScope (X-FedSepsis)")
    st.subheader("Academic Research Prototype — Temporal Sepsis Prediction & Evaluation")
    st.warning(
        "**Academic research prototype only.** "
        "This system is not clinically validated and must not be used for clinical diagnosis "
        "or treatment decisions."
    )

    thresholds = render_sidebar()

    tab_live, tab_eval = st.tabs(["Live Trajectory Inference", "Evaluation Overview"])
    with tab_live:
        render_live_inference_tab(thresholds)
    with tab_eval:
        render_evaluation_overview_tab()

    st.divider()
    st.caption("SepsisScope (X-FedSepsis) — Academic Research Prototype | Not for clinical diagnosis")


if __name__ == "__main__":
    main()
