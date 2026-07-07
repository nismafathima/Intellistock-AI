# utils/signal_engine.py
# Ensemble ML trading signal engine
# Pipeline: PCA -> LDA -> XGBoost + Random Forest + LogReg ensemble -> SHAP explainability

import logging
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import shap
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def prepare_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract features and target from engineered dataframe."""
    exclude = ["date", "target"]
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols].values
    y = df["target"].values
    return X, y, feature_cols


def apply_pca_lda(X_train, X_test, y_train, n_pca=15):
    """
    Dimensionality reduction pipeline:
    Step 1: StandardScaler → normalize features
    Step 2: PCA → reduce to n_pca components (captures variance)
    Step 3: LDA → maximize class separability (supervised reduction)
    """
    # Step 1: Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Step 2: PCA
    n_pca = min(n_pca, X_train_scaled.shape[1], X_train_scaled.shape[0] - 1)
    pca = PCA(n_components=n_pca, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Step 3: LDA (max components = n_classes - 1 = 1 for binary)
    lda = LDA(n_components=1)
    X_train_lda = lda.fit_transform(X_train_pca, y_train)
    X_test_lda = lda.transform(X_test_pca)

    return (X_train_scaled, X_test_scaled,
            X_train_pca, X_test_pca,
            X_train_lda, X_test_lda,
            scaler, pca, lda,
            pca.explained_variance_ratio_)


def train_ensemble(X_train, y_train):
    """
    Train ensemble of 3 models:
    - XGBoost: gradient boosting, handles non-linear patterns
    - Random Forest: bagging, robust to noise
    - Logistic Regression: linear baseline
    Voting: soft voting averages class probabilities
    """
    xgb = XGBClassifier(
        n_estimators=100, max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss", random_state=42
    )
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=6,
        random_state=42, n_jobs=-1
    )
    lr = LogisticRegression(max_iter=1000, random_state=42)

    ensemble = VotingClassifier(
        estimators=[("xgb", xgb), ("rf", rf), ("lr", lr)],
        voting="soft"
    )
    ensemble.fit(X_train, y_train)
    return ensemble, xgb, rf, lr


def get_shap_values(xgb_model, X_train_scaled: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
    """
    Compute SHAP values for XGBoost model.
    Returns feature importance dict sorted by mean absolute SHAP value.
    Fails soft (returns {}) if SHAP is unable to explain the model so the
    rest of the signal pipeline can still complete.
    """
    try:
        explainer = shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(X_train_scaled[:100])

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        mean_shap = np.abs(shap_vals).mean(axis=0)
        # Match to available features (scaled has same count as original)
        n = min(len(feature_names), len(mean_shap))
        importance = dict(zip(feature_names[:n], mean_shap[:n]))
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10])
    except Exception as exc:
        logger.warning("SHAP explainability failed, continuing without it: %s", exc)
        return {}


def generate_signal(ensemble, scaler, pca, lda, latest_features: np.ndarray) -> dict:
    """
    Generate buy/sell/hold signal for the latest data point.
    """
    scaled = scaler.transform(latest_features)
    pca_out = pca.transform(scaled)
    lda_out = lda.transform(pca_out)

    proba = ensemble.predict_proba(scaled)[0]
    pred = ensemble.predict(scaled)[0]

    buy_prob = float(proba[1])
    sell_prob = float(proba[0])

    if buy_prob >= 0.60:
        signal = "BUY 📈"
        color = "green"
    elif sell_prob >= 0.60:
        signal = "SELL 📉"
        color = "red"
    else:
        signal = "HOLD ⏸️"
        color = "orange"

    return {
        "signal": signal,
        "signal_color": color,
        "buy_probability": buy_prob,
        "sell_probability": sell_prob,
        "confidence": max(buy_prob, sell_prob)
    }


def run_signal_pipeline(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Full pipeline: features -> PCA/LDA -> ensemble -> signal -> SHAP

    Raises:
        ValueError: if there isn't enough history to build a train/test split.
    """
    if df is None or len(df) < 30:
        raise ValueError(
            "Not enough historical data to train the signal engine "
            "(need at least 30 rows after feature engineering)."
        )

    X, y, feature_cols = prepare_features(df)
    logger.info("Training signal engine on %d rows, %d features", len(X), len(feature_cols))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    (X_train_scaled, X_test_scaled,
     X_train_pca, X_test_pca,
     X_train_lda, X_test_lda,
     scaler, pca, lda, explained_var) = apply_pca_lda(X_train, X_test, y_train)

    ensemble, xgb_model, rf_model, lr_model = train_ensemble(X_train_scaled, y_train)

    # Evaluate
    y_pred = ensemble.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    # Individual model accuracy
    xgb_model.fit(X_train_scaled, y_train)
    rf_model.fit(X_train_scaled, y_train)
    lr_model.fit(X_train_scaled, y_train)

    xgb_acc = accuracy_score(y_test, xgb_model.predict(X_test_scaled))
    rf_acc  = accuracy_score(y_test, rf_model.predict(X_test_scaled))
    lr_acc  = accuracy_score(y_test, lr_model.predict(X_test_scaled))

    # SHAP
    shap_importance = get_shap_values(xgb_model, X_train_scaled, feature_cols)

    # Signal on latest data point
    latest = X[-1:].reshape(1, -1)
    signal = generate_signal(ensemble, scaler, pca, lda, latest)

    return {
        "signal": signal,
        "accuracy": accuracy,
        "model_accuracies": {"XGBoost": xgb_acc, "Random Forest": rf_acc, "Logistic Regression": lr_acc},
        "shap_importance": shap_importance,
        "explained_variance": explained_var,
        "pca_components": len(explained_var),
        "feature_cols": feature_cols,
        "X_train_pca": X_train_pca,
        "y_train": y_train,
        "scaler": scaler,
        "pca": pca,
        "lda": lda,
        "ensemble": ensemble,
    }
