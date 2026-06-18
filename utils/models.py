"""
FinSent AI - Machine Learning & Deep Learning Models
=====================================================
Implements and wraps all prediction models:

  Baseline ML Models (scikit-learn):
    - Logistic Regression
    - Random Forest
    - XGBoost

  Deep Learning Models (TensorFlow/Keras):
    - LSTM  (Long Short-Term Memory)
    - GRU   (Gated Recurrent Unit)
    - CNN   (1D Convolutional for text)

  Evaluation:
    - accuracy, classification report, confusion matrix, ROC-AUC

Beginner Tip:
  ML models learn patterns from numbers (TF-IDF, sentiment scores).
  DL models like LSTM/GRU can learn from sequences of words in order,
  capturing context that bag-of-words models miss.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Tuple, Optional, List

# ── scikit-learn ───────────────────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve,
                              f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline

# ── XGBoost ───────────────────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[Warning] xgboost not installed. Run: pip install xgboost")

# ── TensorFlow / Keras ─────────────────────────────────────────────────────────
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (Dense, LSTM, GRU, Embedding, Dropout,
                                          Conv1D, GlobalMaxPooling1D,
                                          Bidirectional, BatchNormalization,
                                          Input, Concatenate)
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    tf.get_logger().setLevel("ERROR")
    TF_AVAILABLE = True
except ImportError:
    print("[Warning] TensorFlow not installed. DL models unavailable.")

# ── Model save directory ───────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(os.path.dirname(_HERE), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  BASELINE ML MODELS
# ══════════════════════════════════════════════════════════════════════════════

class BaselineModels:
    """
    Wrapper for classical ML classifiers.

    Usage:
        bm = BaselineModels()
        bm.train(X_train, y_train)
        metrics = bm.evaluate(X_test, y_test)
        pred = bm.predict(X_test)
    """

    def __init__(self):
        self.models: Dict = {}
        self.scalers: Dict = {}
        self._build_models()

    def _build_models(self):
        """Instantiate all baseline classifiers with sensible defaults."""

        # 1️⃣ Logistic Regression — fast, interpretable, good baseline
        self.models["Logistic Regression"] = LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", random_state=42
        )

        # 2️⃣ Random Forest — handles non-linearity, feature importance
        self.models["Random Forest"] = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )

        # 3️⃣ Gradient Boosting — strong performer, built-in sklearn
        self.models["Gradient Boosting"] = GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5,
            random_state=42
        )

        # 4️⃣ XGBoost — often best on tabular data
        if XGBOOST_AVAILABLE:
            self.models["XGBoost"] = XGBClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=6,
                use_label_encoder=False, eval_metric="logloss",
                random_state=42, n_jobs=-1
            )

        # StandardScaler per model
        for name in self.models:
            self.scalers[name] = StandardScaler()

    def train(self, X: np.ndarray, y: np.ndarray,
              model_name: Optional[str] = None) -> Dict:
        """
        Train one or all baseline models.

        Args:
            X: feature matrix (n_samples, n_features)
            y: binary labels (0=down, 1=up)
            model_name: if given, train only that model; else train all
        Returns:
            dict of cross-validation scores per model
        """
        cv_scores = {}
        names = [model_name] if model_name else list(self.models.keys())

        for name in names:
            if name not in self.models:
                continue
            model = self.models[name]
            scaler = self.scalers[name]
            X_scaled = scaler.fit_transform(X)

            # 5-fold cross-validation
            cv = cross_val_score(model, X_scaled, y, cv=5,
                                  scoring="accuracy", n_jobs=-1)
            cv_scores[name] = {
                "cv_mean": float(cv.mean()),
                "cv_std":  float(cv.std()),
            }
            # Full fit on all training data
            model.fit(X_scaled, y)
            print(f"[{name}] CV Accuracy: {cv.mean():.3f} ± {cv.std():.3f}")

        return cv_scores

    def predict(self, X: np.ndarray, model_name: str) -> np.ndarray:
        """Predict class labels for X using the specified model."""
        X_scaled = self.scalers[model_name].transform(X)
        return self.models[model_name].predict(X_scaled)

    def predict_proba(self, X: np.ndarray, model_name: str) -> np.ndarray:
        """Predict class probabilities for X using the specified model."""
        X_scaled = self.scalers[model_name].transform(X)
        return self.models[model_name].predict_proba(X_scaled)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 model_name: Optional[str] = None) -> Dict:
        """
        Evaluate one or all models. Returns a dict of metric dicts.

        Metrics: accuracy, precision, recall, f1, roc_auc,
                 confusion matrix, per-class report
        """
        results = {}
        names = [model_name] if model_name else list(self.models.keys())

        for name in names:
            if name not in self.models:
                continue
            y_pred  = self.predict(X_test, name)
            y_proba = self.predict_proba(X_test, name)[:, 1]

            cm     = confusion_matrix(y_test, y_pred)
            report = classification_report(y_test, y_pred,
                                           target_names=["down", "up"],
                                           output_dict=True)
            try:
                auc = roc_auc_score(y_test, y_proba)
                fpr, tpr, _ = roc_curve(y_test, y_proba)
            except Exception:
                auc = 0.5
                fpr, tpr = np.array([0, 1]), np.array([0, 1])

            results[name] = {
                "accuracy":  accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall":    recall_score(y_test, y_pred, zero_division=0),
                "f1":        f1_score(y_test, y_pred, zero_division=0),
                "roc_auc":   auc,
                "fpr":       fpr.tolist(),
                "tpr":       tpr.tolist(),
                "confusion_matrix": cm.tolist(),
                "report":    report,
            }
        return results

    def get_feature_importance(self, model_name: str,
                                feature_names: List[str]) -> pd.DataFrame:
        """
        Return feature importances for tree-based models.

        Args:
            model_name: 'Random Forest', 'XGBoost', 'Gradient Boosting'
            feature_names: list of feature column names
        Returns:
            DataFrame sorted by importance descending
        """
        model = self.models.get(model_name)
        if model is None or not hasattr(model, "feature_importances_"):
            return pd.DataFrame({"feature": feature_names,
                                  "importance": [0] * len(feature_names)})
        importances = model.feature_importances_
        return pd.DataFrame({
            "feature":    feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, model_name: str):
        """Persist model + scaler to disk with joblib."""
        safe_name = model_name.replace(" ", "_").lower()
        joblib.dump(self.models[model_name],
                    os.path.join(MODEL_DIR, f"{safe_name}.pkl"))
        joblib.dump(self.scalers[model_name],
                    os.path.join(MODEL_DIR, f"{safe_name}_scaler.pkl"))
        print(f"[Save] {model_name} saved to {MODEL_DIR}/")

    def load(self, model_name: str):
        """Load model + scaler from disk."""
        safe_name = model_name.replace(" ", "_").lower()
        self.models[model_name] = joblib.load(
            os.path.join(MODEL_DIR, f"{safe_name}.pkl"))
        self.scalers[model_name] = joblib.load(
            os.path.join(MODEL_DIR, f"{safe_name}_scaler.pkl"))
        print(f"[Load] {model_name} loaded from {MODEL_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════
#  DEEP LEARNING MODELS  (TensorFlow / Keras)
# ══════════════════════════════════════════════════════════════════════════════

class DeepLearningModels:
    """
    LSTM, GRU, and CNN text classification models built with Keras.

    Input:
      - Padded integer sequences (from preprocessing.texts_to_sequences)
    Output:
      - Binary classification: 1=up, 0=down

    Usage:
        dl = DeepLearningModels(vocab_size=5000, maxlen=50)
        dl.build("LSTM")
        history = dl.train(X_train_seq, y_train)
        metrics = dl.evaluate(X_test_seq, y_test)
    """

    def __init__(self, vocab_size: int = 5000, maxlen: int = 50,
                 embed_dim: int = 128):
        self.vocab_size  = vocab_size
        self.maxlen      = maxlen
        self.embed_dim   = embed_dim
        self.models: Dict = {}
        self.histories: Dict = {}

    def build_lstm(self, units: int = 128, dropout: float = 0.3) -> "tf.keras.Model":
        """
        Bidirectional LSTM for sequence classification.

        Architecture:
          Embedding → BiLSTM → Dropout → Dense(64) → Dense(1, sigmoid)
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        model = Sequential([
            Embedding(self.vocab_size, self.embed_dim,
                      input_length=self.maxlen, name="embedding"),
            Bidirectional(LSTM(units, return_sequences=True), name="bi_lstm_1"),
            Dropout(dropout),
            Bidirectional(LSTM(units // 2), name="bi_lstm_2"),
            Dropout(dropout),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dense(1, activation="sigmoid", name="output"),
        ], name="LSTM_Model")
        model.compile(optimizer=Adam(learning_rate=1e-3),
                      loss="binary_crossentropy",
                      metrics=["accuracy"])
        return model

    def build_gru(self, units: int = 128, dropout: float = 0.3) -> "tf.keras.Model":
        """
        Bidirectional GRU — typically trains faster than LSTM.

        Architecture:
          Embedding → BiGRU → Dropout → Dense(64) → Dense(1, sigmoid)
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        model = Sequential([
            Embedding(self.vocab_size, self.embed_dim,
                      input_length=self.maxlen, name="embedding"),
            Bidirectional(GRU(units, return_sequences=True), name="bi_gru_1"),
            Dropout(dropout),
            Bidirectional(GRU(units // 2), name="bi_gru_2"),
            Dropout(dropout),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dense(1, activation="sigmoid", name="output"),
        ], name="GRU_Model")
        model.compile(optimizer=Adam(learning_rate=1e-3),
                      loss="binary_crossentropy",
                      metrics=["accuracy"])
        return model

    def build_cnn(self, filters: int = 128, kernel_size: int = 3) -> "tf.keras.Model":
        """
        1D CNN for text — captures local n-gram patterns quickly.

        Architecture:
          Embedding → Conv1D → GlobalMaxPool → Dense(64) → Dense(1, sigmoid)
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        model = Sequential([
            Embedding(self.vocab_size, self.embed_dim,
                      input_length=self.maxlen, name="embedding"),
            Conv1D(filters, kernel_size, activation="relu", padding="same"),
            Conv1D(filters // 2, kernel_size, activation="relu"),
            GlobalMaxPooling1D(),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid", name="output"),
        ], name="CNN_Model")
        model.compile(optimizer=Adam(learning_rate=1e-3),
                      loss="binary_crossentropy",
                      metrics=["accuracy"])
        return model

    def build(self, model_type: str = "LSTM"):
        """Build and store a model by type: 'LSTM', 'GRU', 'CNN'."""
        builders = {"LSTM": self.build_lstm,
                    "GRU":  self.build_gru,
                    "CNN":  self.build_cnn}
        if model_type not in builders:
            raise ValueError(f"Unknown model type: {model_type}. Choose from {list(builders)}")
        self.models[model_type] = builders[model_type]()
        print(f"[{model_type}] Model built. Parameters: "
              f"{self.models[model_type].count_params():,}")
        return self.models[model_type]

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              model_type: str = "LSTM", epochs: int = 20,
              batch_size: int = 32, validation_split: float = 0.15) -> Dict:
        """
        Train a DL model with early stopping and learning-rate reduction.

        Args:
            X_train: integer-padded sequences (n, maxlen)
            y_train: binary labels
            model_type: 'LSTM', 'GRU', or 'CNN'
            epochs: maximum number of training epochs
            batch_size: mini-batch size
            validation_split: fraction for validation
        Returns:
            training history dict (loss, accuracy curves)
        """
        if model_type not in self.models:
            self.build(model_type)

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=4,
                          restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                               patience=2, verbose=0),
        ]
        history = self.models[model_type].fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
        )
        self.histories[model_type] = history.history
        return history.history

    def predict(self, X: np.ndarray, model_type: str) -> np.ndarray:
        """Predict class labels (0 or 1)."""
        proba = self.models[model_type].predict(X, verbose=0).flatten()
        return (proba >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray, model_type: str) -> np.ndarray:
        """Predict probabilities for class 1 (up)."""
        return self.models[model_type].predict(X, verbose=0).flatten()

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 model_type: str) -> Dict:
        """Evaluate a DL model and return full metrics dict."""
        y_pred  = self.predict(X_test, model_type)
        y_proba = self.predict_proba(X_test, model_type)
        cm      = confusion_matrix(y_test, y_pred)
        report  = classification_report(y_test, y_pred,
                                         target_names=["down", "up"],
                                         output_dict=True)
        try:
            auc = roc_auc_score(y_test, y_proba)
            fpr, tpr, _ = roc_curve(y_test, y_proba)
        except Exception:
            auc = 0.5
            fpr, tpr = np.array([0, 1]), np.array([0, 1])

        return {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "f1":        f1_score(y_test, y_pred, zero_division=0),
            "roc_auc":   auc,
            "fpr":       fpr.tolist(),
            "tpr":       tpr.tolist(),
            "confusion_matrix": cm.tolist(),
            "report":    report,
            "history":   self.histories.get(model_type, {}),
        }

    def save(self, model_type: str):
        """Save Keras model to disk in SavedModel format."""
        path = os.path.join(MODEL_DIR, f"{model_type.lower()}_model")
        self.models[model_type].save(path)
        print(f"[Save] {model_type} saved to {path}/")

    def load(self, model_type: str):
        """Load a Keras model from disk."""
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not installed.")
        path = os.path.join(MODEL_DIR, f"{model_type.lower()}_model")
        self.models[model_type] = tf.keras.models.load_model(path)
        print(f"[Load] {model_type} loaded from {path}/")


# ══════════════════════════════════════════════════════════════════════════════
#  QUICK PREDICTION (for Streamlit dashboard single headline)
# ══════════════════════════════════════════════════════════════════════════════

def quick_predict_from_sentiment(sentiment_score: float,
                                  confidence: float,
                                  volatility: float = 0.0,
                                  return_pct: float = 0.0) -> Dict:
    """
    Rule-enhanced heuristic prediction when no trained model is available.

    Uses sentiment score + confidence to make a quick direction estimate.
    This is used in the Streamlit dashboard for live headline analysis.

    Args:
        sentiment_score: -1 to +1 (ensemble score)
        confidence: 0 to 1 (model agreement)
        volatility: daily price range %
        return_pct: historical return %
    Returns:
        dict with 'direction', 'probability_up', 'probability_down', 'confidence_pct'
    """
    # Base probability from sentiment
    # Map sentiment_score from [-1, 1] to [0.05, 0.95]
    base_prob_up = (sentiment_score + 1) / 2
    base_prob_up = float(np.clip(base_prob_up, 0.05, 0.95))

    # Adjust by confidence (higher confidence → more extreme prediction)
    adjusted = 0.5 + (base_prob_up - 0.5) * confidence
    adjusted = float(np.clip(adjusted, 0.05, 0.95))

    direction = "📈 UP" if adjusted > 0.5 else "📉 DOWN"
    prob_up   = adjusted
    prob_down = 1.0 - adjusted

    return {
        "direction":       direction,
        "probability_up":  round(prob_up  * 100, 1),
        "probability_down": round(prob_down * 100, 1),
        "confidence_pct":  round(confidence * 100, 1),
        "raw_confidence":  confidence,
    }
