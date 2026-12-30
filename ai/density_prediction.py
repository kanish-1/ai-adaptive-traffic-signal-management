from typing import Any
import numpy as np
from sklearn.linear_model import LinearRegression

from database.db_init import classify_density


class DensityPredictor:
    """
    Baseline traffic density predictor combining:
    - Exponentially Weighted Moving Average (EWMA)
    - Ordinary Least Squares Linear Trend (scikit-learn LinearRegression)

    Computes a confidence score ONLY when sufficient historical points (>= 6)
    are available to measure residual fit; otherwise returns confidence_score=None.
    """

    MODEL_NAME = "linear_ewma_baseline"
    MIN_POINTS_FOR_CONFIDENCE = 6

    def predict(
        self,
        historical_counts: list[float],
        horizon_minutes: int = 15,
    ) -> dict[str, Any]:
        counts = [float(max(0.0, c)) for c in historical_counts]
        n = len(counts)

        if n == 0:
            return {
                "predicted_count": 0.0,
                "predicted_density": "Low",
                "model_name": self.MODEL_NAME,
                "confidence_score": None,
                "confidence_method": "no_history",
                "horizon_minutes": horizon_minutes,
                "sample_size": 0,
            }

        if n == 1:
            pred = counts[0]
            return {
                "predicted_count": round(pred, 1),
                "predicted_density": classify_density(pred),
                "model_name": "naive_last_value",
                "confidence_score": None,
                "confidence_method": "insufficient_history",
                "horizon_minutes": horizon_minutes,
                "sample_size": 1,
            }

        # EWMA with alpha emphasizing recent traffic observations
        alpha = 0.45
        ewma = counts[0]
        for val in counts[1:]:
            ewma = alpha * val + (1.0 - alpha) * ewma

        # Linear regression trend across the recent window
        window = counts[-min(n, 24):]
        X = np.arange(len(window), dtype=float).reshape(-1, 1)
        y = np.array(window, dtype=float)
        model = LinearRegression()
        model.fit(X, y)

        # Step forward proportionally to horizon (baseline interval = 15 min)
        steps_ahead = max(1.0, horizon_minutes / 15.0)
        trend_pred = float(model.predict(np.array([[len(window) - 1 + steps_ahead]]))[0])

        # Blend EWMA (60%) and linear trend (40%) to avoid wild extrapolations
        blended = 0.60 * ewma + 0.40 * trend_pred
        upper_bound = max(y) * 1.35 + 6.0
        predicted_count = float(max(0.0, min(upper_bound, blended)))

        confidence_score = None
        confidence_method = "insufficient_history"

        if len(window) >= self.MIN_POINTS_FOR_CONFIDENCE:
            fitted = model.predict(X)
            mae = float(np.mean(np.abs(y - fitted)))
            scale = max(10.0, float(np.mean(y)))
            normalized_err = mae / scale
            confidence_score = round(float(max(0.35, min(0.95, 1.0 - normalized_err))), 2)
            confidence_method = "historical_residual_fit"

        return {
            "predicted_count": round(predicted_count, 1),
            "predicted_density": classify_density(predicted_count),
            "model_name": self.MODEL_NAME,
            "confidence_score": confidence_score,
            "confidence_method": confidence_method,
            "horizon_minutes": horizon_minutes,
            "sample_size": len(window),
            "trend_slope": round(float(model.coef_[0]), 3),
        }
