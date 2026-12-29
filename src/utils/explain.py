import numpy as np
import pandas as pd
import shap


def compute_shap_summary(model, X_sample: pd.DataFrame, max_rows: int = 100) -> pd.DataFrame:
    sample = X_sample.tail(max_rows).copy()
    explainer = shap.Explainer(model.predict, sample)
    shap_values = explainer(sample)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    return (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )