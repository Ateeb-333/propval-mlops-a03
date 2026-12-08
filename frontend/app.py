import os

import httpx
import streamlit as st

URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULTS = dict(MedInc=8.3252, HouseAge=41.0, AveRooms=6.9841,
                AveBedrms=1.0238, Population=322.0, AveOccup=2.5556,
                Latitude=37.88, Longitude=-122.23)


def request(method, path, **options):
    try:
        response = httpx.request(method, URL + path, timeout=70, **options)
        if response.is_error:
            detail = response.json().get("detail", response.reason_phrase)
            if isinstance(detail, list):
                detail = "; ".join(f"{error['loc'][-1]}: {error['msg']}" for error in detail)
            st.error(f"HTTP {response.status_code} · {detail}")
            return None
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        st.error(f"FastAPI request failed · {exc}")
        return None


st.set_page_config(page_title="PropVal Analytics", layout="wide")
st.title("PropVal Analytics")
form, stats = st.columns([3, 2], gap="large")
with form:
    st.subheader("Property valuation")
    with st.form("property"):
        left, right = st.columns(2)
        record = {
            name: (left if i < 4 else right).number_input(name, value=value, format="%.4f")
            for i, (name, value) in enumerate(DEFAULTS.items())
        }
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        result = request("POST", "/predict", json=record)
        if result:
            st.success(f"Estimated median value ${result['predicted_median_value'] * 100_000:,.0f}")
            st.caption(f"Model v{result['model_version']} · {result['latency_ms']:.3f} ms")
with stats:
    st.subheader("Model & batch stats")
    if st.button("Reload Champion Model"):
        result = request("POST", "/model/reload")
        if result:
            st.success(f"Reloaded v{result['previous_model_version']} → v{result['new_model_version']}")
    st.button("Refresh stats")
    model = request("GET", "/model/info")
    live = request("GET", "/stats")
    if model:
        st.write(f"**v{model['model_version']}** · {model['model_family']}")
        st.caption(f"Holdout R² {model['r2']:.4f} · RMSE {model['rmse']:.4f} · MAE {model['mae']:.4f}")
    if live:
        st.metric("Predictions since startup", live["total_predictions_served"])
        st.caption(f"Mean API latency {live['mean_response_latency_ms']:.3f} ms")
        batch = live["batch_stats"]
        if batch:
            st.write(f"**Latest batch** · {batch['record_count']:,} records · v{batch['model_version']}")
            st.caption(f"Mean {batch['mean_prediction']:.4f} · Range {batch['min_prediction']:.4f} to {batch['max_prediction']:.4f} · {batch['extreme_prediction_count']} extremes")
            st.caption(batch["generated_at"])
        else:
            st.info("Batch scoring summary pending.")
