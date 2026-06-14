from __future__ import annotations

import os
import time

import requests
import streamlit as st


DEFAULT_ENDPOINT = "http://localhost:8082/serve/sentiment-classifier/1"


def predict(endpoint_url: str, text: str) -> tuple[dict, float]:
    start = time.perf_counter()
    response = requests.post(endpoint_url, json={"text": text}, timeout=10)
    latency_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    return response.json(), latency_ms


st.set_page_config(page_title="Sentiment Classifier", page_icon=None, layout="centered")
st.title("Sentiment Classifier")

endpoint_url = st.text_input(
    "Endpoint URL",
    value=os.getenv("SENTIMENT_ENDPOINT_URL", DEFAULT_ENDPOINT),
)
text = st.text_area(
    "Text",
    value="The interface is clean and the app responds quickly.",
    height=160,
)

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Enter text before prediction.")
    else:
        try:
            payload, latency_ms = predict(endpoint_url, text)
        except requests.exceptions.RequestException as exc:
            st.error(f"Endpoint is unavailable: {exc}")
        except ValueError as exc:
            st.error(f"Invalid response from endpoint: {exc}")
        else:
            label = payload.get("label")
            if label is None and "y" in payload:
                y = payload["y"]
                label = y[0] if isinstance(y, list) and y else y
            st.metric("Label", str(label))
            st.metric("Latency", f"{latency_ms:.1f} ms")
            st.json(payload)

