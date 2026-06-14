from __future__ import annotations

from typing import Any

import numpy as np


class Preprocess:
    def __init__(self) -> None:
        pass

    def preprocess(
        self,
        body: dict,
        state: dict,
        collect_custom_statistics_fn=None,
    ) -> list[str]:
        text = body.get("text")
        if text is None:
            raise ValueError("Request body must contain a 'text' field.")
        return [str(text)]

    def postprocess(
        self,
        data: Any,
        state: dict,
        collect_custom_statistics_fn=None,
    ) -> dict:
        if isinstance(data, np.ndarray):
            labels = data.tolist()
        elif isinstance(data, list):
            labels = data
        else:
            labels = [data]

        label = labels[0] if labels else None
        return {"label": label, "raw": labels}

