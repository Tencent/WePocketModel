"""Image → one JEV choice result, followed by base-model conversation."""

import time

from prompts import CONDITIONS, conversation_prompt, decision_request, is_chinese, prediction_summary


class Assistant:
    def __init__(self, model, lora=None):
        from mlx_backend import MLXBackend

        self.backend = MLXBackend(model, lora)

    def classify(self, image, use_lora=False):
        started = time.monotonic()
        request = decision_request()
        result = self.backend.decide(request, image, use_lora=use_lora)
        probabilities = result["answers"]["q"]["probabilities"]
        results = sorted([
            {"condition": name, "label": request["questions"]["q"]["criteria"][name],
             "name_zh": CONDITIONS[name], "probability": float(probability)}
            for name, probability in probabilities.items()
        ], key=lambda row: row["probability"], reverse=True)
        selected = results[0]
        return {
            "decision_type": "choice", "condition": selected["condition"],
            "label": selected["label"], "label_zh": selected["name_zh"],
            "results": results, "use_lora": bool(use_lora),
            "seconds": time.monotonic() - started,
        }

    def reply(self, prediction, messages):
        latest = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        explain_result = any(word in latest.lower() for word in (
            "result", "answer", "mean", "explain", "finding", "结果", "回答", "意思", "解释",
        ))
        if explain_result:
            return {"text": prediction_summary(prediction, is_chinese(latest)), "source": "summary"}
        result = self.backend.generate(
            [{"type": "text", "text": conversation_prompt(prediction, messages)}],
            max_new_tokens=240,
        )
        answer = result["text"].strip()
        if not answer:
            raise RuntimeError("WePM returned an empty reply. Please try again.")
        return {"text": answer, "source": "generation"}
