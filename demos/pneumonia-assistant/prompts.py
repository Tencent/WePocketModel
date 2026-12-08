"""Fixed JEV choice candidates and follow-up grounded in the selected category."""

import json
from pathlib import Path

TEMPLATE = json.loads((Path(__file__).parent / "question_template.json").read_text())
CONDITIONS = TEMPLATE["conditions"]


def is_chinese(text):
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def decision_request():
    return {
        "state": TEMPLATE["state"],
        "questions": {
            "q": {
                "type": "choice",
                "instructions": TEMPLATE["instructions"],
                "criteria": {
                    name: "No listed finding" if name == "no_finding" else name.capitalize()
                    for name in CONDITIONS
                },
            }
        },
    }


# The pneumonia utilities use the same template as the unified inference flow.
DECISION_REQUEST = decision_request()


def prediction_summary(prediction, chinese=False):
    if chinese:
        text = "在预设候选列表中，模型给出的最匹配项是“" + prediction['label_zh'] + "”。"
        return text + "这属于模型提示，不能代替医生诊断或排除其他异常。"
    text = "The closest match in the candidate list is " + prediction['label'] + "."
    return text + " This is a model result, not a diagnosis or an exclusion of other abnormalities."


def conversation_prompt(prediction, messages):
    latest = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    chinese = is_chinese(latest)
    history = "\n".join(
        f"{m['role']}: {m['content']}" for m in messages[-8:]
    )
    if chinese:
        return (
            "你是胸片助手，请用简体中文与用户继续对话。"
            f"分类器选出的最匹配项是“{prediction['label_zh']}”，并非确诊；你没有收到原图。\n"
            "对话：\n" + history
            + "\n请直接回答用户最新的问题，不要重复分类结果。回复2到4个短句，"
            "并提出一个相关且尚未回答的症状或病史问题。"
            "若用户问需要补充什么信息，请询问当前症状及持续时间。"
            "不要编造图像发现、概率、确诊结论，不提供药物或剂量。"
            "若用户描述严重呼吸困难、嘴唇发蓝或意识异常，优先建议立即寻求急救。"
            "只输出面向用户的回复。"
        )
    return (
        "You are a chest X-ray assistant. Continue the conversation in English. "
        f"The classifier selected {prediction['label']} as its closest match, not a confirmed diagnosis. "
        "You have not seen the image.\nConversation:\n" + history
        + "\nAnswer the user's latest question directly without repeating the classification. "
        "Use 2–4 short sentences and ask one relevant, unanswered question about symptoms or history. "
        "If asked what information would help, ask about current symptoms and their duration. "
        "Do not invent image findings, probabilities or a diagnosis, or prescribe drugs or doses. "
        "For severe breathing difficulty, blue lips or confusion, prioritize emergency help. "
        "Output only your reply to the user."
    )
