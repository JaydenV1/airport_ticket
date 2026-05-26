"""
独立 LLM 评判模块。
提供通用的 LLM 调用 + JSON 解析能力，以及意图评判专用封装。
可独立 import 复用，不依赖 Flask 或具体业务逻辑。
"""

import json


def llm_evaluate(client, model, system_prompt, user_content):
    """
    通用 LLM 评判函数。
    以 system_prompt 为系统提示，user_content 为用户输入，要求 LLM 以 JSON 输出。
    返回解析后的 dict；解析失败返回 {"error": raw_text}。
    """
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        result_text = completion.choices[0].message.content.strip()

        # 清理 markdown 代码块包裹
        if result_text.startswith("```"):
            result_text = result_text.split("\n", 1)[1]
        if result_text.endswith("```"):
            result_text = result_text[:-3].strip()

        return json.loads(result_text)

    except json.JSONDecodeError:
        return {"error": result_text}
    except Exception as e:
        return {"error": f"LLM调用失败: {e}"}


def evaluate_intent(client, model, intent_prompt, user_input, api_reason):
    """
    意图评判专用函数。

    步骤：
    1. 让 LLM 根据 C列用户输入判断意图类别 + 写出判断依据（→ H列）
    2. 让 LLM 比对自己的判断依据与 G列 API返回的意图原因是否逻辑一致（→ I列）

    参数:
        client: OpenAI 兼容客户端
        model: 模型名称
        intent_prompt: 意图分类 prompt 内容（调用方负责加载文件）
        user_input: C列用户输入
        api_reason: G列 API 返回的意图原因

    返回: dict
        {
            "intent": "意图标识名称",
            "reason": "判断依据（50字以内）",
            "conclusion": "通过/不通过",
            "compare_reason": "比对理由"
        }
    """
    user_content = (
        f"请根据以下意图分类规则，判断用户的输入属于哪个意图类别。\n\n"
        f"【用户输入】\n{user_input}\n\n"
        f"请先判断意图类别并给出判断依据，然后与下方API返回的意图原因进行比对，"
        f"判断两者逻辑是否一致。\n\n"
        f"【API返回的意图原因(G列)】\n{api_reason}\n\n"
        f"请严格按以下JSON格式输出，不要输出其他内容：\n"
        f'{{"intent": "意图标识名称", "reason": "你的判断依据（50字以内）", '
        f'"conclusion": "通过/不通过", "compare_reason": "比对理由"}}\n'
        f'其中 conclusion 判断规则：你判断的意图与API返回的意图原因逻辑一致则为【通过】，否则为【不通过】。'
    )

    return llm_evaluate(client, model, intent_prompt, user_content)
