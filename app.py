import json
import os
import stat
import time
import uuid

import openpyxl
import yaml
from flask import Flask, jsonify, render_template, request, send_file, Response
from openai import OpenAI
import requests as http_requests

from llm_evaluator import evaluate_intent


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 全局任务状态存储
tasks = {}

RECOGNITION_PROMPT = (
    "请识别这张机票图片中的以下4个字段：航班号、出发地、目的地、日期。"
    "严格按以下格式输出，每行一个字段，不要输出其他内容：\n"
    "航班号: xxx\n"
    "出发地: xxx\n"
    "目的地: xxx\n"
    "日期: xxx\n"
    "如果某个字段无法识别，填N/A。"
)


def load_llm_config(config_path="./config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["llm"]
    env_key = os.environ.get("LLM_API_KEY")
    if env_key:
        config["api_key"] = env_key
    return config


def load_prompt(prompt_path="./机场图片OCR识别prompt.txt"):
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def evaluate_with_llm(response_text, ground_truth, prompt_template, client, model):
    user_content = (
        f"请比对以下两条信息中的航班号是否一致：\n\n"
        f"【AI回复内容(G列)】\n{response_text}\n\n"
        f"【图片实际识别信息点(H列)】\n{ground_truth}\n\n"
        f"请严格按照prompt规则进行比对，并以如下JSON格式返回结果：\n"
        f'{{"conclusion": "通过/不通过", "reason": "判断理由"}}'
    )

    result_text = ""
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": prompt_template},
                {"role": "user", "content": user_content},
            ],
        )
        result_text = completion.choices[0].message.content.strip()
        if result_text.startswith("```"):
            result_text = result_text.split("\n", 1)[1]
        if result_text.endswith("```"):
            result_text = result_text[:-3].strip()
        result = json.loads(result_text)
        return result.get("conclusion", ""), result.get("reason", "")
    except json.JSONDecodeError:
        return "", result_text
    except Exception as e:
        return "评判异常", f"LLM调用失败: {e}"


def recognize_image(client, image_url, model="glm-4v-plus", retries=2):
    if not str(image_url).startswith(("http://", "https://")):
        return "识别失败: 非HTTP URL，web模式不支持本地文件路径"

    # 方式1: 直接传URL给视觉模型
    for attempt in range(retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": str(image_url)}},
                        {"type": "text", "text": RECOGNITION_PROMPT}
                    ]
                }],
            )
            return completion.choices[0].message.content.strip()
        except Exception as e:
            err_msg = str(e)
            print(f"  OCR URL模式异常 (尝试 {attempt+1}/{retries+1}): {err_msg}")
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
            else:
                # 方式2: 下载图片转base64再传
                print(f"  URL模式失败，尝试下载图片转base64...")
                try:
                    import base64
                    import requests as dl_req
                    dl_resp = dl_req.get(str(image_url), timeout=30, proxies={"http": None, "https": None})
                    dl_resp.raise_for_status()
                    img_b64 = base64.b64encode(dl_resp.content).decode("utf-8")
                    content_type = dl_resp.headers.get("Content-Type", "")
                    if not content_type.startswith("image/"):
                        ext = str(image_url).rsplit(".", 1)[-1].lower() if "." in str(image_url) else "jpg"
                        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
                        content_type = mime_map.get(ext, "image/jpeg")
                    data_url = f"data:{content_type};base64,{img_b64}"

                    completion = client.chat.completions.create(
                        model=model,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": RECOGNITION_PROMPT}
                            ]
                        }],
                    )
                    return completion.choices[0].message.content.strip()
                except Exception as e2:
                    return f"识别失败: URL模式({err_msg[:60]}), base64模式({str(e2)[:60]})"


def load_chatbot_config(config_path="./config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f).get("chatbot", {})
    return config


def call_chatbot_api(user_input, thread_id, config, proxies=None):
    payload = {
        "message": str(user_input),
        "thread_id": thread_id,
        "user_id": config.get("user_id", "auto_test"),
        "config": {
            "struc_properties_filter": config.get("struc_properties_filter", [])
        }
    }
    headers = {"Content-Type": "application/json"}
    api_url = config.get("api_url", "")

    final_output = ""
    final_bundle_list = "[]"
    final_reason = ""

    try:
        with http_requests.post(api_url, headers=headers, json=payload, stream=True, timeout=60, proxies=proxies) as response:
            if response.status_code != 200:
                err = f"HTTP {response.status_code} - {response.text[:100]}"
                return err, err, err

            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode("utf-8").strip()
                    if decoded_line.startswith("data:"):
                        data_str = decoded_line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            json_data = json.loads(data_str)
                            if json_data.get("type") == "message":
                                content_dict = json_data.get("content", {})
                                if isinstance(content_dict, dict):
                                    text_content = content_dict.get("content", "")
                                    if text_content:
                                        final_output = text_content
                            elif json_data.get("type") == "done":
                                done_data = json_data.get("data", {})
                                bundle_list = done_data.get("bundle_list", [])
                                final_bundle_list = json.dumps(bundle_list, ensure_ascii=False, indent=2)
                                meta_data = json_data.get("meta", {})
                                semantic_info = meta_data.get("semantic_info", {})
                                reason = semantic_info.get("reason", "")
                                if reason:
                                    final_reason = reason
                        except json.JSONDecodeError:
                            pass

        if not final_output:
            final_output = "Warning: 未解析到有效的 message"
        return final_output, final_bundle_list, final_reason

    except http_requests.exceptions.RequestException as e:
        err = f"请求失败: {e}"
        return err, err, err


def process_chatbot_task(task_id, input_path, settings):
    """Chatbot模块后台处理：Phase1 对话 → Phase2 意图评判"""
    chatbot_config = load_chatbot_config()
    enable_proxy = settings.get("enable_proxy", False)
    refresh_session = settings.get("refresh_session_id", False)
    proxies = None if enable_proxy else {"http": None, "https": None}

    tasks[task_id]["status"] = "processing"
    tasks[task_id]["rows"] = []
    tasks[task_id]["phase"] = "chatbot"

    try:
        wb = openpyxl.load_workbook(input_path)
        ws = wb.active

        total_rows = ws.max_row - 1
        if total_rows <= 0:
            tasks[task_id]["status"] = "error"
            tasks[task_id]["error"] = "Excel 文件没有数据行"
            return

        tasks[task_id]["total"] = total_rows
        output_filename = f"output_{task_id}.xlsx"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        # =============================================
        # Phase 1: Chatbot 对话
        # 结果暂存到 phase1_data，不推前端表格
        # =============================================
        ws.cell(row=1, column=5, value="AI回复")
        ws.cell(row=1, column=6, value="实际商品展示")
        ws.cell(row=1, column=7, value="API意图判断")

        if not refresh_session:
            shared_thread_id = str(uuid.uuid4())

        phase1_data = {}
        processed = 0
        for row_index in range(2, ws.max_row + 1):
            if tasks[task_id].get("cancelled"):
                tasks[task_id]["status"] = "cancelled"
                wb.save(output_path)
                tasks[task_id]["output_file"] = output_filename
                return

            col_c = str(ws.cell(row=row_index, column=3).value or "").strip()

            if not col_c:
                ws.cell(row=row_index, column=5, value="Skip: 空输入")
                ws.cell(row=row_index, column=6, value="Skip")
                ws.cell(row=row_index, column=7, value="Skip")
                phase1_data[row_index] = {"input": col_c, "status": "skipped", "message": "C列输入为空"}
                processed += 1
                tasks[task_id]["processed"] = processed
                continue

            thread_id = str(uuid.uuid4()) if refresh_session else shared_thread_id
            reply, bundle, reason = call_chatbot_api(col_c, thread_id, chatbot_config, proxies)

            ws.cell(row=row_index, column=5, value=reply)
            ws.cell(row=row_index, column=6, value=bundle)
            ws.cell(row=row_index, column=7, value=reason)

            if str(reply).startswith(("请求失败", "HTTP")):
                phase1_data[row_index] = {"input": col_c, "status": "error", "message": reply}
            else:
                phase1_data[row_index] = {"input": col_c, "status": "success", "response": reply, "bundle": bundle, "reason": reason}

            processed += 1
            tasks[task_id]["processed"] = processed

            if processed % 10 == 0 or processed == total_rows:
                wb.save(output_path)
                tasks[task_id]["output_file"] = output_filename

            time.sleep(0.5)

        wb.save(output_path)
        tasks[task_id]["output_file"] = output_filename

        # =============================================
        # Phase 2: LLM 意图评判
        # 逐行评判后推送完整行数据到前端
        # =============================================
        intent_prompt_path = chatbot_config.get("intent_prompt_path", "../多意图判断prompt.txt")
        try:
            with open(intent_prompt_path, "r", encoding="utf-8") as f:
                intent_prompt = f.read()
        except FileNotFoundError:
            print(f"  [警告] 意图评判prompt文件不存在: {intent_prompt_path}，跳过Phase2")
            # 降级：直接推 Phase1 数据
            for row_index, data in sorted(phase1_data.items()):
                row_result = {"row": row_index}
                row_result.update(data)
                tasks[task_id]["rows"].append(row_result)
            tasks[task_id]["status"] = "completed"
            tasks[task_id]["phase"] = "completed"
            wb.save(output_path)
            tasks[task_id]["output_file"] = output_filename
            return

        llm_config = load_llm_config()
        import httpx
        http_client = httpx.Client(trust_env=enable_proxy)
        llm_client = OpenAI(api_key=llm_config["api_key"], base_url=llm_config["base_url"], http_client=http_client)
        llm_model = llm_config["model"]

        tasks[task_id]["phase"] = "intent_eval"
        ws.cell(row=1, column=8, value="LLM意图判断")
        ws.cell(row=1, column=9, value="LLM判断结论")
        ws.cell(row=1, column=10, value="是否通过")

        expected_bundle_name = settings.get("expected_bundle_name", "").strip()

        intent_total = 0
        intent_processed = 0
        intent_pass = 0
        intent_fail = 0

        for row_index in range(2, ws.max_row + 1):
            if tasks[task_id].get("cancelled"):
                tasks[task_id]["status"] = "cancelled"
                wb.save(output_path)
                tasks[task_id]["output_file"] = output_filename
                return

            p1 = phase1_data.get(row_index, {})
            col_c = str(ws.cell(row=row_index, column=3).value or "").strip()
            col_g = str(ws.cell(row=row_index, column=7).value or "").strip()

            intent_total += 1

            # 跳过空输入或 Phase1 失败的行
            if p1.get("status") == "skipped" or p1.get("status") == "error" or not col_g or col_g == "Skip":
                row_result = {"row": row_index}
                row_result.update(p1)
                row_result["intent_reason"] = "-"
                row_result["intent_conclusion"] = "-"
                tasks[task_id]["rows"].append(row_result)
                intent_processed += 1
                tasks[task_id]["intent_total"] = intent_total
                tasks[task_id]["intent_processed"] = intent_processed
                continue

            result = evaluate_intent(llm_client, llm_model, intent_prompt, col_c, col_g)

            row_result = {"row": row_index}
            row_result.update(p1)

            if "error" in result:
                ws.cell(row=row_index, column=8, value=f"评判异常: {result['error'][:100]}")
                ws.cell(row=row_index, column=9, value="评判异常")
                row_result["intent_reason"] = f"评判异常: {result['error'][:100]}"
                row_result["intent_conclusion"] = "评判异常"
                # 评判异常 → J列"否"
                ws.cell(row=row_index, column=10, value="否")
                row_result["final_conclusion"] = "否"
                intent_fail += 1
            else:
                intent_name = result.get("intent", "")
                intent_reason = result.get("reason", "")
                conclusion = result.get("conclusion", "")
                compare_reason = result.get("compare_reason", "")

                h_value = f"[{intent_name}] {intent_reason}"
                i_value = f"{conclusion}" + (f" — {compare_reason}" if compare_reason else "")

                ws.cell(row=row_index, column=8, value=h_value)
                ws.cell(row=row_index, column=9, value=i_value)

                row_result["intent_reason"] = h_value
                row_result["intent_conclusion"] = conclusion

                # J列综合判断
                j_value = ""
                if conclusion == "通过":
                    intent_pass += 1
                    # 检查F列商品展示
                    bundle_str = p1.get("bundle", "")
                    if bundle_str and bundle_str != "[]" and expected_bundle_name:
                        try:
                            bundle_list = json.loads(bundle_str)
                            names = [b.get("bundle_name", "") for b in bundle_list if isinstance(b, dict)]
                            if any(expected_bundle_name in n for n in names):
                                j_value = "是"
                        except (json.JSONDecodeError, TypeError):
                            pass
                    ws.cell(row=row_index, column=10, value=j_value)
                    row_result["final_conclusion"] = j_value
                else:
                    intent_fail += 1
                    j_value = "否"
                    ws.cell(row=row_index, column=10, value=j_value)
                    row_result["final_conclusion"] = j_value

            tasks[task_id]["rows"].append(row_result)
            intent_processed += 1
            tasks[task_id]["intent_total"] = intent_total
            tasks[task_id]["intent_processed"] = intent_processed
            tasks[task_id]["intent_pass"] = intent_pass
            tasks[task_id]["intent_fail"] = intent_fail

            if intent_processed % 10 == 0 or intent_processed == intent_total:
                wb.save(output_path)
                tasks[task_id]["output_file"] = output_filename

            time.sleep(1)

        tasks[task_id]["status"] = "completed"
        tasks[task_id]["phase"] = "completed"
        wb.save(output_path)
        tasks[task_id]["output_file"] = output_filename

    except FileNotFoundError:
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = "找不到上传的文件"
    except Exception as e:
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = str(e)


def process_ocr_task(task_id, input_path, settings):
    """后台处理任务，更新 tasks 全局状态"""
    tasks[task_id]["status"] = "processing"
    tasks[task_id]["rows"] = []

    try:
        llm_config = load_llm_config()
        prompt_template = load_prompt()

        url = settings.get("api_url", "https://air-assis-dev.dragonpass.com.cn/skills")
        default_location = settings.get("default_location", "T3航站楼 安检口")
        refresh_session = settings.get("refresh_session_id", False)
        enable_proxy = settings.get("enable_proxy", False)

        import httpx
        http_client = httpx.Client(trust_env=enable_proxy)
        llm_client = OpenAI(api_key=llm_config["api_key"], base_url=llm_config["base_url"], http_client=http_client)
        vision_model = llm_config.get("vision_model", "glm-4v-plus")
        proxies = None if enable_proxy else {"http": None, "https": None}

        headers = {"Accept": "application/json", "Content-Type": "application/json"}

        wb = openpyxl.load_workbook(input_path)
        wb = openpyxl.load_workbook(input_path)
        ws = wb.active
        is_ocr_sheet = "机票OCR意图识别" in (ws.title or "")

        total_rows = ws.max_row - 1
        if total_rows <= 0:
            tasks[task_id]["status"] = "error"
            tasks[task_id]["error"] = "Excel 文件没有数据行"
            return

        output_filename = f"output_{task_id}.xlsx"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        # =============================================
        # Phase 1: OCR 图片识别
        # =============================================
        if is_ocr_sheet:
            tasks[task_id]["phase"] = "ocr"
            tasks[task_id]["ocr_total"] = total_rows
            ocr_processed = 0
            ocr_success = 0
            ocr_fail = 0

            ws.cell(row=1, column=8, value="图片OCR识别结果")

            for row_index in range(2, ws.max_row + 1):
                if tasks[task_id].get("cancelled"):
                    tasks[task_id]["status"] = "cancelled"
                    wb.save(output_path)
                    tasks[task_id]["output_file"] = output_filename
                    return

                col_b = str(ws.cell(row=row_index, column=2).value or "").strip()
                if not col_b:
                    ocr_processed += 1
                    tasks[task_id]["ocr_processed"] = ocr_processed
                    continue

                # 跳过H列已有有效结果的行
                existing_h = ws.cell(row=row_index, column=8).value
                if existing_h and str(existing_h).strip() and not str(existing_h).startswith("识别失败"):
                    ocr_processed += 1
                    tasks[task_id]["ocr_processed"] = ocr_processed
                    continue

                result = recognize_image(llm_client, col_b, model=vision_model)
                ws.cell(row=row_index, column=8, value=result)

                if str(result).startswith("识别失败"):
                    ocr_fail += 1
                else:
                    ocr_success += 1

                ocr_processed += 1
                tasks[task_id]["ocr_processed"] = ocr_processed
                tasks[task_id]["ocr_success"] = ocr_success
                tasks[task_id]["ocr_fail"] = ocr_fail

                if ocr_processed % 10 == 0 or ocr_processed == total_rows:
                    wb.save(output_path)
                    tasks[task_id]["output_file"] = output_filename

                time.sleep(1)

            wb.save(output_path)
            tasks[task_id]["output_file"] = output_filename

        # =============================================
        # Phase 2: API 接口测试 + LLM 评判
        # =============================================
        tasks[task_id]["phase"] = "testing"
        tasks[task_id]["total"] = total_rows
        tasks[task_id]["processed"] = 0

        # 更新表头
        ws.cell(row=1, column=6, value="调用工具情况")
        ws.cell(row=1, column=7, value="回复的自然语言")
        ws.cell(row=1, column=9, value="TTFT(s)")
        ws.cell(row=1, column=10, value="Latency(s)")
        if is_ocr_sheet:
            ws.cell(row=1, column=11, value="是否通过")
            ws.cell(row=1, column=12, value="判断理由")

        processed = 0
        if not refresh_session:
            shared_session_id = str(uuid.uuid4())
        for row_index in range(2, ws.max_row + 1):
            if tasks[task_id].get("cancelled"):
                tasks[task_id]["status"] = "cancelled"
                wb.save(output_path)
                tasks[task_id]["output_file"] = output_filename
                return

            col_b = ws.cell(row=row_index, column=2).value or ""
            col_c = ws.cell(row=row_index, column=3).value or ""
            col_d = ws.cell(row=row_index, column=4).value or ""
            col_e = ws.cell(row=row_index, column=5).value or ""

            payload_str = str(col_e).strip()
            if payload_str == "None" or not payload_str:
                tasks[task_id]["rows"].append({
                    "row": row_index,
                    "status": "skipped",
                    "message": "E列请求体为空"
                })
                processed += 1
                tasks[task_id]["processed"] = processed
                continue

            location = str(col_d).strip() if str(col_d).strip() else default_location

            row_result = {
                "row": row_index,
                "scene": str(col_c),
                "location": location,
                "status": "pending"
            }

            try:
                payload = json.loads(payload_str)
                payload["message"] = str(col_c)
                payload["air_ticket_image_url"] = str(col_b)
                payload["location"] = location
                if refresh_session:
                    payload["session_id"] = str(uuid.uuid4())
                else:
                    payload["session_id"] = shared_session_id

                new_payload_str = json.dumps(payload, ensure_ascii=False, indent=2)
                ws.cell(row=row_index, column=5, value=new_payload_str)

            except json.JSONDecodeError:
                row_result["status"] = "error"
                row_result["message"] = "E列JSON格式错误"
                ws.cell(row=row_index, column=6, value="JSON解析失败")
                tasks[task_id]["rows"].append(row_result)
                processed += 1
                tasks[task_id]["processed"] = processed
                continue

            # 发送请求
            try:
                start_time = time.time()
                response = http_requests.post(
                    url, headers=headers, json=payload,
                    stream=True, proxies=proxies, timeout=(5, 60)
                )
                response.raise_for_status()

                text_chunks = []
                other_responses = []
                first_token_time = None

                for line in response.iter_lines():
                    if line:
                        try:
                            decoded_line = line.decode("utf-8").strip()
                        except UnicodeDecodeError:
                            continue

                        if decoded_line.startswith("data: "):
                            json_str = decoded_line[6:].strip()
                            if json_str == "[DONE]":
                                break
                            try:
                                data_dict = json.loads(json_str)
                                if data_dict.get("type") == "text":
                                    if first_token_time is None:
                                        first_token_time = time.time()
                                    text_chunks.append(data_dict.get("content", ""))
                                else:
                                    other_responses.append(data_dict)
                            except json.JSONDecodeError:
                                continue

                end_time = time.time()
                text_content = "".join(text_chunks)
                ttft = round(first_token_time - start_time, 2) if first_token_time else ""
                latency = round(end_time - start_time, 2)

                ws.cell(row=row_index, column=6, value=json.dumps(other_responses, ensure_ascii=False, indent=2) if other_responses else "")
                ws.cell(row=row_index, column=7, value=text_content)
                ws.cell(row=row_index, column=9, value=ttft)
                ws.cell(row=row_index, column=10, value=latency)

                row_result["status"] = "success"
                row_result["response"] = text_content
                row_result["ocr_result"] = str(ws.cell(row=row_index, column=8).value or "")
                row_result["ttft"] = ttft
                row_result["latency"] = latency

                # LLM 评判
                if is_ocr_sheet and text_content:
                    col_h = ws.cell(row=row_index, column=8).value or ""
                    if str(col_h).strip():
                        try:
                            conclusion, reason = evaluate_with_llm(
                                text_content, str(col_h), prompt_template, llm_client, llm_config["model"]
                            )
                            ws.cell(row=row_index, column=11, value=conclusion)
                            ws.cell(row=row_index, column=12, value=reason)
                            row_result["conclusion"] = conclusion
                            row_result["reason"] = reason
                        except Exception as e:
                            ws.cell(row=row_index, column=11, value="评判异常")
                            ws.cell(row=row_index, column=12, value=f"LLM评判失败: {e}")
                            row_result["conclusion"] = "评判异常"
                            row_result["reason"] = str(e)

            except http_requests.exceptions.RequestException as e:
                row_result["status"] = "error"
                row_result["message"] = f"请求失败: {e}"
                ws.cell(row=row_index, column=6, value=f"请求错误: {e}")

            tasks[task_id]["rows"].append(row_result)
            processed += 1
            tasks[task_id]["processed"] = processed

            # 每10行或最后一行保存
            if processed % 10 == 0 or processed == total_rows:
                wb.save(output_path)
                tasks[task_id]["output_file"] = output_filename

            time.sleep(2)

        tasks[task_id]["status"] = "completed"
        tasks[task_id]["phase"] = "completed"
        wb.save(output_path)
        tasks[task_id]["output_file"] = output_filename

    except FileNotFoundError:
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = "找不到上传的文件"
    except Exception as e:
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = str(e)


def process_task(task_id, input_path, settings):
    module = settings.get("module", "ocr")
    tasks[task_id]["module"] = module
    if module == "chatbot":
        process_chatbot_task(task_id, input_path, settings)
    else:
        process_ocr_task(task_id, input_path, settings)


# ── 路由 ──

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "请选择文件"}), 400

    file = request.files["file"]
    if not file.filename.endswith((".xlsx", ".xls")):
        return jsonify({"error": "仅支持 .xlsx / .xls 文件"}), 400

    task_id = str(uuid.uuid4())[:8]
    filepath = os.path.join(UPLOAD_FOLDER, f"{task_id}_{file.filename}")
    file.save(filepath)

    tasks[task_id] = {
        "status": "uploaded",
        "input_file": filepath,
        "module": None,
        "phase": None,
        "total": 0,
        "processed": 0,
        "ocr_total": 0,
        "ocr_processed": 0,
        "ocr_success": 0,
        "ocr_fail": 0,
        "success": 0,
        "fail": 0,
        "intent_total": 0,
        "intent_processed": 0,
        "intent_pass": 0,
        "intent_fail": 0,
        "rows": [],
        "output_file": None,
        "error": None,
    }

    return jsonify({"task_id": task_id, "filename": file.filename})


@app.route("/api/start", methods=["POST"])
def start_processing():
    data = request.json or {}
    task_id = data.get("task_id")

    if not task_id or task_id not in tasks:
        return jsonify({"error": "无效的任务ID"}), 400

    if tasks[task_id]["status"] == "processing":
        return jsonify({"error": "任务已在处理中"}), 400

    settings = {
        "module": data.get("module", "ocr"),
        "api_url": data.get("api_url", "https://air-assis-dev.dragonpass.com.cn/skills"),
        "default_location": data.get("default_location", "T3航站楼 安检口"),
        "refresh_session_id": data.get("refresh_session_id", False),
        "enable_proxy": data.get("enable_proxy", False),
        "expected_bundle_name": data.get("expected_bundle_name", ""),
    }

    # 用线程后台处理
    import threading
    thread = threading.Thread(target=process_task, args=(task_id, tasks[task_id]["input_file"], settings))
    thread.daemon = True
    thread.start()

    return jsonify({"task_id": task_id, "status": "processing"})


@app.route("/api/status/<task_id>")
def task_status(task_id):
    if task_id not in tasks:
        return jsonify({"error": "任务不存在"}), 404

    task = tasks[task_id]
    result = {
        "task_id": task_id,
        "status": task["status"],
        "module": task.get("module"),
        "phase": task.get("phase"),
        "total": task["total"],
        "processed": task["processed"],
        "ocr_total": task.get("ocr_total", 0),
        "ocr_processed": task.get("ocr_processed", 0),
        "ocr_success": task.get("ocr_success", 0),
        "ocr_fail": task.get("ocr_fail", 0),
        "success": task.get("success", 0),
        "fail": task.get("fail", 0),
        "intent_total": task.get("intent_total", 0),
        "intent_processed": task.get("intent_processed", 0),
        "intent_pass": task.get("intent_pass", 0),
        "intent_fail": task.get("intent_fail", 0),
        "error": task["error"],
        "output_file": task["output_file"],
    }

    # 只返回未读的新行结果
    last_seen = request.args.get("last_seen", 0, type=int)
    new_rows = task["rows"][last_seen:]
    result["rows"] = new_rows
    result["last_seen"] = len(task["rows"])

    return jsonify(result)


@app.route("/api/cancel/<task_id>", methods=["POST"])
def cancel_task(task_id):
    if task_id not in tasks:
        return jsonify({"error": "任务不存在"}), 404

    tasks[task_id]["cancelled"] = True
    return jsonify({"status": "cancelling"})


@app.route("/api/download/<task_id>")
def download_result(task_id):
    if task_id not in tasks or not tasks[task_id].get("output_file"):
        return jsonify({"error": "结果文件不存在"}), 404

    output_path = os.path.join(OUTPUT_FOLDER, tasks[task_id]["output_file"])
    if not os.path.exists(output_path):
        return jsonify({"error": "文件已被清理"}), 404

    module = tasks[task_id].get("module", "ocr")
    download_name = "Chatbot测试结果.xlsx" if module == "chatbot" else "机票识别结果.xlsx"
    return send_file(output_path, as_attachment=True, download_name=download_name)


if __name__ == "__main__":
    print("\n  机票识别测试工具已启动")
    print("  打开浏览器访问: http://127.0.0.1:5000\n")
    app.run(debug=False, host="127.0.0.1", port=5000)
