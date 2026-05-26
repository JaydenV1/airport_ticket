#!/usr/local/bin/python3.11
"""
读取AirportImage.xlsx的A列文件名，从本地机票图片目录加载图片，
调用智谱GLM-4V视觉模型识别图片信息，结果写入H列。
"""

import base64
import os
import sys
import time

import openpyxl
import yaml
from openai import OpenAI


RECOGNITION_PROMPT = (
    "请识别这张机票图片中的以下4个字段：航班号、出发地、目的地、日期。"
    "严格按以下格式输出，每行一个字段，不要输出其他内容：\n"
    "航班号: xxx\n"
    "出发地: xxx\n"
    "目的地: xxx\n"
    "日期: xxx\n"
    "如果某个字段无法识别，填N/A。"
)

IMAGE_DIR = "机票图片"


def load_config(config_path="../config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["llm"]
    env_key = os.environ.get("LLM_API_KEY")
    if env_key:
        config["api_key"] = env_key
    return config


def recognize_image(client, image_path, model="glm-4v-plus", retries=2):
    is_url = str(image_path).startswith(("http://", "https://"))
    if is_url:
        image_url = str(image_path)
    else:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = os.path.splitext(image_path)[1].lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
        mime = mime_map.get(ext, "image/jpeg")
        image_url = f"data:{mime};base64,{img_b64}"

    for attempt in range(retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": RECOGNITION_PROMPT}
                    ]
                }],
            )
            return completion.choices[0].message.content.strip()
        except Exception as e:
            if attempt < retries:
                wait = 3 * (attempt + 1)
                print(f"  重试 ({attempt+1}/{retries})，等待{wait}s... 错误: {e}")
                time.sleep(wait)
            else:
                return f"识别失败: {e}"


def process_xlsx(input_file="AirportImage.xlsx", output_file=None, model="glm-4v-plus",
                 image_dir=IMAGE_DIR, skip_existing=True):
    if output_file is None:
        name, ext = os.path.splitext(input_file)
        output_file = f"{name}_ocr_result{ext}"

    config = load_config()
    client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])

    print(f"读取文件: {input_file}")
    print(f"图片目录: {image_dir}")
    print(f"模型: {model}")
    wb = openpyxl.load_workbook(input_file)
    ws = wb.active

    total = 0
    success = 0
    fail = 0
    skipped = 0

    for row_idx in range(2, ws.max_row + 1):
        filename = ws.cell(row=row_idx, column=2).value
        if not filename or not str(filename).strip():
            continue

        existing = ws.cell(row=row_idx, column=8).value
        if skip_existing and existing and str(existing).strip() and not str(existing).startswith("识别失败"):
            skipped += 1
            continue

        filename = str(filename).strip()
        is_url = filename.startswith(("http://", "https://"))
        image_path = filename if is_url else os.path.join(image_dir, filename)

        if not is_url and not os.path.exists(image_path):
            print(f"[跳过] 第{row_idx}行: 本地图片不存在 - {image_path}")
            ws.cell(row=row_idx, column=8, value=f"识别失败: 本地图片不存在 - {filename}")
            wb.save(output_file)
            fail += 1
            total += 1
            continue

        total += 1
        print(f"[{total}] 第{row_idx}行 正在识别: {filename}")

        result = recognize_image(client, image_path, model=model)
        ws.cell(row=row_idx, column=8, value=result)

        if str(result).startswith("识别失败"):
            fail += 1
            print(f"  -> 失败: {result[:80]}")
        else:
            success += 1
            print(f"  -> 成功: {result[:80]}...")

        wb.save(output_file)
        time.sleep(1)

    print(f"\n处理完成! 识别: {total}, 成功: {success}, 失败: {fail}, 跳过: {skipped}")
    print(f"结果已保存至: {output_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="机票图片OCR识别")
    parser.add_argument("input_file", nargs="?", default="AirportImage.xlsx", help="输入Excel文件路径")
    parser.add_argument("-o", "--output", help="输出Excel文件路径")
    parser.add_argument("-m", "--model", default="glm-4v-plus", help="视觉模型名称 (默认: glm-4v-plus)")
    parser.add_argument("-d", "--image-dir", default=IMAGE_DIR, help="本地图片目录")
    parser.add_argument("--no-skip", action="store_true", help="不跳过已有H列结果的行")
    args = parser.parse_args()

    process_xlsx(args.input_file, args.output, args.model, args.image_dir, skip_existing=not args.no_skip)
