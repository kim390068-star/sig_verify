import json
import os
import time
from pathlib import Path
from typing import List, Literal

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field

# 1. 設定 API（支援 OpenRouter、OpenAI 或本地 Ollama / llama.cpp OpenAI-compatible server）
# 建議從環境變數或 .env 讀取
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    api_key=os.getenv("LLM_API_KEY", ""),
)
MODEL_NAME = os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free")

ALLOWED_CATEGORIES = Literal[
    "公屋",
    "居屋",
    "私人住宅",
    "邨屋",
    "工商業/非住宅",
    "其他",
]


class EstateClassificationItem(BaseModel):
    row_index: int = Field(..., description="對應傳入批次中的 row_index")
    estate_type: ALLOWED_CATEGORIES = Field(..., description="香港屋苑或地址所屬類別")


class BatchClassificationResult(BaseModel):
    results: List[EstateClassificationItem]


SYSTEM_PROMPT = """你是香港物業與地址資料分類助手。
請根據每筆資料的 `zy_estate`、`region`、`district`、`detail_address`、`estate_remark`，判斷其最貼切的類別。

允許輸出的類別只有以下 6 種（嚴格使用繁體中文）：
1. 公屋：香港房屋委員會或香港房屋協會轄下公共租住屋邨／出租屋邨。
2. 居屋：居者有其屋計劃、綠置居、夾心階層住屋計劃等資助出售房屋屋苑。
3. 私人住宅：私人發展屋苑、單幢住宅大廈、洋樓、豪宅等私人住宅地址。
4. 邨屋：新界鄉郊村屋、丁屋、圍村或寮屋／村屋類別。
5. 工商業/非住宅：明顯屬於工廠大廈、寫字樓、商場、酒店、政府／學校／醫院／休憩用地等非住宅。
6. 其他：無法合理判斷、資料不足或混合／特殊用途。

判斷原則：
- 結合 `zy_estate`、`district`、`detail_address`、`estate_remark` 綜合判斷。
- 若為具體門牌街道（如「金池徑9號」/「9 Kam Chi Path」），若無特殊工商業或公營房屋特徵，通常屬「私人住宅」或「其他」（視實際性質而定，切勿臆造不存在的屋苑名）。
- 必須嚴格回傳與輸入 row_index 一一對應的結果。
"""


def classify_batch(batch_records: List[dict], max_retries: int = 3) -> dict[int, str]:
    """呼叫 LLM 對一批資料進行分類，回傳 {row_index: estate_type}"""
    user_payload = json.dumps(batch_records, ensure_ascii=False, indent=2)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "請分類以下資料，並以 JSON 格式回覆 "
                            '{"results": [{"row_index": ..., "estate_type": "..."}]}：\n'
                            f"{user_payload}"
                        ),
                    },
                ],
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content or "{}"
            parsed = json.loads(content)
            validated = BatchClassificationResult(**parsed)

            mapping: dict[int, str] = {}
            for item in validated.results:
                mapping[item.row_index] = item.estate_type

            # 確保每個傳入的 row_index 都有值
            for rec in batch_records:
                idx = rec["row_index"]
                if idx not in mapping:
                    mapping[idx] = "其他"
            return mapping

        except Exception as e:
            wait_sec = 2 * attempt
            print(f"[警告] 第 {attempt} 次呼叫失敗: {e}，{wait_sec} 秒後重試...")
            time.sleep(wait_sec)

    # 多次重試仍失敗則回填「其他」，避免整個任務中斷
    return {rec["row_index"]: "其他" for rec in batch_records}


def enrich_estate_types(
    input_path: str,
    output_path: str,
    output_col: str = "ai_estate_type",
    batch_size: int = 20,
    checkpoint_path: str = "estate_classify_checkpoint.json",
    sleep_between_batches: float = 0.5,
) -> pd.DataFrame:
    # 讀取 CSV 或 Excel
    ext = Path(input_path).suffix.lower()
    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(input_path)
    else:
        df = pd.read_csv(input_path)

    # 載入既有進度（若有）
    ckpt_file = Path(checkpoint_path)
    done_map: dict[str, str] = {}
    if ckpt_file.exists():
        with open(ckpt_file, "r", encoding="utf-8") as f:
            done_map = json.load(f)

    # 找出尚未處理的列（以 DataFrame index 字串作為 key）
    pending_indices = [idx for idx in df.index if str(idx) not in done_map]
    print(f"總筆數: {len(df)} | 已完成: {len(done_map)} | 待處理: {len(pending_indices)}")

    for start in range(0, len(pending_indices), batch_size):
        batch_idx = pending_indices[start : start + batch_size]
        batch_records = []
        for idx in batch_idx:
            row = df.loc[idx]
            batch_records.append(
                {
                    "row_index": int(idx) if isinstance(idx, (int, float)) else str(idx),
                    "zy_estate": "" if pd.isna(row.get("zy_estate")) else str(row.get("zy_estate")),
                    "region": "" if pd.isna(row.get("region")) else str(row.get("region")),
                    "district": "" if pd.isna(row.get("district")) else str(row.get("district")),
                    "detail_address": "" if pd.isna(row.get("detail_address")) else str(row.get("detail_address")),
                    "estate_remark": "" if pd.isna(row.get("estate_remark")) else str(row.get("estate_remark")),
                }
            )

        batch_result = classify_batch(batch_records)

        for idx in batch_idx:
            key = int(idx) if isinstance(idx, (int, float)) else str(idx)
            done_map[str(idx)] = batch_result.get(key, "其他")

        # 即時寫入 checkpoint
        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(done_map, f, ensure_ascii=False, indent=2)

        print(f"進度: {len(done_map)} / {len(df)}")
        time.sleep(sleep_between_batches)

    # 輸出為一列新的 column
    df[output_col] = [done_map.get(str(idx), "其他") for idx in df.index]

    out_ext = Path(output_path).suffix.lower()
    if out_ext in [".xlsx", ".xls"]:
        df.to_excel(output_path, index=False)
    else:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"完成！已輸出至: {output_path}（新增欄位: {output_col}）")
    return df


if __name__ == "__main__":
    enrich_estate_types(
        input_path="estates.csv",          # 改成你的輸入檔（支援 .csv / .xlsx）
        output_path="estates_classified.csv",  # 輸出檔
        output_col="ai_estate_type",       # 新增的欄位名稱
        batch_size=20,                     # 每批處理筆數，資料量大可調至 20~50
    )