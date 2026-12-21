import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import pandas as pd
import io
import json
from pydantic import BaseModel, Field
from typing import List
from google import genai
from google.genai import types

# 1. Exact CSV Columns Schema (Structured Output)
class LandRateRow(BaseModel):
    serial_no: str = Field(description="စဉ် (Serial no.)")
    region_state: str = Field(description="တိုင်းဒေသကြီး/ပြည်နယ် (Region/State)")
    township: str = Field(description="မြို့နယ် (Township)")
    city: str = Field(description="မြို့ (City/Sub-township)")
    ward_village: str = Field(description="ရပ်ကွက်/ကျေးရွာ (Ward/Village)")
    category: str = Field(description="အမျိုးအစား (Category/Type)")
    road: str = Field(description="လမ်း (Road/Street name)")
    road_status: str = Field(description="လမ်းအမည်သတ်မှတ်ချက် (Road designation/status)")
    rate_per_acre: str = Field(description="၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်ဧက သတ်မှတ်တန်ဖိုး (Rate per acre)")
    rate_per_sqft: str = Field(description="၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်စတုရန်းပေ သတ်မှတ်တန်ဖိုး (Rate per sq. ft.)")
    remark: str = Field(description="မှတ်ချက် (Remark)")

class PageData(BaseModel):
    rows: List[LandRateRow]

COLUMN_MAP = {
    "serial_no": "စဉ်",
    "region_state": "တိုင်းဒေသကြီး/ပြည်နယ်",
    "township": "မြို့နယ်",
    "city": "မြို့",
    "ward_village": "ရပ်ကွက်/ကျေးရွာ",
    "category": "အမျိုးအစား",
    "road": "လမ်း",
    "road_status": "လမ်းအမည်သတ်မှတ်ချက်",
    "rate_per_acre": "၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်ဧက သတ်မှတ်တန်ဖိုး",
    "rate_per_sqft": "၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်စတုရန်းပေ သတ်မှတ်တန်ဖိုး",
    "remark": "မှတ်ချက်",
}

st.set_page_config(page_title="Myanmar PDF to CSV Extractor", layout="wide")
st.title("📄 မြန်မာ PDF ဇယားမှ CSV ပြောင်းစက် (2026-2027)")
st.markdown("မြန်မာစာလုံးပေါင်း အတိအကျနှင့် Merged Cell များကို မှန်ကန်စွာ ဖြည့်စွက်၍ CSV ထုတ်ပေးပါသည်။")

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ ဆက်တင်များ")
    api_key = st.text_input("Gemini API Key ထည့်ပါ", type="password")
    st.caption("API Key ကို [Google AI Studio](https://aistudio.google.com/) တွင် အခမဲ့ ရယူနိုင်ပါသည်။")
    
    model_name = st.selectbox(
        "Model ရွေးချယ်ပါ",
        ["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0
    )
    dpi = st.slider("Image Resolution (DPI)", min_value=150, max_value=300, value=200, step=50)

uploaded_file = st.file_uploader("PDF ဖိုင် တင်ပါ", type=["pdf"])

if uploaded_file:
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    st.success(f"ဖိုင်တင်ပြီးပါပြီ။ စုစုပေါင်း စာမျက်နှာ: {total_pages}")

    col1, col2 = st.columns(2)
    with col1:
        start_page = st.number_input("စမည့် စာမျက်နှာ (Start Page)", min_value=1, max_value=total_pages, value=1)
    with col2:
        end_page = st.number_input("ဆုံးမည့် စာမျက်နှာ (End Page)", min_value=start_page, max_value=total_pages, value=min(start_page + 2, total_pages))

    if st.button("🚀 CSV သို့ ပြောင်းလဲမည်", type="primary"):
        if not api_key:
            st.error("ကျေးဇူးပြု၍ ဘယ်ဘက် Sidebar တွင် Gemini API Key ကို အရင်ထည့်ပါ။")
            st.stop()

        client = genai.Client(api_key=api_key)
        all_rows = []
        progress_bar = st.progress(0)
        status_text = st.empty()

        pages_to_process = range(start_page - 1, end_page)
        total_to_process = len(pages_to_process)

        prompt = """
        Extract the table from this Myanmar document image accurately into structured rows.
        Rules:
        1. Preserve exact Myanmar Unicode spelling and Myanmar numerals (e.g., ၁,၂၅၀,၀၀၀) without OCR typos or Lao/Devanagari characters.
        2. The PDF table has merged/blank cells for repeated values (Serial no., Region/State, Township, Ward/Village). Carry forward (forward-fill) the active value into every road row beneath it so no row is missing its Township or Ward.
        3. If a cell is genuinely empty (like 'မြို့', 'အမျိုးအစား', 'လမ်းအမည်သတ်မှတ်ချက်', 'မှတ်ချက်', or 'တစ်ဧက သတ်မှတ်တန်ဖိုး'), leave it as an empty string "".
        4. Do NOT skip any road row. Do NOT include table headers or page titles as data rows.
        """

        for idx, page_idx in enumerate(pages_to_process):
            page_num = page_idx + 1
            status_text.text(f"စာမျက်နှာ {page_num} ကို ဖတ်ရှုနေပါသည်... ({idx + 1}/{total_to_process})")
            
            # Render PDF page to PIL Image
            page = doc.load_page(page_idx)
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))

            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[img, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=PageData,
                        temperature=0.0,
                    ),
                )
                data = json.loads(response.text)
                for row in data.get("rows", []):
                    all_rows.append(row)
            except Exception as e:
                st.warning(f"စာမျက်နှာ {page_num} တွင် အမှားအယွင်းဖြစ်ပွားပါသည်: {e}")

            progress_bar.progress((idx + 1) / total_to_process)

        if all_rows:
            df = pd.DataFrame(all_rows)
            df = df.rename(columns=COLUMN_MAP)
            # Ensure exact column order
            ordered_cols = list(COLUMN_MAP.values())
            df = df[ordered_cols]

            status_text.success(f"ပြီးစီးပါပြီ။ စုစုပေါင်း Row အရေအတွက်: {len(df)}")
            st.dataframe(df, use_container_width=True)

            # Use utf-8-sig so Excel opens Myanmar Unicode properly without garbled text
            csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 CSV ဖိုင် ဒေါင်းလုဒ်လုပ်မည်",
                data=csv_bytes,
                file_name=f"extracted_pages_{start_page}_to_{end_page}.csv",
                mime="text/csv",
            )
        else:
            st.error("ဒေတာများကို ထုတ်ယူ၍ မရပါ။")
