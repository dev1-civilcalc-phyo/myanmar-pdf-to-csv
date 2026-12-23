import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
from PIL import Image
import io
import json
import time
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import List

# --- Page Config (Sidebar-free layout) ---
st.set_page_config(
    page_title="PDF to CSV OCR Converter (YGN Apartment Tax)",
    layout="wide"
)

# --- Exact 16 Columns Definition ---
EXACT_COLUMNS = [
    "ID",
    "တိုင်း/ပြည်နယ်",
    "မြို့နယ်",
    "ရပ်ကွက်/ကျေးရွာ",
    "အမျိုးအစား",
    "လမ်းအမည်",
    "လမ်းအမည်သတ်မှတ်ချက်",
    "တိုက်ခန်းအမျိုးအစား",
    "Apartment_Type",
    "Road_Type",
    "Location_Type",
    "Floor_Position",
    "Value_min",
    "Value_max",
    "Budget_Year",
    "Remark",
]

# --- Structured Output Schema ---
class ApartmentTaxRow(BaseModel):
    row_id: str = Field(default="", description="ID")
    region_state: str = Field(default="", description="တိုင်း/ပြည်နယ်")
    township: str = Field(default="", description="မြို့နယ်")
    ward_village: str = Field(default="", description="ရပ်ကွက်/ကျေးရွာ")
    category: str = Field(default="", description="အမျိုးအစား")
    road_name: str = Field(default="", description="လမ်းအမည်")
    road_status: str = Field(default="", description="လမ်းအမည်သတ်မှတ်ချက်")
    apartment_category: str = Field(default="", description="တိုက်ခန်းအမျိုးအစား (ဥပမာ- လူနေတိုက်ခန်း)")
    apartment_type: str = Field(default="", description="Apartment_Type")
    road_type: str = Field(default="", description="Road_Type (ဥပမာ- လမ်းတွင်း, လမ်းကျယ်, လမ်းမ)")
    location_type: str = Field(default="", description="Location_Type")
    floor_position: str = Field(default="", description="Floor_Position (ဥပမာ- မြေညီထပ်, ပထမထပ်)")
    value_min: str = Field(default="", description="Value_min")
    value_max: str = Field(default="", description="Value_max")
    budget_year: str = Field(default="", description="Budget_Year (ဥပမာ- ၂၀၂၆-၂၀၂၇)")
    remark: str = Field(default="", description="Remark")

class PageTableData(BaseModel):
    rows: List[ApartmentTaxRow]

def pdf_page_to_pil(pdf_bytes: bytes, page_index: int, dpi: int = 200) -> Image.Image:
    """Convert a single PDF page to a high-res PIL Image for OCR."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc.load_page(page_index)
    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    doc.close()
    return img

def extract_table_from_image(
    client: genai.Client,
    image: Image.Image,
    max_retries: int = 4,
    base_delay: float = 2.0,
) -> list[dict]:
    """Use Gemini Vision to accurately OCR Burmese apartment tax table with retry on 503/rate limits."""
    prompt = """
You are an expert OCR and data extraction system for Myanmar Unicode government apartment tax valuation tables.
Extract EVERY row from the table in this image into structured JSON.

CRITICAL RULES:
1. Extract text strictly in clean Myanmar Unicode (UTF-8).
2. Unmerge vertically merged cells: If `region_state` (တိုင်း/ပြည်နယ်), `township` (မြို့နယ်), `apartment_category` (တိုက်ခန်းအမျိုးအစား), or `budget_year` (Budget_Year) spans multiple road_type rows (e.g., လမ်းတွင်း, လမ်းကျယ်, လမ်းမ), REPEAT that value on every single corresponding row so no row is left blank where it inherits from above.
3. For blank/empty cells that genuinely have no value in the table (such as ID, ward_village, category, road_name, road_status, apartment_type, location_type, value_min, remark), leave them as empty strings "".
4. Keep numbers exactly as shown in the table (Myanmar numerals preserved accurately). Do NOT confuse Myanmar digits with Lao/Thai or other scripts.
5. Do NOT include the table header row, page numbers, unit text (e.g., ကျပ်ပြည့်), or page title rows as data rows.
6. Map all 16 fields accurately to the image columns:
   - row_id: ID
   - region_state: တိုင်း/ပြည်နယ်
   - township: မြို့နယ်
   - ward_village: ရပ်ကွက်/ကျေးရွာ
   - category: အမျိုးအစား
   - road_name: လမ်းအမည်
   - road_status: လမ်းအမည်သတ်မှတ်ချက်
   - apartment_category: တိုက်ခန်းအမျိုးအစား
   - apartment_type: Apartment_Type
   - road_type: Road_Type
   - location_type: Location_Type
   - floor_position: Floor_Position
   - value_min: Value_min
   - value_max: Value_max
   - budget_year: Budget_Year
   - remark: Remark
"""
    last_err = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[image, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PageTableData,
                    temperature=0.0,
                ),
            )
            data = json.loads(response.text)
            rows = data.get("rows", [])

            mapped_rows = []
            for r in rows:
                mapped_rows.append({
                    EXACT_COLUMNS[0]: r.get("row_id", ""),
                    EXACT_COLUMNS[1]: r.get("region_state", ""),
                    EXACT_COLUMNS[2]: r.get("township", ""),
                    EXACT_COLUMNS[3]: r.get("ward_village", ""),
                    EXACT_COLUMNS[4]: r.get("category", ""),
                    EXACT_COLUMNS[5]: r.get("road_name", ""),
                    EXACT_COLUMNS[6]: r.get("road_status", ""),
                    EXACT_COLUMNS[7]: r.get("apartment_category", ""),
                    EXACT_COLUMNS[8]: r.get("apartment_type", ""),
                    EXACT_COLUMNS[9]: r.get("road_type", ""),
                    EXACT_COLUMNS[10]: r.get("location_type", ""),
                    EXACT_COLUMNS[11]: r.get("floor_position", ""),
                    EXACT_COLUMNS[12]: r.get("value_min", ""),
                    EXACT_COLUMNS[13]: r.get("value_max", ""),
                    EXACT_COLUMNS[14]: r.get("budget_year", ""),
                    EXACT_COLUMNS[15]: r.get("remark", ""),
                })
            return mapped_rows

        except Exception as e:
            last_err = e
            err_str = str(e)
            if ("503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str) and attempt < max_retries - 1:
                sleep_time = base_delay * (2 ** attempt)  # 2s, 4s, 8s
                time.sleep(sleep_time)
                continue
            raise

    raise last_err

# --- Main UI ---
st.title("📄 PDF to CSV OCR App (လူနေတိုက်ခန်း အခွန်နှုန်းထား ဇယားပြောင်းစနစ်)")
st.markdown("၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ် လူနေတိုက်ခန်း PDF ဇယားများမှ Column **(၁၆) ခု** အတိအကျဖြင့် CSV ဖိုင်ထုတ်ယူနိုင်ပါသည်။")

col_api, col_dpi = st.columns([3, 1])
with col_api:
    api_key = st.text_input("Google Gemini API Key ထည့်ပါ:", type="password", help="Google AI Studio မှ ရယူထားသော API Key")
with col_dpi:
    dpi = st.selectbox("ပုံအရည်အသွေး (DPI)", [150, 200, 250], index=1)

uploaded_file = st.file_uploader("PDF ဖိုင်တင်ပါ (ဥပမာ- ရန်ကုန်တိုင်းဒေသကြီး-851-903.pdf)", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    doc.close()

    st.info(f"စုစုပေါင်း စာမျက်နှာ: **{total_pages}** မျက်နှာ တွေ့ရှိပါသည်။")

    c1, c2, c3 = st.columns(3)
    with c1:
        start_page = st.number_input("စတင်မည့် စာမျက်နှာ", min_value=1, max_value=total_pages, value=1)
    with c2:
        end_page = st.number_input("ပြီးဆုံးမည့် စာမျက်နှာ", min_value=1, max_value=total_pages, value=min(5, total_pages))
    with c3:
        delay_sec = st.number_input("တစ်မျက်နှာနှင့်တစ်မျက်နှာ ကြားနားချိန် (စက္ကန့်)", min_value=0.0, max_value=10.0, value=1.0, step=0.5)

    if st.button("🚀 OCR စတင်၍ CSV ပြောင်းမည်", type="primary"):
        if not api_key:
            st.error("ကျေးဇူးပြု၍ Gemini API Key အရင်ထည့်ပါ။")
        elif start_page > end_page:
            st.error("စတင်မည့် စာမျက်နှာသည် ပြီးဆုံးမည့် စာမျက်နှာထက် မကြီးရပါ။")
        else:
            client = genai.Client(api_key=api_key)
            all_rows = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            pages_to_process = list(range(int(start_page) - 1, int(end_page)))
            total_to_process = len(pages_to_process)

            for idx, page_idx in enumerate(pages_to_process):
                page_num = page_idx + 1
                status_text.text(f"စာမျက်နှာ {page_num} / {total_pages} ကို OCR ဖတ်နေပါသည်... ({idx + 1}/{total_to_process})")
                try:
                    img = pdf_page_to_pil(pdf_bytes, page_idx, dpi=dpi)
                    page_rows = extract_table_from_image(client, img)
                    all_rows.extend(page_rows)
                except Exception as e:
                    st.warning(f"စာမျက်နှာ {page_num} တွင် အမှားဖြစ်ပွားပါသည်: {e}")

                progress_bar.progress((idx + 1) / total_to_process)
                if idx < total_to_process - 1 and delay_sec > 0:
                    time.sleep(delay_sec)

            status_text.success(f"ပြီးဆုံးပါပြီ။ စုစုပေါင်း အတန်း **{len(all_rows)}** တန်း ရရှိပါသည်။")

            if all_rows:
                df = pd.DataFrame(all_rows, columns=EXACT_COLUMNS)
                # 1-based indexing
                df.index = df.index + 1

                st.subheader("ရလဒ် အကြိုကြည့်ရှုရန် (Preview)")
                st.dataframe(df, use_container_width=True)

                # UTF-8-SIG ensures Burmese displays properly in Excel
                csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 CSV ဖိုင် ဒေါင်းလုဒ်ဆွဲရန်",
                    data=csv_bytes,
                    file_name=f"YGN_apartment_tax_p{start_page}_to_p{end_page}.csv",
                    mime="text/csv",
                )
