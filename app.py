import streamlit as st
import pdfplumber
import pandas as pd
import pytesseract
from pdf2image import convert_from_bytes
import re
import io

# သတ်မှတ်ထားသော Column အမည်များ (အတိအကျ)
TARGET_COLUMNS = [
    "စဉ် (Serial no.)",
    "တိုင်းဒေသကြီး/ပြည်နယ် (Region/State)",
    "မြို့နယ် (Township)",
    "မြို့ (City/Sub-township)",
    "ရပ်ကွက်/ကျေးရွာ (Ward/Village)",
    "အမျိုးအစား (Category/Type)",
    "လမ်း (Road/Street name)",
    "လမ်းအမည်သတ်မှတ်ချက် (Road designation/status)",
    "၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်ဧက သတ်မှတ်တန်ဖိုး (Rate per acre)",
    "၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်စတုရန်းပေ သတ်မှတ်တန်ဖိုး (Rate per sq. ft.)",
    "မှတ်ချက် (Remark)"
]

# Forward-fill လုပ်ရမည့် Merged Cell Columns များ
FFILL_COLS = [
    "စဉ် (Serial no.)",
    "တိုင်းဒေသကြီး/ပြည်နယ် (Region/State)",
    "မြို့နယ် (Township)",
    "မြို့ (City/Sub-township)",
    "ရပ်ကွက်/ကျေးရွာ (Ward/Village)",
    "အမျိုးအစား (Category/Type)"
]

def clean_cell_text(text):
    """Cell အတွင်းရှိ မလိုအပ်သော newline နှင့် space များကို သန့်ရှင်းခြင်း"""
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def is_header_or_noise(row):
    """Table header အတန်းများနှင့် အမှိုက်အတန်းများကို ဖယ်ထုတ်ခြင်း"""
    row_str = " ".join(row)
    noise_keywords = ["စဉ်", "တိုင်းဒေသကြီး/", "ပြည်နယ်", "ဘဏ္ဍာရေးနှစ်", "သတ်မှတ်တန်ဖိုး", "နောက်ဆက်တွဲ"]
    match_count = sum(1 for kw in noise_keywords if kw in row_str)
    if match_count >= 2:
        return True
    if all(cell == "" for cell in row):
        return True
    return False

def normalize_row_length(row, target_len=11):
    """PDF Table column အရေအတွက် လျော့နည်း/ပိုလျှံနေပါက 11 ခုဖြစ်အောင် ညှိခြင်း"""
    if len(row) < target_len:
        row.extend([""] * (target_len - len(row)))
    elif len(row) > target_len:
        row = row[:target_len]
    return row

def extract_with_pdfplumber(pdf_bytes, start_page, end_page):
    """Digital/Text-based PDF များအတွက် ဇယားကွက်အတိအကျ ဆွဲထုတ်ခြင်း"""
    all_rows = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        total_pages = len(pdf.pages)
        end_p = min(end_page, total_pages)
        
        progress_bar = st.progress(0)
        for i in range(start_page - 1, end_p):
            page = pdf.pages[i]
            tables = page.extract_tables()
            
            for table in tables:
                for raw_row in table:
                    cleaned_row = [clean_cell_text(c) for c in raw_row]
                    if is_header_or_noise(cleaned_row):
                        continue
                    
                    # အကယ်၍ Cell တစ်ခုတည်းမှာ လမ်းအမည် ၂ ခု သို့မဟုတ် ဈေးနှုန်း ၂ ခု Newline နဲ့ ကပ်နေပါက ခွဲထုတ်ရန်
                    normalized = normalize_row_length(cleaned_row, len(TARGET_COLUMNS))
                    all_rows.append(normalized)
            
            progress = (i - (start_page - 1) + 1) / (end_p - start_page + 1)
            progress_bar.progress(progress)
            
    return all_rows

def extract_with_ocr(pdf_bytes, start_page, end_page):
    """Scanned/Image-based PDF များအတွက် Tesseract Myanmar OCR သုံးခြင်း"""
    all_rows = []
    images = convert_from_bytes(pdf_bytes, first_page=start_page, last_page=end_page, dpi=300)
    progress_bar = st.progress(0)
    
    for idx, img in enumerate(images):
        text = pytesseract.image_to_string(img, lang='mya')
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if not line or any(kw in line for kw in ["နောက်ဆက်တွဲ", "ကျပ်ပြည့်", "ဘဏ္ဍာရေးနှစ်"]):
                continue
            # Tab သို့မဟုတ် အကွက်ခွဲ (|) ဖြင့် ခွဲထုတ်ခြင်း
            parts = [clean_cell_text(p) for p in re.split(r'\s{2,}|\|', line)]
            if len(parts) >= 2:
                all_rows.append(normalize_row_length(parts, len(TARGET_COLUMNS)))
        
        progress_bar.progress((idx + 1) / len(images))
        
    return all_rows

def process_dataframe(rows, apply_ffill=True):
    """ရရှိလာသော row များကို DataFrame အဖြစ်ပြောင်းပြီး Merged cells ပြန်ဖြည့်ခြင်း"""
    df = pd.DataFrame(rows, columns=TARGET_COLUMNS)
    
    # ကွက်လပ်အားလုံးကို None အဖြစ်ပြောင်းပြီး ffill လုပ်ခြင်း
    if apply_ffill:
        for col in FFILL_COLS:
            df[col] = df[col].replace("", pd.NA).ffill().fillna("")
            
    # လမ်းအမည်နှင့် တန်ဖိုး နှစ်ခုလုံး ဗလာဖြစ်နေသော အတန်းများကို ဖယ်ထုတ်ခြင်း
    road_col = TARGET_COLUMNS[6]
    acre_col = TARGET_COLUMNS[8]
    sqft_col = TARGET_COLUMNS[9]
    df = df[~((df[road_col] == "") & (df[acre_col] == "") & (df[sqft_col] == ""))]
    
    return df.reset_index(drop=True)

# ================= Streamlit UI =================
st.set_page_config(page_title="Myanmar PDF to CSV Converter", layout="wide")

st.title("📄 မြန်မာ PDF to CSV Converter (No External AI API)")
st.markdown("ပြင်ပ Vision API (Gemini/OpenAI) မသုံးဘဲ `pdfplumber` နှင့် `Tesseract Myanmar OCR` ဖြင့် အခမဲ့ ပြောင်းလဲပေးသည့် App ဖြစ်ပါသည်။")

with st.sidebar:
    st.header("⚙️ ဆက်တင်များ (Settings)")
    extraction_mode = st.radio(
        "Extraction Mode ရွေးချယ်ပါ:",
        ["pdfplumber (Digital PDF ဇယားကွက်အတိအကျ)", "Tesseract OCR (Scanned PDF / ပုံအတွက်)"]
    )
    apply_ffill = st.checkbox("Merged Cells များကို အပေါ်အတန်းအတိုင်း အလိုအလျောက်ဖြည့်ရန် (Forward-Fill)", value=True)
    
    st.subheader("စာမျက်နှာ ရွေးချယ်မှု")
    start_page = st.number_input("စတင်မည့် စာမျက်နှာ (Start Page)", min_value=1, value=1)
    end_page = st.number_input("ပြီးဆုံးမည့် စာမျက်နှာ (End Page)", min_value=1, value=50)

uploaded_file = st.file_uploader("PDF ဖိုင်ကို ဒီမှာ တင်ပါ (Upload PDF)", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    
    if st.button("🚀 CSV သို့ ပြောင်းလဲမည် (Convert Now)"):
        with st.spinner("PDF ဖိုင်ကို ဖတ်ရှုပြီး ဇယားကွက်များ ခွဲထုတ်နေပါသည်..."):
            try:
                if "pdfplumber" in extraction_mode:
                    rows = extract_with_pdfplumber(pdf_bytes, start_page, end_page)
                else:
                    rows = extract_with_ocr(pdf_bytes, start_page, end_page)
                
                if not rows:
                    st.warning("ဇယားကွက် အချက်အလက် မတွေ့ပါ။ အခြား Extraction Mode ကို ပြောင်းသုံးကြည့်ပါ။")
                else:
                    df = process_dataframe(rows, apply_ffill=apply_ffill)
                    st.success(f"အောင်မြင်စွာ ပြောင်းလဲပြီးပါပြီ! စုစုပေါင်း အတန်း (Rows): {len(df)}")
                    
                    # App ပေါ်မှာ တိုက်ရိုက် ပြင်ဆင်နိုင်သော Editor
                    st.subheader("🔍 ရလဒ်ကို စစ်ဆေး/ပြင်ဆင်ရန် (Preview & Edit)")
                    edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
                    
                    # CSV Download (Excel မှာ မြန်မာစာမှန်စေရန် utf-8-sig သုံးထားပါသည်)
                    csv_data = edited_df.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        label="📥 CSV ဖိုင် ဒေါင်းလုဒ်ဆွဲရန် (Download CSV)",
                        data=csv_data,
                        file_name=uploaded_file.name.replace(".pdf", "_converted.csv"),
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"အမှားအယွင်း ဖြစ်ပေါ်ခဲ့ပါသည်: {e}")
