import streamlit as st
import pandas as pd
import pytesseract
from pdf2image import convert_from_bytes
import cv2
import numpy as np
import re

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

FFILL_COLS = [
    "စဉ် (Serial no.)",
    "တိုင်းဒေသကြီး/ပြည်နယ် (Region/State)",
    "မြို့နယ် (Township)",
    "မြို့ (City/Sub-township)",
    "ရပ်ကွက်/ကျေးရွာ (Ward/Village)",
    "အမျိုးအစား (Category/Type)"
]

def clean_cell_text(text):
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def is_header_row(row_cells):
    """Row တစ်ခုလုံးကို ပေါင်းမစစ်ဘဲ ပထမ/ဒုတိယ cell များတွင် header စာသား ပါမပါ စစ်ခြင်း"""
    first_two = " ".join(row_cells[:2])
    return ("စဉ်" in first_two and "တိုင်းဒေသကြီး" in first_two)

def extract_grid_cells(pil_img):
    """ဇယားကွက် ထောင်လိုက်/အလျားလိုက် မျဉ်းများကို ရှာဖွေပြီး Cell များအဖြစ် ခွဲထုတ်ခြင်း"""
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        ~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2
    )

    h, w = thresh.shape
    # Horizontal & Vertical line kernels
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, w // 30), 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, h // 30)))

    horiz_lines = cv2.dilate(cv2.erode(thresh, horiz_kernel, iterations=1), horiz_kernel, iterations=2)
    vert_lines = cv2.dilate(cv2.erode(thresh, vert_kernel, iterations=1), vert_kernel, iterations=2)

    grid = cv2.bitwise_or(horiz_lines, vert_lines)

    # Find contours of grid cells
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Filter out tiny noise and full-page box
        if bw > 20 and bh > 15 and bw < w * 0.95 and bh < h * 0.95:
            boxes.append((x, y, bw, bh))

    if not boxes:
        return []

    # Group boxes into rows by y-center proximity
    boxes_sorted = sorted(boxes, key=lambda b: (b[1], b[0]))
    rows_grouped = []
    for b in boxes_sorted:
        x, y, bw, bh = b
        cy = y + bh / 2.0
        placed = False
        for grp in rows_grouped:
            gy_min = min(item[1] for item in grp)
            gy_max = max(item[1] + item[3] for item in grp)
            if gy_min <= cy <= gy_max:
                grp.append(b)
                placed = True
                break
        if not placed:
            rows_grouped.append([b])

    # Keep rows that have multiple columns (table rows) and sort left-to-right
    table_rows = []
    for grp in rows_grouped:
        grp_sorted = sorted(grp, key=lambda b: b[0])
        if len(grp_sorted) >= 6:
            table_rows.append(grp_sorted)

    return table_rows, gray

def ocr_table_rows(pil_img):
    extracted = extract_grid_cells(pil_img)
    if not extracted:
        return []
    table_rows, gray = extracted

    page_records = []
    for grp in table_rows:
        row_texts = []
        for (x, y, bw, bh) in grp:
            # Slight inward padding to avoid border lines
            pad_x = min(3, bw // 10)
            pad_y = min(3, bh // 10)
            crop = gray[max(0, y + pad_y):y + bh - pad_y, max(0, x + pad_x):x + bw - pad_x]
            if crop.size == 0:
                row_texts.append("")
                continue
            txt = pytesseract.image_to_string(crop, lang="mya", config="--psm 6")
            row_texts.append(clean_cell_text(txt))

        if is_header_row(row_texts):
            continue

        # Normalize to 11 columns
        if len(row_texts) < len(TARGET_COLUMNS):
            row_texts.extend([""] * (len(TARGET_COLUMNS) - len(row_texts)))
        elif len(row_texts) > len(TARGET_COLUMNS):
            row_texts = row_texts[:len(TARGET_COLUMNS)]

        if any(c != "" for c in row_texts):
            page_records.append(row_texts)

    return page_records

def process_dataframe(rows, apply_ffill=True):
    df = pd.DataFrame(rows, columns=TARGET_COLUMNS)
    if apply_ffill:
        for col in FFILL_COLS:
            df[col] = df[col].replace("", pd.NA).ffill().fillna("")

    road_col = TARGET_COLUMNS[6]
    acre_col = TARGET_COLUMNS[8]
    sqft_col = TARGET_COLUMNS[9]
    df = df[~((df[road_col] == "") & (df[acre_col] == "") & (df[sqft_col] == ""))]
    return df.reset_index(drop=True)

# ================= Streamlit UI =================
st.set_page_config(page_title="Myanmar Scanned Table PDF to CSV", layout="wide")
st.title("📄 မြန်မာ ဇယားကွက် PDF to CSV Converter (OpenCV + Tesseract OCR)")
st.markdown("External AI API မသုံးဘဲ ဇယားကွက်အကွက်လိုက် ခွဲထုတ်ပြီး မြန်မာ OCR (`mya`) ဖြင့် CSV ပြောင်းလဲပေးသည့် App ဖြစ်ပါသည်။")

with st.sidebar:
    st.header("⚙️ ဆက်တင်များ")
    dpi = st.select_slider("Image Resolution (DPI)", options=[200, 250, 300], value=250)
    apply_ffill = st.checkbox("Merged Cells များကို အပေါ်အတန်းအတိုင်း ဖြည့်ရန် (Forward-Fill)", value=True)
    start_page = st.number_input("စတင်မည့် စာမျက်နှာ (Start Page)", min_value=1, value=1)
    end_page = st.number_input("ပြီးဆုံးမည့် စာမျက်နှာ (End Page)", min_value=1, value=5)

uploaded_file = st.file_uploader("PDF ဖိုင်ကို ရွေးပါ", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    if st.button("🚀 CSV သို့ ပြောင်းလဲမည်"):
        with st.spinner("စာမျက်နှာများကို ပုံအဖြစ်ပြောင်းပြီး ဇယားကွက်များ ဖတ်နေပါသည်..."):
            try:
                images = convert_from_bytes(
                    pdf_bytes, first_page=start_page, last_page=end_page, dpi=dpi
                )
                all_rows = []
                progress = st.progress(0)
                for idx, img in enumerate(images):
                    all_rows.extend(ocr_table_rows(img))
                    progress.progress((idx + 1) / len(images))

                if not all_rows:
                    st.warning("ဇယားကွက် အကွက်များ ရှာမတွေ့ပါ။ DPI ကို ပြောင်းကြည့်ပါ သို့မဟုတ် စာမျက်နှာ ညှိကြည့်ပါ။")
                else:
                    df = process_dataframe(all_rows, apply_ffill=apply_ffill)
                    st.success(f"ပြီးစီးပါပြီ! ရရှိသော အတန်း (Rows): {len(df)}")
                    edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
                    csv_data = edited_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 CSV ဖိုင် ဒေါင်းလုဒ်ဆွဲရန်",
                        data=csv_data,
                        file_name=uploaded_file.name.replace(".pdf", "_converted.csv"),
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"အမှားအယွင်း ဖြစ်ပေါ်ခဲ့ပါသည်: {e}")
