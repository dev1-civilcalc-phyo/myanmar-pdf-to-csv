import streamlit as st
import pandas as pd
import pytesseract
from pytesseract import Output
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

def clean_text(text):
    if not text:
        return ""
    text = str(text).strip()
    text = re.sub(r'[|~_]+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def preprocess_for_ocr(pil_img):
    """OCR ပိုမိုကြည်လင်စေရန် Grayscale နှင့် Threshold ပြုလုပ်ခြင်း"""
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Denoising & soft sharpening via adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 11
    )
    return gray, thresh

def detect_vertical_column_boundaries(gray_img):
    """
    ဇယား၏ ဒေါင်လိုက်မျဉ်း (Vertical Lines) များကို ရှာဖွေပြီး
    Column 11 ခု၏ x-coordinate နယ်နိမိတ်များကို ထုတ်ယူခြင်း
    """
    h, w = gray_img.shape
    inv = cv2.adaptiveThreshold(
        ~gray_img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2
    )
    # Vertical lines only
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 4)))
    vert_lines = cv2.dilate(cv2.erode(inv, vert_kernel, iterations=1), vert_kernel, iterations=2)

    col_sum = np.sum(vert_lines > 0, axis=0)
    # Threshold: line must span at least 35% of image height
    line_xs = np.where(col_sum > h * 0.35)[0]

    # Cluster nearby x coordinates into single line centers
    boundaries = []
    if len(line_xs) > 0:
        cluster = [line_xs[0]]
        for x in line_xs[1:]:
            if x - cluster[-1] <= 12:
                cluster.append(x)
            else:
                boundaries.append(int(np.mean(cluster)))
                cluster = [x]
        boundaries.append(int(np.mean(cluster)))

    # If exact 12 boundaries (11 columns) are not found, fallback to proportional widths
    # based on standard YGN IRD table layout
    if len(boundaries) < 8:
        ratios = [0.06, 0.10, 0.21, 0.29, 0.32, 0.42, 0.47, 0.63, 0.69, 0.77, 0.85, 0.94]
        boundaries = [int(w * r) for r in ratios]

    return boundaries

def assign_column(x_center, boundaries):
    """x_center ကို အခြေခံပြီး မည်သည့် column index (0-10) ဖြစ်သည်ကို ဆုံးဖြတ်ခြင်း"""
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= x_center < boundaries[i + 1]:
            return min(i, len(TARGET_COLUMNS) - 1)
    if x_center < boundaries[0]:
        return 0
    return len(TARGET_COLUMNS) - 1

def is_header_or_footer(row_cells):
    """ဇယား Header နှင့် စာမျက်နှာအပေါ်/အောက်ရှိ noise စာသားများကို ဖယ်ထုတ်ခြင်း"""
    joined = " ".join(row_cells)
    header_keywords = ["တိုင်းဒေသကြီး/", "မြို့နယ်", "ရပ်ကွက်/ကျေးရွာ", "ဘဏ္ဍာရေးနှစ်", "သတ်မှတ်တန်ဖိုး", "လမ်းအမည်", "စတုရန်းပေ"]
    hit_count = sum(1 for kw in header_keywords if kw in joined)
    if hit_count >= 2:
        return True
    if "နောက်ဆက်တွဲ" in joined or "နှုန်းထားများ" in joined or "ဒုတိယခြောက်လပတ်" in joined:
        return True
    return False

def extract_rows_from_page(pil_img, y_tolerance=12, min_conf=25):
    gray, thresh = preprocess_for_ocr(pil_img)
    boundaries = detect_vertical_column_boundaries(gray)

    # Tesseract image_to_data for word-level coordinates
    data = pytesseract.image_to_data(
        thresh, lang="mya", config="--psm 6", output_type=Output.DICT
    )

    words = []
    n_boxes = len(data["text"])
    for i in range(n_boxes):
        txt = clean_text(data["text"][i])
        conf = int(data["conf"][i]) if str(data["conf"][i]).lstrip('-').isdigit() else -1
        if txt and conf >= min_conf:
            x = data["left"][i]
            y = data["top"][i]
            w = data["width"][i]
            h = data["height"][i]
            # Ignore text strictly outside the table horizontal bounds
            if x + w < boundaries[0] - 20 or x > boundaries[-1] + 20:
                continue
            words.append({
                "text": txt,
                "x_center": x + w / 2.0,
                "y_center": y + h / 2.0,
                "x": x,
                "y": y
            })

    if not words:
        return []

    # Sort top-to-bottom
    words.sort(key=lambda item: item["y_center"])

    # Group words into visual rows using y_tolerance
    row_groups = []
    for w_item in words:
        placed = False
        for grp in row_groups:
            avg_y = np.mean([it["y_center"] for it in grp])
            if abs(w_item["y_center"] - avg_y) <= y_tolerance:
                grp.append(w_item)
                placed = True
                break
        if not placed:
            row_groups.append([w_item])

    # Build 11-column records
    page_rows = []
    for grp in row_groups:
        grp.sort(key=lambda it: it["x"])
        row_cells = [""] * len(TARGET_COLUMNS)
        for it in grp:
            col_idx = assign_column(it["x_center"], boundaries)
            if row_cells[col_idx]:
                row_cells[col_idx] += " " + it["text"]
            else:
                row_cells[col_idx] = it["text"]

        row_cells = [clean_text(c) for c in row_cells]
        if is_header_or_footer(row_cells):
            continue

        # Must contain meaningful data
        if any(c != "" for c in row_cells):
            page_rows.append(row_cells)

    return page_rows

def process_dataframe(all_rows, apply_ffill=True):
    df = pd.DataFrame(all_rows, columns=TARGET_COLUMNS)
    if apply_ffill:
        for col in FFILL_COLS:
            df[col] = df[col].replace("", pd.NA).ffill().fillna("")

    # Remove rows where road, acre rate, and sqft rate are ALL empty
    road_col = TARGET_COLUMNS[6]
    acre_col = TARGET_COLUMNS[8]
    sqft_col = TARGET_COLUMNS[9]
    df = df[~((df[road_col] == "") & (df[acre_col] == "") & (df[sqft_col] == ""))]
    return df.reset_index(drop=True)

# ================= Streamlit UI =================
st.set_page_config(page_title="Myanmar PDF to CSV (Coordinate-based OCR)", layout="wide")
st.title("📄 မြန်မာ ဇယားကွက် PDF to CSV Converter (v2 - Coordinate Alignment)")
st.markdown("`image_to_data` coordinate များနှင့် OpenCV vertical line detection ကို အသုံးပြုပြီး Column ၁၁ ခုအလိုက် တိကျစွာ ခွဲထုတ်ပေးသည့် ဗားရှင်းဖြစ်ပါသည်။")

with st.sidebar:
    st.header("⚙️ ဆက်တင်များ")
    dpi = st.select_slider("Image Resolution (DPI)", options=[200, 250, 300], value=300)
    y_tol = st.slider("Row Y-Tolerance (px)", min_value=6, max_value=24, value=12)
    min_conf = st.slider("OCR Min Confidence", min_value=0, max_value=60, value=25)
    apply_ffill = st.checkbox("Merged Cells များကို Forward-Fill လုပ်ရန်", value=True)
    start_page = st.number_input("စတင်မည့် စာမျက်နှာ (Start Page)", min_value=1, value=1)
    end_page = st.number_input("ပြီးဆုံးမည့် စာမျက်နှာ (End Page)", min_value=1, value=3)

uploaded_file = st.file_uploader("PDF ဖိုင်ကို ရွေးပါ", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    if st.button("🚀 CSV သို့ ပြောင်းလဲမည်"):
        with st.spinner("စာမျက်နှာများကို ဖတ်ယူပြီး Coordinate အလိုက် စီစဉ်နေပါသည်..."):
            try:
                images = convert_from_bytes(
                    pdf_bytes, first_page=start_page, last_page=end_page, dpi=dpi
                )
                all_rows = []
                progress = st.progress(0)
                for idx, img in enumerate(images):
                    all_rows.extend(extract_rows_from_page(img, y_tolerance=y_tol, min_conf=min_conf))
                    progress.progress((idx + 1) / len(images))

                if not all_rows:
                    st.warning("အချက်အလက်များ ရှာမတွေ့ပါ။ `OCR Min Confidence` ကို လျှော့ကြည့်ပါ သို့မဟုတ် `DPI` ကို 300 ထားကြည့်ပါ။")
                else:
                    df = process_dataframe(all_rows, apply_ffill=apply_ffill)
                    st.success(f"ပြီးစီးပါပြီ! ရရှိသော အတန်း (Rows): {len(df)}")
                    edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
                    csv_data = edited_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 CSV ဖိုင် ဒေါင်းလုဒ်ဆွဲရန်",
                        data=csv_data,
                        file_name=uploaded_file.name.replace(".pdf", "_v2_converted.csv"),
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"အမှားအယွင်း ဖြစ်ပေါ်ခဲ့ပါသည်: {e}")
