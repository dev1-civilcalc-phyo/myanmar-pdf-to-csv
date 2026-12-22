import re
import cv2
import numpy as np
import pandas as pd
import pytesseract
from pdf2image import convert_from_bytes, pdfinfo_from_bytes
from PIL import Image
from pytesseract import Output
import streamlit as st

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
    "မှတ်ချက် (Remark)",
]

FFILL_COLS = [
    "စဉ် (Serial no.)",
    "တိုင်းဒေသကြီး/ပြည်နယ် (Region/State)",
    "မြို့နယ် (Township)",
    "မြို့ (City/Sub-township)",
    "ရပ်ကွက်/ကျေးရွာ (Ward/Village)",
    "အမျိုးအစား (Category/Type)",
]

DEFAULT_RATIOS = [
    0.06, 0.10, 0.21, 0.29, 0.32, 0.42, 0.47, 0.63, 0.69, 0.77, 0.85, 0.94
]


def clean_text(text):
    if text is None:
        return ""
    s = str(text).strip()
    s = re.sub(r"[|~_]+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def preprocess_for_ocr(pil_img: Image.Image):
    """OCR ပိုမိုကြည်လင်စေရန် Grayscale နှင့် Adaptive Threshold ပြုလုပ်ခြင်း"""
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=7)
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,
        11,
    )
    return gray, thresh


def normalize_boundaries_to_12(raw_boundaries, img_width):
    """Column 11 ခုအတွက် နယ်နိမိတ် 12 ခု ရရှိအောင် ညှိနှိုင်းခြင်း"""
    fallback = [int(img_width * r) for r in DEFAULT_RATIOS]
    if not raw_boundaries or len(raw_boundaries) < 6:
        return fallback

    b = sorted(raw_boundaries)
    if len(b) == 12:
        return b

    if len(b) > 12:
        # Keep evenly spaced / outer boundaries plus strongest interior ones
        # Simplify by keeping first, last, and selecting 10 interior boundaries closest to fallback
        interior = b[1:-1]
        target_interior = fallback[1:-1]
        selected = []
        used_idx = set()
        for t in target_interior:
            best_i = min(
                range(len(interior)),
                key=lambda i: abs(interior[i] - t) if i not in used_idx else 10**9,
            )
            used_idx.add(best_i)
            selected.append(interior[best_i])
        return sorted([b[0]] + selected + [b[-1]])

    # len(b) < 12: interpolate missing boundaries between existing ones
    result = list(b)
    while len(result) < 12:
        result.sort()
        # Find largest gap
        gaps = [(result[i + 1] - result[i], i) for i in range(len(result) - 1)]
        _, max_idx = max(gaps)
        mid = int((result[max_idx] + result[max_idx + 1]) / 2)
        result.insert(max_idx + 1, mid)
    return sorted(result)


def detect_vertical_column_boundaries(gray_img):
    """
    ဇယား၏ ဒေါင်လိုက်မျဉ်း (Vertical Lines) များကို ရှာဖွေပြီး
    Column 11 ခု၏ x-coordinate နယ်နိမိတ် 12 ခုကို ထုတ်ယူခြင်း
    """
    h, w = gray_img.shape
    inv = cv2.adaptiveThreshold(
        255 - gray_img,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        15,
        -2,
    )
    kernel_len = max(25, h // 5)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_len))
    vert_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vert_kernel, iterations=1)
    vert_lines = cv2.dilate(vert_lines, np.ones((3, 1), np.uint8), iterations=1)

    col_sum = np.sum(vert_lines > 0, axis=0)
    line_xs = np.where(col_sum > h * 0.25)[0]

    raw_boundaries = []
    if len(line_xs) > 0:
        cluster = [int(line_xs[0])]
        for x in line_xs[1:]:
            x = int(x)
            if x - cluster[-1] <= 15:
                cluster.append(x)
            else:
                raw_boundaries.append(int(np.mean(cluster)))
                cluster = [x]
        raw_boundaries.append(int(np.mean(cluster)))

    return normalize_boundaries_to_12(raw_boundaries, w)


def draw_boundaries_preview(pil_img: Image.Image, boundaries):
    """Detected vertical column boundaries များကို ပုံပေါ်တွင် ဆွဲပြခြင်း"""
    vis = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, _, _ = vis.shape
    for idx, x in enumerate(boundaries):
        cv2.line(vis, (x, 0), (x, h), (0, 0, 255), 2)
        cv2.putText(
            vis,
            str(idx),
            (max(2, x + 3), 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
        )
    return Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))


def assign_column(x_center, boundaries):
    """x_center ကို အခြေခံပြီး Column index (0-10) ကို ဆုံးဖြတ်ခြင်း"""
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= x_center < boundaries[i + 1]:
            return i
    if x_center < boundaries[0]:
        return 0
    return len(TARGET_COLUMNS) - 1


def is_header_or_footer(row_cells):
    """ဇယား Header နှင့် စာမျက်နှာ အပေါ်/အောက်ရှိ noise စာသားများကို ဖယ်ထုတ်ခြင်း"""
    joined = " ".join(row_cells)
    header_keywords = [
        "တိုင်းဒေသကြီး/",
        "မြို့နယ်",
        "ရပ်ကွက်/ကျေးရွာ",
        "ဘဏ္ဍာရေးနှစ်",
        "သတ်မှတ်တန်ဖိုး",
        "လမ်းအမည်",
        "စတုရန်းပေ",
    ]
    hit_count = sum(1 for kw in header_keywords if kw in joined)
    if hit_count >= 2:
        return True
    if any(k in joined for k in ["နောက်ဆက်တွဲ", "နှုန်းထားများ", "ဒုတိယခြောက်လပတ်"]):
        return True
    return False


def extract_rows_from_page(pil_img, y_tolerance=12, min_conf=25):
    gray, thresh = preprocess_for_ocr(pil_img)
    boundaries = detect_vertical_column_boundaries(gray)

    data = pytesseract.image_to_data(
        thresh,
        lang="mya",
        config="--oem 3 --psm 6",
        output_type=Output.DICT,
    )

    words = []
    n_boxes = len(data["text"])
    for i in range(n_boxes):
        txt = clean_text(data["text"][i])
        conf_raw = str(data["conf"][i]).strip()
        try:
            conf = float(conf_raw)
        except ValueError:
            conf = -1.0

        if txt and conf >= min_conf:
            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])
            if x + w < boundaries[0] - 25 or x > boundaries[-1] + 25:
                continue
            words.append(
                {
                    "text": txt,
                    "x_center": x + w / 2.0,
                    "y_center": y + h / 2.0,
                    "x": x,
                    "y": y,
                }
            )

    if not words:
        return []

    words.sort(key=lambda item: (item["y_center"], item["x"]))

    # Group words into visual rows using anchor y to avoid vertical drift
    row_groups = []
    for w_item in words:
        placed = False
        for grp in row_groups:
            anchor_y = grp["anchor_y"]
            if abs(w_item["y_center"] - anchor_y) <= y_tolerance:
                grp["items"].append(w_item)
                placed = True
                break
        if not placed:
            row_groups.append({"anchor_y": w_item["y_center"], "items": [w_item]})

    page_rows = []
    for grp in row_groups:
        items = sorted(grp["items"], key=lambda it: it["x"])
        row_cells = [""] * len(TARGET_COLUMNS)
        for it in items:
            col_idx = assign_column(it["x_center"], boundaries)
            if row_cells[col_idx]:
                row_cells[col_idx] += " " + it["text"]
            else:
                row_cells[col_idx] = it["text"]

        row_cells = [clean_text(c) for c in row_cells]
        if is_header_or_footer(row_cells):
            continue

        if any(c != "" for c in row_cells):
            page_rows.append(row_cells)

    return page_rows


def process_dataframe(all_rows, apply_ffill=True):
    df = pd.DataFrame(all_rows, columns=TARGET_COLUMNS)
    if apply_ffill:
        for col in FFILL_COLS:
            df[col] = df[col].replace("", pd.NA).ffill().fillna("")

    road_col = TARGET_COLUMNS[6]
    acre_col = TARGET_COLUMNS[8]
    sqft_col = TARGET_COLUMNS[9]
    df = df[
        ~((df[road_col] == "") & (df[acre_col] == "") & (df[sqft_col] == ""))
    ]
    return df.reset_index(drop=True)


# ================= Streamlit UI =================
st.set_page_config(
    page_title="Myanmar PDF to CSV (Coordinate-based OCR)", layout="wide"
)
st.title("📄 မြန်မာ ဇယားကွက် PDF to CSV Converter (v2.1)")
st.markdown(
    "`image_to_data` coordinate များနှင့် OpenCV vertical line detection ကို အသုံးပြုပြီး "
    "Column ၁၁ ခုအလိုက် ခွဲထုတ်ပေးသည့် Streamlit App ဖြစ်ပါသည်။"
)

with st.sidebar:
    st.header("⚙️ ဆက်တင်များ")
    dpi = st.select_slider("Image Resolution (DPI)", options=[200, 250, 300], value=300)
    y_tol = st.slider("Row Y-Tolerance (px)", min_value=6, max_value=24, value=12)
    min_conf = st.slider("OCR Min Confidence", min_value=0, max_value=60, value=25)
    apply_ffill = st.checkbox(
        "Merged Cells များကို Forward-Fill လုပ်ရန်", value=True
    )
    show_line_preview = st.checkbox(
        "Column နယ်နိမိတ်မျဉ်းများ (Vertical Lines) ကို ပုံဖြင့် စစ်ဆေးရန်",
        value=False,
    )
    start_page = st.number_input("စတင်မည့် စာမျက်နှာ (Start Page)", min_value=1, value=1)
    end_page = st.number_input("ပြီးဆုံးမည့် စာမျက်နှာ (End Page)", min_value=1, value=3)

uploaded_file = st.file_uploader("PDF ဖိုင်ကို ရွေးပါ", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    try:
        info = pdfinfo_from_bytes(pdf_bytes)
        total_pages = int(info.get("Pages", 0))
        if total_pages > 0:
            st.caption(f"စုစုပေါင်း စာမျက်နှာ: **{total_pages}** หน้า")
    except Exception:
        total_pages = None

    if start_page > end_page:
        st.error("စတင်မည့် စာမျက်နှာ (Start Page) သည် ပြီးဆုံးမည့် စာမျက်နှာ (End Page) ထက် ကျော်လွန်နေပါသည်။")
    elif total_pages and end_page > total_pages:
        st.warning(f"ပြီးဆုံးမည့် စာမျက်နှာ ({end_page}) သည် စုစုပေါင်း စာမျက်နှာ ({total_pages}) ထက် ကျော်လွန်နေပါသည်။")
    else:
        if st.button("🚀 CSV သို့ ပြောင်းလဲမည်"):
            with st.spinner("စာမျက်နှာများကို ဖတ်ယူပြီး Coordinate အလိုက် စီစဉ်နေပါသည်..."):
                try:
                    images = convert_from_bytes(
                        pdf_bytes,
                        first_page=int(start_page),
                        last_page=int(end_page),
                        dpi=dpi,
                    )

                    if show_line_preview and images:
                        g_first, _ = preprocess_for_ocr(images[0])
                        b_first = detect_vertical_column_boundaries(g_first)
                        st.image(
                            draw_boundaries_preview(images[0], b_first),
                            caption=f"Page {int(start_page)} - Detected Column Boundaries (0 to 11)",
                            use_container_width=True,
                        )

                    all_rows = []
                    progress = st.progress(0)
                    for idx, img in enumerate(images):
                        all_rows.extend(
                            extract_rows_from_page(
                                img, y_tolerance=y_tol, min_conf=min_conf
                            )
                        )
                        progress.progress((idx + 1) / len(images))

                    if not all_rows:
                        st.warning(
                            "အချက်အလက်များ ရှာမတွေ့ပါ။ `OCR Min Confidence` ကို လျှော့ကြည့်ပါ "
                            "သို့မဟုတ် `DPI` ကို 300 ထားကြည့်ပါ။"
                        )
                    else:
                        df = process_dataframe(all_rows, apply_ffill=apply_ffill)
                        st.success(f"ပြီးစီးပါပြီ! ရရှိသော အတန်း (Rows): {len(df)}")
                        edited_df = st.data_editor(
                            df, num_rows="dynamic", use_container_width=True
                        )
                        csv_data = edited_df.to_csv(index=False).encode("utf-8-sig")
                        out_name = re.sub(
                            r"\.pdf$",
                            "_v2_converted.csv",
                            uploaded_file.name,
                            flags=re.IGNORECASE,
                        )
                        st.download_button(
                            label="📥 CSV ဖိုင် ဒေါင်းလုဒ်ဆွဲရန်",
                            data=csv_data,
                            file_name=out_name,
                            mime="text/csv",
                        )
                except Exception as e:
                    st.error(f"အမှားအယွင်း ဖြစ်ပေါ်ခဲ့ပါသည်: {e}")
