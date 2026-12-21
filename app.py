import io
import re
import pandas as pd
import pdfplumber
import streamlit as st

EXPECTED_COLUMNS = [
    "စဉ်",
    "တိုင်းဒေသကြီး/ပြည်နယ်",
    "မြို့နယ်",
    "မြို့",
    "ရပ်ကွက်/ကျေးရွာ",
    "အမျိုးအစား",
    "လမ်း",
    "လမ်းအမည်သတ်မှတ်ချက်",
    "၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်ဧက သတ်မှတ်တန်ဖိုး",
    "၂၀၂၆-၂၀၂၇ ဘဏ္ဍာရေးနှစ်အတွက် တစ်စတုရန်းပေ သတ်မှတ်တန်ဖိုး",
    "မှတ်ချက်",
]

# မိမိစစ်ဆေးတွေ့ရှိသော မှားနေသောစာသား/အက္ခရာများကို မှန်ကန်သောစာသားဖြင့် အစားထိုးရန် Dictionary
# လိုအပ်သလို ထပ်တိုးထည့်သွင်းနိုင်ပါသည်
REPLACEMENTS = {
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    # နမူနာ အစားထိုးမှုများ (မိမိဒေတာအရ ထပ်တိုးပါ)
    "တိုင်းေဒသ\ue1b7ကီး/ ြပည်နယ်": "တိုင်းဒေသကြီး/ပြည်နယ်",
    "ရန်ကုန်တိုင်း ေဒသ\ue1b7ကီး": "ရန်ကုန်တိုင်းဒေသကြီး",
    "ရန်ကုန်တိုင်းေဒသ\ue1b7ကီး": "ရန်ကုန်တိုင်းဒေသကြီး",
    "\ue1b6မိ\ue2f1င်": "မြို့",
    "\ue1b6မ\ue2f1ိ\ue137": "မြို့",
}


def clean_myanmar_text(text: str) -> str:
    if text is None:
        return ""
    s = str(text)

    # 1. Dictionary ဖြင့် အစားထိုးခြင်း (အရှည်ဆုံး စာသားကို အရင်အစားထိုးရန် length အလိုက် စီသည်)
    for wrong, right in sorted(REPLACEMENTS.items(), key=lambda x: len(x[0]), reverse=True):
        s = s.replace(wrong, right)

    # 2. Line break နှင့် ပိုနေသော space များကို ညှိခြင်း
    s = s.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    s = re.sub(r"[ \t]+", " ", s).strip()

    # 3. ကွင်းစ/ကွင်းပိတ် ဘေးမှ ပိုနေသော space များ ညှိခြင်း
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)

    return s


def is_header_or_noise_row(row_values: list[str]) -> bool:
    joined = " ".join(row_values).strip()
    if not joined:
        return True

    noise_keywords = [
        "နောက်ဆက်တွဲ",
        "ဘဏ္ဍာရေးနှစ်",
        "မြေရောင်း/ဝယ်ခြင်းများအပေါ်",
        "အခွန်စည်းကြပ်ရန်",
        "နှုန်းထားများ",
        "တစ်ဧက သတ်မှတ်တန်ဖိုး",
        "တစ်စတုရန်းပေ သတ်မှတ်တန်ဖိုး",
    ]
    # စဉ် ကော်လံထဲတွင် ခေါင်းစဉ်စာသားရှည်များ ပါဝင်နေပါက ဖယ်ထုတ်ရန်
    first_col = row_values[0].strip() if row_values else ""
    if any(k in first_col for k in noise_keywords) and len(first_col) > 25:
        return True

    # ခေါင်းစဉ်တန်း ထပ်နေခြင်းကို ဖယ်ထုတ်ရန်
    if first_col == "စဉ်" and "တိုင်းဒေသကြီး/ပြည်နယ်" in joined:
        return True

    return False


def clean_dataframe(df: pd.DataFrame, fill_merged: bool = True) -> pd.DataFrame:
    df_clean = df.copy().fillna("")

    # Column နာမည်များကို သန့်စင်ခြင်း
    cleaned_cols = [clean_myanmar_text(c) for c in df_clean.columns]
    if len(cleaned_cols) == len(EXPECTED_COLUMNS):
        df_clean.columns = EXPECTED_COLUMNS
    else:
        df_clean.columns = cleaned_cols

    # Cell တစ်ခုချင်းစီကို သန့်စင်ခြင်း
    for col in df_clean.columns:
        df_clean[col] = df_clean[col].map(clean_myanmar_text)

    # Header / Noise row များ ဖယ်ရှားခြင်း
    keep_mask = [
        not is_header_or_noise_row(list(r))
        for r in df_clean.itertuples(index=False, name=None)
    ]
    df_clean = df_clean[keep_mask].reset_index(drop=True)

    # Merged cell များကို အပေါ်တန်ဖိုးဖြင့် ဖြည့်ခြင်း (လိုအပ်သော ကော်လံများအတွက်)
    if fill_merged and not df_clean.empty:
        ffill_cols = [
            c for c in ["စဉ်", "တိုင်းဒေသကြီး/ပြည်နယ်", "မြို့နယ်", "မြို့", "ရပ်ကွက်/ကျေးရွာ"]
            if c in df_clean.columns
        ]
        for c in ffill_cols:
            df_clean[c] = df_clean[c].replace("", pd.NA).ffill().fillna("")

    return df_clean


st.set_page_config(page_title="PDF Table to CSV Cleaner (No API)", layout="wide")
st.title("📄 PDF ဇယားမှ CSV ပြောင်းစက်နှင့် စာသားသန့်စင်စနစ် (API မလို)")
st.markdown(
    "Gemini API မသုံးဘဲ `pdfplumber` ဖြင့် ထုတ်ယူခြင်း (သို့မဟုတ်) ရှိပြီးသား CSV ဖိုင်ကို သန့်စင်ပြီး CSV ထုတ်ပေးပါသည်။"
)

mode = st.radio(
    "လုပ်ဆောင်မည့် နည်းလမ်းကို ရွေးပါ",
    ["PDF ဖိုင်မှ တိုက်ရိုက်ထုတ်ယူပြီး သန့်စင်မည်", "ရှိပြီးသား CSV ဖိုင်ကို သန့်စင်မည်"],
    horizontal=True,
)

fill_merged = st.checkbox(
    "ကွက်လပ်/ပေါင်းထားသော Cell များကို အပေါ်မှတန်ဖိုးဖြင့် ဖြည့်မည် (Forward Fill)",
    value=True,
)

if mode == "PDF ဖိုင်မှ တိုက်ရိုက်ထုတ်ယူပြီး သန့်စင်မည်":
    uploaded_pdf = st.file_uploader("PDF ဖိုင် တင်ပါ", type=["pdf"])
    if uploaded_pdf is not None:
        pdf_bytes = uploaded_pdf.read()
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            total_pages = len(pdf.pages)
            st.success(f"ဖိုင်တင်ပြီးပါပြီ။ စုစုပေါင်း စာမျက်နှာ: {total_pages}")

            col1, col2 = st.columns(2)
            with col1:
                start_page = st.number_input(
                    "စမည့် စာမျက်နှာ (Start Page)",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                )
            with col2:
                end_page = st.number_input(
                    "ဆုံးမည့် စာမျက်နှာ (End Page)",
                    min_value=start_page,
                    max_value=total_pages,
                    value=min(start_page + 10, total_pages),
                )

            if st.button("🚀 ထုတ်ယူပြီး CSV ပြောင်းမည်", type="primary"):
                extracted_rows = []
                progress_bar = st.progress(0)
                status_text = st.empty()

                pages_to_read = list(range(start_page - 1, end_page))
                total_to_read = len(pages_to_read)

                for idx, page_idx in enumerate(pages_to_read):
                    page_num = page_idx + 1
                    status_text.text(
                        f"စာမျက်နှာ {page_num} ကို ဖတ်နေပါသည်... ({idx + 1}/{total_to_read})"
                    )
                    page = pdf.pages[page_idx]
                    tables = page.extract_tables()

                    for table in tables:
                        for raw_row in table:
                            if not raw_row:
                                continue
                            row_vals = [
                                clean_myanmar_text(c) for c in raw_row
                            ]
                            if all(v == "" for v in row_vals):
                                continue
                            extracted_rows.append(row_vals)

                    progress_bar.progress((idx + 1) / total_to_read)

                if extracted_rows:
                    max_cols = max(len(r) for r in extracted_rows)
                    padded_rows = [
                        r + [""] * (max_cols - len(r)) for r in extracted_rows
                    ]
                    if max_cols == len(EXPECTED_COLUMNS):
                        raw_df = pd.DataFrame(padded_rows, columns=EXPECTED_COLUMNS)
                    else:
                        raw_df = pd.DataFrame(
                            padded_rows,
                            columns=[f"Column_{i+1}" for i in range(max_cols)],
                        )

                    final_df = clean_dataframe(raw_df, fill_merged=fill_merged)
                    status_text.success(
                        f"ပြီးစီးပါပြီ။ စုစုပေါင်း Row အရေအတွက်: {len(final_df)}"
                    )
                    st.dataframe(final_df, use_container_width=True)

                    csv_bytes = final_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 သန့်စင်ပြီး CSV ဖိုင် ဒေါင်းလုဒ်လုပ်မည်",
                        data=csv_bytes,
                        file_name=f"cleaned_p{start_page}_to_p{end_page}.csv",
                        mime="text/csv",
                    )
                else:
                    st.error("ဇယားအဖြစ် ထုတ်ယူနိုင်သော စာသားများ မတွေ့ရှိပါ။")

else:
    uploaded_csv = st.file_uploader("သန့်စင်လိုသော CSV ဖိုင် တင်ပါ", type=["csv"])
    if uploaded_csv is not None:
        raw_df = pd.read_csv(uploaded_csv, dtype=str).fillna("")
        st.info(f"CSV ဖိုင်ဖတ်ပြီးပါပြီ။ မူလ Row အရေအတွက်: {len(raw_df)}")

        if st.button("🧹 CSV စာသားများကို သန့်စင်မည်", type="primary"):
            final_df = clean_dataframe(raw_df, fill_merged=fill_merged)
            st.success(f"သန့်စင်ပြီးပါပြီ။ လက်ကျန် Row အရေအတွက်: {len(final_df)}")
            st.dataframe(final_df.head(100), use_container_width=True)

            csv_bytes = final_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 သန့်စင်ပြီး CSV ဖိုင် ဒေါင်းလုဒ်လုပ်မည်",
                data=csv_bytes,
                file_name="cleaned_output.csv",
                mime="text/csv",
            )
