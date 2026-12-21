import streamlit as st
import pdfplumber
import pandas as pd
import io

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

st.set_page_config(page_title="PDF Table to CSV (No API)", layout="wide")
st.title("📄 PDF ဇယားမှ CSV ပြောင်းစက် (API မလို)")
st.markdown("`pdfplumber` ကို အသုံးပြု၍ PDF ဇယားများကို ထုတ်ယူပြီး CSV အဖြစ် သိမ်းဆည်းပေးပါသည်။")

uploaded_file = st.file_uploader("PDF ဖိုင် တင်ပါ", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()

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

        fill_merged = st.checkbox(
            "ကွက်လပ်/ပေါင်းထားသော Cell များကို အပေါ်မှတန်ဖိုးဖြင့် ဖြည့်မည် (Forward Fill)",
            value=True,
        )

        if st.button("🚀 CSV သို့ ပြောင်းလဲမည်", type="primary"):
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
                        cleaned_row = [
                            (cell.replace("\n", " ").strip() if cell else "")
                            for cell in raw_row
                        ]
                        # Skip completely empty rows
                        if all(c == "" for c in cleaned_row):
                            continue
                        # Skip repeated header rows if present
                        if cleaned_row[0] == "စဉ်":
                            continue
                        extracted_rows.append(cleaned_row)

                progress_bar.progress((idx + 1) / total_to_read)

            if extracted_rows:
                max_cols = max(len(r) for r in extracted_rows)
                if max_cols == len(EXPECTED_COLUMNS):
                    df = pd.DataFrame(extracted_rows, columns=EXPECTED_COLUMNS)
                else:
                    st.warning(
                        f"ဇယားကော်လံ အရေအတွက် ({max_cols}) သည် သတ်မှတ်ထားသော ({len(EXPECTED_COLUMNS)}) နှင့် မတူညီသဖြင့် Column_1, Column_2... ဖြင့် ထုတ်ပေးထားပါသည်။"
                    )
                    cols = [f"Column_{i+1}" for i in range(max_cols)]
                    df = pd.DataFrame(extracted_rows, columns=cols)

                if fill_merged:
                    # Replace empty strings with NaN, forward-fill key columns, then restore empty strings
                    df_ffill = df.replace("", pd.NA).ffill()
                    df = df_ffill.fillna("")

                status_text.success(
                    f"ပြီးစီးပါပြီ။ စုစုပေါင်း Row အရေအတွက်: {len(df)}"
                )
                st.dataframe(df, use_container_width=True)

                csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 CSV ဖိုင် ဒေါင်းလုဒ်လုပ်မည်",
                    data=csv_bytes,
                    file_name=f"tables_p{start_page}_to_p{end_page}.csv",
                    mime="text/csv",
                )
            else:
                st.error(
                    "ဤစာမျက်နှာများတွင် ဇယား (Table) အဖြစ် ထုတ်ယူနိုင်သော စာသားများ မတွေ့ရှိပါ။ (Scan ဖတ်ထားသော ပုံ PDF ဖြစ်နိုင်ပါသည်။)"
                )
