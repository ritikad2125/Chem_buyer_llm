import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from ddgs import DDGS
from pydantic import BaseModel
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="Chemical Price & Supplier Finder", layout="wide")
st.title("Chemical Supplier & Price Comparison AI")

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
]

class SupplierOption(BaseModel):
    supplier: str
    product_name: str
    grade: str
    pack_quantity: float
    pack_unit: str
    price: float | None
    currency: str
    buy_url: str

class ComparisonReport(BaseModel):
    cas_number: str
    options: list[SupplierOption]
    recommendation: str
    compliance_note: str

def normalize_unit_price(price: float | None, qty: float, unit: str) -> float | None:
    if price is None or qty <= 0:
        return None
    u = unit.strip().lower()
    if u in ("ml", "milliliter", "milliliters"):
        return round(price / (qty / 1000.0), 2)
    if u in ("g", "gm", "gram", "grams"):
        return round(price / (qty / 1000.0), 2)
    if u in ("l", "liter", "liters", "kg", "kilogram", "kilograms"):
        return round(price / qty, 2)
    return None

col1, col2, col3, col4 = st.columns(4)
with col1:
    chemical = st.text_input("Chemical Name", placeholder="e.g., Acetone, Sulfuric Acid")
with col2:
    grade = st.selectbox("Grade", ["Any", "Lab / Analytical (AR)", "Industrial / Technical", "HPLC / Pharma"])
with col3:
    region = st.selectbox("Market / Currency", ["India (INR)", "Global (USD)"])
with col4:
    language = st.selectbox("Summary Language", ["English", "Hinglish"])

pack_size = st.text_input("Preferred Quantity / Pack Size (optional)", placeholder="e.g., 500 mL, 2.5 L, 25 kg")

if st.button("Find Buying Options & Compare Prices") and chemical:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("GEMINI_API_KEY not found in .env file.")
        st.stop()

    query = f"buy {chemical} {grade if grade != 'Any' else ''} {pack_size} price {region}"
    with st.spinner(f"Searching live suppliers for {chemical}..."):
        search_results = DDGS().text(query, max_results=10)

    if not search_results:
        st.warning("No supplier results found. Try simplifying the chemical name.")
        st.stop()

    results_text = "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}"
        for r in search_results
    )

    prompt = f"""Extract chemical buying options ONLY from the web search results below.
- Chemical: {chemical}
- Target Grade: {grade}
- Target Market: {region}
- Write 'recommendation' and 'compliance_note' in {language}.
- For pack_unit use only one of: mL, L, g, kg.
- If a price is not visible in the snippet, set price to null.

Web Search Results:
{results_text}"""

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ComparisonReport,
    )

    with st.spinner("Extracting prices and normalizing units..."):
        errors = []
        for m in MODELS_TO_TRY:
            try:
                response = client.models.generate_content(model=m, contents=prompt, config=config)
                report = ComparisonReport.model_validate_json(response.text)

                st.success(f"CAS: {report.cas_number} | Built using {m}")

                rows = []
                for opt in report.options:
                    unit_price = normalize_unit_price(opt.price, opt.pack_quantity, opt.pack_unit)
                    rows.append({
                        "Supplier": opt.supplier,
                        "Product": opt.product_name,
                        "Grade": opt.grade,
                        "Pack": f"{opt.pack_quantity} {opt.pack_unit}",
                        "Price": f"{opt.currency} {opt.price}" if opt.price else "Check site",
                        "Per L / kg": unit_price,
                        "Buy Link": opt.buy_url,
                    })

                df = pd.DataFrame(rows)
                st.dataframe(
                    df,
                    use_container_width=True,
                    column_config={"Buy Link": st.column_config.LinkColumn("Buy Link")},
                )
                st.download_button(
                    "Download Comparison (CSV)",
                    df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{chemical.lower().replace(' ', '_')}_prices.csv",
                    mime="text/csv",
                )
                st.subheader("Recommendation")
                st.write(report.recommendation)
                st.info(f"**Compliance & Shipping:** {report.compliance_note}")
                break
            except Exception as e:
                errors.append(f"{m}: {e}")
                continue
        else:
            st.error("All models failed:")
            for err in errors:
                st.code(err)