import os
import streamlit as st
from dotenv import load_dotenv
from ddgs import DDGS
from google import genai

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

col1, col2, col3 = st.columns(3)
with col1:
    chemical = st.text_input("Chemical Name", placeholder="e.g., Acetone, Sulfuric Acid")
with col2:
    grade = st.selectbox("Grade", ["Any", "Lab / Analytical (AR)", "Industrial / Technical", "HPLC / Pharma"])
with col3:
    region = st.selectbox("Market / Currency", ["India (INR)", "Global (USD)"])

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

    prompt = f"""You are a chemical procurement assistant. Based ONLY on the live web search results below, organize buying options for:
- Chemical: {chemical}
- Grade: {grade}
- Quantity/Pack Size: {pack_size or 'Standard packs'}
- Target Market: {region}

Web Search Results:
{results_text}

Return your answer in this exact structure:
1. **Price Comparison Table**: Markdown table with columns: | Supplier / Website | Product & Grade | Pack Size | Price | Buy Link |
   (Put clickable Markdown links `[Visit](URL)` in the Buy Link column. If a price is not shown in the snippet, write `Check site`.)
2. **Best Value vs. Trusted Suppliers**: Briefly compare the options found.
3. **Buying & Compliance Check**: Note if business/lab ID or hazmat shipping typically applies."""

    client = genai.Client(api_key=api_key)
    with st.spinner("Building price comparison..."):
        errors = []
        for m in MODELS_TO_TRY:
            try:
                response = client.models.generate_content(model=m, contents=prompt)
                st.success(f"Comparison built using {m}")
                st.markdown(response.text)
                break
            except Exception as e:
                errors.append(f"{m}: {e}")
                continue
        else:
            st.error("All models failed. Here is why:")
            for err in errors:
                st.code(err)