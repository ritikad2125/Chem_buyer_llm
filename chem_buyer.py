import io
import os
import time
import urllib.parse
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from ddgs import DDGS
from pydantic import BaseModel
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="MyChem Buyer AI — Global", page_icon="⚗️", layout="wide")

st.markdown(
    """
    <style>
    .hero-box {
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 { margin: 0; font-size: 2rem; color: #ffffff; }
    .hero-box p { margin: 0.35rem 0 0; color: #cbd5e1; font-size: 0.98rem; }
    </style>
    <div class="hero-box">
        <h1>⚗️ MyChem Buyer AI — Global & India</h1>
        <p>Search by ChemDraw/handwritten structure, SMILES, name, or upload a batch Excel/CSV BOM for instant multi-supplier quotes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
]

class IdentifiedMolecule(BaseModel):
    common_name: str
    iupac_name: str
    smiles: str
    confidence: str
    reading_notes: str

class SupplierOption(BaseModel):
    supplier: str
    region: str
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

def fetch_pubchem_data(identifier: str, by: str = "name") -> dict | None:
    encoded = urllib.parse.quote(identifier.strip(), safe="")
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{by}/{encoded}"
        "/property/MolecularFormula,MolecularWeight,CanonicalSMILES,IUPACName/JSON"
    )
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            return None
        props = r.json()["PropertyTable"]["Properties"][0]
        cid = props["CID"]
        return {
            "cid": cid,
            "formula": props.get("MolecularFormula", "—"),
            "weight": props.get("MolecularWeight", "—"),
            "smiles": props.get("CanonicalSMILES", "—"),
            "iupac": props.get("IUPACName", "—"),
            "img_url": f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/PNG?image_size=large",
        }
    except Exception:
        return None

def to_usd_and_inr(price: float | None, currency: str, usd_to_inr: float) -> tuple[float | None, float | None]:
    if price is None:
        return None, None
    c = currency.strip().upper()
    rates_to_usd = {"USD": 1.0, "INR": 1.0 / usd_to_inr, "EUR": 1.08, "GBP": 1.27}
    usd = price * rates_to_usd.get(c, 1.0)
    return round(usd, 2), round(usd * usd_to_inr, 2)

def normalize_unit_price(price: float | None, qty: float, unit: str) -> float | None:
    if price is None or qty <= 0:
        return None
    u = unit.strip().lower()
    if u in ("ml", "milliliter", "milliliters", "g", "gm", "gram", "grams"):
        return round(price / (qty / 1000.0), 2)
    if u in ("l", "liter", "liters", "kg", "kilogram", "kilograms"):
        return round(price / qty, 2)
    return None

def call_gemini_json(client: genai.Client, contents, schema):
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
    )
    errors = []
    for m in MODELS_TO_TRY:
        try:
            resp = client.models.generate_content(model=m, contents=contents, config=config)
            return schema.model_validate_json(resp.text), m
        except Exception as e:
            errors.append(f"{m}: {e}")
    raise RuntimeError("\n".join(errors))

def search_suppliers(chemical_name: str, grade: str, pack_size: str, market_scope: str, max_per_query: int = 5):
    ddgs = DDGS()
    queries = [f"buy {chemical_name} {grade if grade != 'Any' else ''} {pack_size} price"]
    if market_scope in ("Both India & Global", "India Only"):
        queries.append(f"{chemical_name} price site:indiamart.com OR site:labfriend.co.in OR site:amazon.in")
        queries.append(f"{chemical_name} price \"Pure Chemicals\" OR \"Kemarc\" OR site:lobachemie.com")
    if market_scope in ("Both India & Global", "Global (US / EU / JP)"):
        queries.append(f"{chemical_name} price site:sigmaaldrich.com OR site:fishersci.com OR site:tcichemicals.com")

    all_results, seen_urls = [], set()
    for q in queries:
        try:
            for r in ddgs.text(q, max_results=max_per_query):
                if r["href"] not in seen_urls:
                    seen_urls.add(r["href"])
                    all_results.append(r)
        except Exception:
            continue
    return all_results

# --- SIDEBAR ---
with st.sidebar:
    st.header("Global Settings")
    market_scope = st.selectbox("Suppliers to Search", ["Both India & Global", "India Only", "Global (US / EU / JP)"])
    language = st.selectbox("Summary Language", ["English", "Hinglish"])
    usd_to_inr = st.number_input("USD → INR Rate", value=84.5, step=0.5)

tab_single, tab_batch = st.tabs(["🔬 Single Molecule Search", "📊 Batch BOM Uploader (Excel / CSV)"])

# ================= TAB 1: SINGLE MOLECULE =================
with tab_single:
    input_mode = st.radio(
        "Search By",
        ["ChemDraw / Handwritten Image", "Chemical Name", "SMILES Structure"],
        horizontal=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        grade = st.selectbox("Grade", ["Any", "Lab / Analytical (AR)", "Industrial / Technical", "HPLC / Pharma"])
    with c2:
        pack_size = st.text_input("Pack Size (optional)", placeholder="e.g., 500 mL, 2.5 L, 25 kg")

    chemical_query, smiles_query, uploaded_img = "", "", None
    if input_mode == "Chemical Name":
        chemical_query = st.text_input("Enter Chemical Name", placeholder="e.g., Acetone, Aspirin, Benzaldehyde")
    elif input_mode == "SMILES Structure":
        smiles_query = st.text_input("Paste SMILES String", placeholder="e.g., CC(=O)C or O=Cc1ccccc1")
    else:
        uploaded_img = st.file_uploader("Upload ChemDraw, Handwritten Sketch, or Photo", type=["png", "jpg", "jpeg"])
        if uploaded_img:
            st.image(uploaded_img, caption="Uploaded Structure", width=260)

    if st.button("🔬 Identify Structure & Search Suppliers", type="primary"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            st.error("GEMINI_API_KEY missing.")
            st.stop()

        client = genai.Client(api_key=api_key)
        pubchem, mol_info = None, None
        search_name = chemical_query.strip()

        with st.spinner("Reading molecular structure..."):
            if input_mode == "ChemDraw / Handwritten Image" and uploaded_img:
                pil_img = Image.open(uploaded_img)
                vision_prompt = (
                    "You are an expert organic chemist. Read the chemical structure in this image "
                    "(ChemDraw, handwritten sketch, or crop). Expand abbreviations (Me, Et, Ph, Boc, OAc). "
                    "Return common_name, iupac_name, canonical SMILES, confidence (High/Medium/Low), and reading_notes."
                )
                mol_info, _ = call_gemini_json(client, [vision_prompt, pil_img], IdentifiedMolecule)
                search_name = mol_info.common_name
                pubchem = fetch_pubchem_data(mol_info.common_name, by="name") or fetch_pubchem_data(mol_info.smiles, by="smiles")
            elif input_mode == "SMILES Structure" and smiles_query:
                pubchem = fetch_pubchem_data(smiles_query, by="smiles")
                search_name = pubchem["iupac"] if pubchem else smiles_query
            elif chemical_query:
                pubchem = fetch_pubchem_data(chemical_query, by="name")

        if not search_name:
            st.warning("Please enter a chemical name, SMILES, or upload an image.")
            st.stop()

        with st.spinner(f"Searching suppliers for {search_name}..."):
            all_results = search_suppliers(search_name, grade, pack_size, market_scope)

        if not all_results:
            st.warning("No supplier listings returned right now. Try again in a few seconds.")
            st.stop()

        results_text = "\n\n".join(
            f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}" for r in all_results[:20]
        )
        prompt = f"""Extract chemical buying options ONLY from the search results below for {search_name} (Grade: {grade}, Scope: {market_scope}).
Write 'recommendation' and 'compliance_note' in {language}.
Set 'region' to 'India' or 'Global'. Set 'currency' to 'INR', 'USD', 'EUR', or 'GBP'. Set price to null if missing.
For 'pack_unit', use only: mL, L, g, kg.

{results_text}"""

        with st.spinner("Comparing prices across currencies..."):
            report, used_model = call_gemini_json(client, prompt, ComparisonReport)

        rows = []
        for opt in report.options:
            usd, inr = to_usd_and_inr(opt.price, opt.currency, usd_to_inr)
            rows.append({
                "Supplier": opt.supplier,
                "Region": opt.region,
                "Product": opt.product_name,
                "Grade": opt.grade,
                "Pack": f"{opt.pack_quantity} {opt.pack_unit}",
                "Listed Price": f"{opt.currency} {opt.price}" if opt.price else "Check site",
                "Approx USD ($)": usd,
                "Approx INR (₹)": inr,
                "₹ / L or kg": normalize_unit_price(inr, opt.pack_quantity, opt.pack_unit),
                "Buy Link": opt.buy_url,
            })
        df = pd.DataFrame(rows)
        valid_inr = df["₹ / L or kg"].dropna()
        cheapest_str = f"₹{valid_inr.min():,.0f}" if not valid_inr.empty else "See links"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Compound", search_name.title())
        m2.metric("CAS Number", report.cas_number)
        m3.metric("Formula / MW", f"{pubchem['formula']} ({pubchem['weight']} g/mol)" if pubchem else "—")
        m4.metric("Lowest Unit Price", cheapest_str)

        left_col, right_col = st.columns([1, 2.3])
        with left_col:
            st.subheader("2D Molecular Structure")
            if pubchem:
                st.image(pubchem["img_url"], caption=f"PubChem CID: {pubchem['cid']}", use_container_width=True)
                st.code(pubchem["smiles"], language="text")
            q_enc = urllib.parse.quote_plus(search_name)
            st.markdown(
                f"[IndiaMART](https://dir.indiamart.com/search.mp?ss={q_enc}) · "
                f"[Sigma-Aldrich](https://www.sigmaaldrich.com/IN/en/search/{q_enc}?focus=products&page=1&perpage=30&sort=relevance&term={q_enc}&type=product) · "
                f"[Fisher](https://www.fishersci.com/us/en/catalog/search/products?keyword={q_enc}) · "
                f"[TCI](https://www.tcichemicals.com/IN/en/search/?text={q_enc})"
            )
        with right_col:
            st.subheader(f"Supplier Comparison (via {used_model})")
            st.dataframe(df, use_container_width=True, column_config={"Buy Link": st.column_config.LinkColumn("Buy Link")})
            st.write(report.recommendation)
            st.info(f"**Compliance:** {report.compliance_note}")

# ================= TAB 2: BATCH EXCEL / CSV BOM =================
with tab_batch:
    st.subheader("Upload Bill of Materials (BOM)")
    sample_bom = pd.DataFrame([
        {"Chemical": "Acetone", "Grade": "Lab / Analytical (AR)", "Pack_Size": "2.5 L"},
        {"Chemical": "Methanol", "Grade": "HPLC / Pharma", "Pack_Size": "2.5 L"},
        {"Chemical": "Sulfuric Acid", "Grade": "Lab / Analytical (AR)", "Pack_Size": "500 mL"},
    ])
    st.download_button(
        "⬇️ Download Sample BOM Template (CSV)",
        sample_bom.to_csv(index=False).encode("utf-8"),
        file_name="sample_chemical_bom.csv",
        mime="text/csv",
    )

    bom_file = st.file_uploader("Upload your BOM (.xlsx or .csv)", type=["xlsx", "csv"])
    if bom_file:
        bom_df = pd.read_csv(bom_file) if bom_file.name.endswith(".csv") else pd.read_excel(bom_file)
        st.write("Preview of uploaded BOM:")
        st.dataframe(bom_df, use_container_width=True)

        if st.button("🚀 Run Batch Supplier Search", type="primary"):
            api_key = os.getenv("GEMINI_API_KEY")
            client = genai.Client(api_key=api_key)
            progress = st.progress(0)
            status = st.empty()
            total = len(bom_df)
            ddgs = DDGS()

            collected_snippets = []
            for idx, row in bom_df.iterrows():
                chem = str(row.get("Chemical", "")).strip()
                r_grade = str(row.get("Grade", "Any")).strip()
                r_pack = str(row.get("Pack_Size", "")).strip()
                if not chem:
                    continue
                status.text(f"Fetching web prices ({idx + 1}/{total}): {chem}...")
                q = f"buy {chem} {r_grade if r_grade != 'Any' else ''} {r_pack} price {market_scope}"
                try:
                    hits = ddgs.text(q, max_results=5)
                except Exception:
                    hits = []
                snippet_block = "\n".join(
                    f"- {h['title']} | {h['href']} | {h['body']}" for h in hits
                )
                collected_snippets.append(f"### {chem} (Grade: {r_grade}, Pack: {r_pack})\n{snippet_block}")
                progress.progress((idx + 1) / (total + 1))

            status.text("Building consolidated Excel report in one AI call...")

            class BatchItem(BaseModel):
                input_chemical: str
                cas_number: str
                options: list[SupplierOption]

            class BatchReport(BaseModel):
                items: list[BatchItem]

            batch_prompt = (
                f"Extract chemical buying options ONLY from the search results below (Market: {market_scope}).\n"
                "Set 'region' to 'India' or 'Global'. Set 'currency' to 'INR', 'USD', 'EUR', or 'GBP'. "
                "Set price to null if missing. For 'pack_unit', use only: mL, L, g, kg.\n\n"
                + "\n\n".join(collected_snippets)
            )

            try:
                batch_report, used_m = call_gemini_json(client, batch_prompt, BatchReport)
            except Exception as e:
                st.error(f"AI extraction failed: {e}")
                st.stop()

            all_batch_rows = []
            for item in batch_report.items:
                for opt in item.options:
                    usd, inr = to_usd_and_inr(opt.price, opt.currency, usd_to_inr)
                    all_batch_rows.append({
                        "Input Chemical": item.input_chemical,
                        "CAS Number": item.cas_number,
                        "Supplier": opt.supplier,
                        "Region": opt.region,
                        "Product": opt.product_name,
                        "Grade": opt.grade,
                        "Pack": f"{opt.pack_quantity} {opt.pack_unit}",
                        "Listed Price": f"{opt.currency} {opt.price}" if opt.price else "Check site",
                        "Approx USD ($)": usd,
                        "Approx INR (₹)": inr,
                        "₹ / L or kg": normalize_unit_price(inr, opt.pack_quantity, opt.pack_unit),
                        "Buy Link": opt.buy_url,
                    })

            progress.progress(1.0)
            status.success(f"Done in seconds using {used_m}! Found {len(all_batch_rows)} supplier options.")
            out_df = pd.DataFrame(all_batch_rows)
            st.dataframe(out_df, use_container_width=True, column_config={"Buy Link": st.column_config.LinkColumn("Buy Link")})

            excel_buf = io.BytesIO()
            with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
                out_df.to_excel(writer, index=False, sheet_name="Supplier Comparison")
            st.download_button(
                "⬇️ Download Full Excel Report (.xlsx)",
                excel_buf.getvalue(),
                file_name="batch_chemical_comparison.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )