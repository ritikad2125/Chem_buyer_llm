import os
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
        <p>Upload a ChemDraw screenshot, handwritten sketch, SMILES, or name — compare prices in INR & USD worldwide.</p>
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

# --- SIDEBAR ---
with st.sidebar:
    st.header("Search & Currency")
    input_mode = st.radio(
        "Search By",
        ["ChemDraw / Handwritten Image", "Chemical Name", "SMILES Structure"],
    )
    market_scope = st.selectbox("Suppliers to Search", ["Both India & Global", "India Only", "Global (US / EU / JP)"])
    grade = st.selectbox("Grade", ["Any", "Lab / Analytical (AR)", "Industrial / Technical", "HPLC / Pharma"])
    language = st.selectbox("Summary Language", ["English", "Hinglish"])
    pack_size = st.text_input("Pack Size (optional)", placeholder="e.g., 500 mL, 2.5 L, 25 kg")
    usd_to_inr = st.number_input("USD → INR Rate", value=84.5, step=0.5)

# --- INPUT ---
chemical_query = ""
smiles_query = ""
uploaded_img = None

if input_mode == "Chemical Name":
    chemical_query = st.text_input("Enter Chemical Name", placeholder="e.g., Acetone, Aspirin, Benzaldehyde")
elif input_mode == "SMILES Structure":
    smiles_query = st.text_input("Paste SMILES String", placeholder="e.g., CC(=O)C or O=Cc1ccccc1")
else:
    uploaded_img = st.file_uploader(
        "Upload ChemDraw Export, Handwritten Sketch, or Molecule Photo (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded_img:
        st.image(uploaded_img, caption="Uploaded Structure", width=280)

if st.button("🔬 Identify Structure & Search Global Suppliers", type="primary"):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("GEMINI_API_KEY not found in .env file.")
        st.stop()

    client = genai.Client(api_key=api_key)
    pubchem = None
    mol_info = None
    search_name = chemical_query.strip()

    # 1. Resolve Molecule
    with st.spinner("Reading molecular structure..."):
        if input_mode == "ChemDraw / Handwritten Image" and uploaded_img:
            pil_img = Image.open(uploaded_img)
            vision_prompt = (
                "You are an expert organic chemist. Carefully read the chemical structure in this image "
                "(it may be a ChemDraw diagram, a handwritten notebook sketch, or a textbook crop). "
                "Expand common abbreviations (Me, Et, Ph, Boc, OAc, Ts, etc.). "
                "Return its common_name, iupac_name, canonical SMILES, confidence (High/Medium/Low), "
                "and short reading_notes explaining what functional groups you saw."
            )
            try:
                mol_info, _ = call_gemini_json(client, [vision_prompt, pil_img], IdentifiedMolecule)
                search_name = mol_info.common_name
                pubchem = fetch_pubchem_data(mol_info.common_name, by="name") or fetch_pubchem_data(mol_info.smiles, by="smiles")
            except Exception as e:
                st.error(f"Could not read structure image: {e}")
                st.stop()
        elif input_mode == "SMILES Structure" and smiles_query:
            pubchem = fetch_pubchem_data(smiles_query, by="smiles")
            search_name = pubchem["iupac"] if pubchem else smiles_query
        elif chemical_query:
            pubchem = fetch_pubchem_data(chemical_query, by="name")

    if not search_name:
        st.warning("Please enter a chemical name, SMILES, or upload a structure image.")
        st.stop()

    # 2. Global + India Multi-Site Search
    with st.spinner(f"Searching India & Global chemical suppliers for {search_name}..."):
        ddgs = DDGS()
        queries = [f"buy {search_name} {grade if grade != 'Any' else ''} {pack_size} price"]
        if market_scope in ("Both India & Global", "India Only"):
            queries.append(f"{search_name} price site:indiamart.com OR site:labfriend.co.in OR site:amazon.in")
            queries.append(f"{search_name} price \"Pure Chemicals\" OR \"Kemarc\" OR site:lobachemie.com OR site:srlchem.com")
        if market_scope in ("Both India & Global", "Global (US / EU / JP)"):
            queries.append(f"{search_name} price site:sigmaaldrich.com OR site:fishersci.com OR site:tcichemicals.com")
            queries.append(f"{search_name} price site:avantorsciences.com OR site:caymanchem.com OR site:oakwoodchemical.com")

        all_results, seen_urls = [], set()
        for q in queries:
            try:
                for r in ddgs.text(q, max_results=5):
                    if r["href"] not in seen_urls:
                        seen_urls.add(r["href"])
                        all_results.append(r)
            except Exception:
                continue

    if not all_results:
        st.warning("No supplier listings found right now. Try simplifying the name or retrying.")
        st.stop()

    results_text = "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}"
        for r in all_results[:20]
    )

    prompt = f"""Extract chemical buying options ONLY from the search results below.
- Chemical: {search_name}
- Target Grade: {grade}
- Market Scope: {market_scope}
- Write 'recommendation' and 'compliance_note' in {language}.
- Set 'region' to 'India' or 'Global'.
- Set 'currency' to 'INR', 'USD', 'EUR', or 'GBP'. If price is not shown, set price to null.
- For 'pack_unit', use only: mL, L, g, kg.

Web Search Results:
{results_text}"""

    with st.spinner("Comparing prices across currencies..."):
        try:
            report, used_model = call_gemini_json(client, prompt, ComparisonReport)
        except Exception as e:
            st.error(f"All models failed:\n{e}")
            st.stop()

    # 3. Build Normalized Table (INR + USD)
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
            "$ / L or kg": normalize_unit_price(usd, opt.pack_quantity, opt.pack_unit),
            "Buy Link": opt.buy_url,
        })
    df = pd.DataFrame(rows)
    valid_inr = df["₹ / L or kg"].dropna()
    valid_usd = df["$ / L or kg"].dropna()
    cheapest_str = f"₹{valid_inr.min():,.0f} (${valid_usd.min():,.2f})" if not valid_inr.empty else "See links"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Compound", search_name.title())
    m2.metric("CAS Number", report.cas_number)
    m3.metric("Formula / MW", f"{pubchem['formula']} ({pubchem['weight']} g/mol)" if pubchem else "—")
    m4.metric("Lowest Unit Price", cheapest_str)

    if mol_info:
        st.caption(f"**Vision Identification ({mol_info.confidence} confidence):** {mol_info.reading_notes}")

    left_col, right_col = st.columns([1, 2.3])
    with left_col:
        st.subheader("2D Molecular Structure")
        if pubchem:
            st.image(pubchem["img_url"], caption=f"PubChem CID: {pubchem['cid']}", use_container_width=True)
            st.caption(f"**IUPAC:** {pubchem['iupac']}")
            st.code(pubchem["smiles"], language="text")
        else:
            st.info("PubChem 2D preview unavailable—showing search results by name.")

        q_enc = urllib.parse.quote_plus(search_name)
        st.subheader("Direct Vendor Catalogs")
        st.markdown(
            f"**India:** [IndiaMART](https://dir.indiamart.com/search.mp?ss={q_enc}) · "
            f"[LabFriend IN](https://www.labfriend.co.in/catalogsearch/result/?q={q_enc}) · "
            f"[Amazon IN](https://www.amazon.in/s?k={q_enc}+chemical) · "
            f"[Loba Chemie](https://www.lobachemie.com/)\n\n"
            f"**Global:** [Sigma-Aldrich](https://www.sigmaaldrich.com/IN/en/search/{q_enc}?focus=products&page=1&perpage=30&sort=relevance&term={q_enc}&type=product) · "
            f"[Fisher Sci](https://www.fishersci.com/us/en/catalog/search/products?keyword={q_enc}) · "
            f"[TCI](https://www.tcichemicals.com/IN/en/search/?text={q_enc})"
        )

    with right_col:
        st.subheader(f"Global & India Price Comparison (via {used_model})")
        st.dataframe(
            df,
            use_container_width=True,
            column_config={"Buy Link": st.column_config.LinkColumn("Buy Link")},
        )
        st.download_button(
            "⬇️ Download Global Comparison (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{search_name.lower().replace(' ', '_')}_global_prices.csv",
            mime="text/csv",
        )
        st.subheader("Procurement Recommendation")
        st.write(report.recommendation)
        st.info(f"**Compliance & Shipping:** {report.compliance_note}")