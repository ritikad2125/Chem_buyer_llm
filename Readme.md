# MyChem Buyer AI — Global Chemical Procurement & Structure Search

A multimodal Generative AI application and FastAPI backend that identifies chemical structures (from **ChemDraw exports, handwritten sketches, SMILES, or names**), retrieves 2D structures and properties from **PubChem**, and compares live supplier pricing across **India and global vendors** in INR and USD.

## Key Features
- **Multimodal Structure Recognition:** Upload a ChemDraw screenshot or handwritten molecular sketch; Gemini Vision identifies the compound, IUPAC name, and SMILES.
- **PubChem 2D Structure & Metadata:** Fetches official 2D structure images, molecular formula, molecular weight, and CID via PubChem PUG-REST.
- **Global + India Multi-Vendor Search:** Queries suppliers including IndiaMART, Sigma-Aldrich, Fisher Scientific, TCI Chemicals, LabFriend India, Amazon India, Loba Chemie, Pure Chemicals, and Kemarc.
- **Deterministic Unit-Price Math:** Uses Pydantic structured JSON outputs paired with Python normalization (`₹/L`, `₹/kg`, `$/L`, `$/kg`) across INR, USD, EUR, and GBP.
- **Batch Excel/CSV BOM Pipeline:** Upload a multi-chemical `.xlsx` or `.csv` Bill of Materials and export a consolidated supplier comparison Excel workbook.
- **Production FastAPI Backend + Eval Suite:** Includes REST endpoints (`/health`, `/compare`) with Swagger docs and an automated CAS-accuracy & latency evaluation script (`eval_api.py`).

## Tech Stack
- **LLM & Vision:** Google Gemini API (`google-genai`), Pydantic structured outputs, 6-model fallback chain
- **Web Search & Chemistry APIs:** DuckDuckGo Search (`ddgs`), PubChem PUG-REST
- **Backend & UI:** FastAPI, Uvicorn, Streamlit, Pandas, OpenPyXL

## Run Locally
```bash
git clone [https://github.com/ritikad2125/Chem_buyer_llm.git](https://github.com/ritikad2125/Chem_buyer_llm.git)
cd Chem_buyer_llm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt