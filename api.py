import os
from dotenv import load_dotenv
from ddgs import DDGS
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types

load_dotenv()

app = FastAPI(
    title="MyChem Buyer AI Backend",
    description="REST API for chemical supplier search and unit-price normalization.",
    version="1.0.0",
)

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
]

class CompareRequest(BaseModel):
    chemical: str = "Acetone"
    grade: str = "Lab / Analytical (AR)"
    market: str = "India (INR)"
    pack_size: str = "500 mL"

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

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "MyChem Buyer API"}

@app.post("/compare", response_model=ComparisonReport)
def compare_chemical(req: CompareRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY missing in .env")

    query = f"buy {req.chemical} {req.grade} {req.pack_size} price {req.market}"
    results = DDGS().text(query, max_results=8)
    if not results:
        raise HTTPException(status_code=404, detail="No supplier results found")

    results_text = "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}" for r in results
    )
    prompt = f"""Extract buying options ONLY from these search results for {req.chemical} ({req.grade}, {req.market}).
Use pack_unit in: mL, L, g, kg. Set price to null if missing.

{results_text}"""

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ComparisonReport,
    )

    for m in MODELS_TO_TRY:
        try:
            resp = client.models.generate_content(model=m, contents=prompt, config=config)
            return ComparisonReport.model_validate_json(resp.text)
        except Exception:
            continue

    raise HTTPException(status_code=503, detail="All Gemini models are currently unavailable")