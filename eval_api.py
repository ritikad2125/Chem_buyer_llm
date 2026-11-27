import time
import json
import requests

API_URL = "http://127.0.0.1:8000/compare"

TEST_CASES = [
    {"chemical": "Acetone", "expected_cas": "67-64-1"},
    {"chemical": "Sulfuric Acid", "expected_cas": "7664-93-9"},
    {"chemical": "Aspirin", "expected_cas": "50-78-2"},
    {"chemical": "Methanol", "expected_cas": "67-56-1"},
    {"chemical": "Benzaldehyde", "expected_cas": "100-52-7"},
]

results = []
passed = 0

print("Running MyChem Buyer API Evaluation...\n")

for case in TEST_CASES:
    chem = case["chemical"]
    expected = case["expected_cas"]
    start = time.perf_counter()

    try:
        resp = requests.post(
            API_URL,
            json={"chemical": chem, "grade": "Lab / Analytical (AR)", "market": "India (INR)", "pack_size": "500 mL"},
            timeout=60,
        )
        latency = round(time.perf_counter() - start, 2)

        if resp.status_code != 200:
            print(f"[FAIL] {chem}: HTTP {resp.status_code} ({latency}s)")
            results.append({"chemical": chem, "pass": False, "latency_s": latency, "error": resp.text})
            continue

        data = resp.json()
        got_cas = data.get("cas_number", "").strip()
        num_options = len(data.get("options", []))
        cas_ok = expected in got_cas
        is_pass = cas_ok and num_options > 0

        if is_pass:
            passed += 1

        status = "PASS" if is_pass else "FAIL"
        print(f"[{status}] {chem} | CAS: {got_cas} (expected {expected}) | Options: {num_options} | {latency}s")
        results.append({
            "chemical": chem,
            "pass": is_pass,
            "expected_cas": expected,
            "got_cas": got_cas,
            "options_count": num_options,
            "latency_s": latency,
        })
    except Exception as e:
        latency = round(time.perf_counter() - start, 2)
        print(f"[FAIL] {chem}: {e} ({latency}s)")
        results.append({"chemical": chem, "pass": False, "latency_s": latency, "error": str(e)})

latencies = [r["latency_s"] for r in results]
avg_latency = round(sum(latencies) / len(latencies), 2)
accuracy = round((passed / len(TEST_CASES)) * 100, 1)

print("\n--- EVALUATION SUMMARY ---")
print(f"Pass Rate:   {passed}/{len(TEST_CASES)} ({accuracy}%)")
print(f"Avg Latency: {avg_latency}s")
print(f"Max Latency: {max(latencies)}s")

with open("eval_report.json", "w") as f:
    json.dump({"accuracy_pct": accuracy, "avg_latency_s": avg_latency, "cases": results}, f, indent=2)
print("Saved detailed results to eval_report.json")