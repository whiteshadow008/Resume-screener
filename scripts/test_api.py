import httpx
import json

def test_api():
    print("Testing /query-talent...")
    try:
        r = httpx.post("http://127.0.0.1:8000/query-talent", data={"query": "python developer"}, timeout=30)
        print(f"Status Code: {r.status_code}")
        print(f"Response: {r.text[:500]}...")
    except Exception as e:
        print(f"Connection Error: {e}")

    print("\nTesting /match-jd...")
    try:
        r = httpx.post("http://127.0.0.1:8000/match-jd", data={"jd_text": "Looking for python developer"}, timeout=30)
        print(f"Status Code: {r.status_code}")
        print(f"Response: {r.text[:500]}...")
    except Exception as e:
        print(f"Connection Error: {e}")

if __name__ == "__main__":
    test_api()
