import requests
import json

API_URL = "http://localhost:8000"

def test_get_endpoint():
    query = "Czym jest praca zespołowa?"
    print(f"\n🔵 Testuję GET /ask?query={query} ...")
    
    try:
        response = requests.get(f"{API_URL}/ask", params={"query": query})
        if response.status_code == 200:
            data = response.json()
            print("✅ SUKCES!")
            print(f"   Odpowiedź: {data['answer'][:100]}...")
            print(f"   Źródła: {data['sources']}")
        else:
            print(f"❌ BŁĄD: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ BŁĄD POŁĄCZENIA: {e}")

def test_post_endpoint():
    payload = {
        "query": "Co się wydarzyło w 2022 roku?",
        "mode": "safe"
    }
    print(f"\n🟣 Testuję POST /rag z payloadem: {payload} ...")
    
    try:
        response = requests.post(f"{API_URL}/rag", json=payload)
        if response.status_code == 200:
            data = response.json()
            print("✅ SUKCES!")
            print(f"   Status: {data['status']}")
            print(f"   Odpowiedź: {data['answer'][:100]}...")
            print(f"   Zwalidowano: {data['validated']}")
            print(f"   Analiza: {json.dumps(data['analysis'], ensure_ascii=False)}")
        else:
            print(f"❌ BŁĄD: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"❌ BŁĄD POŁĄCZENIA: {e}")

if __name__ == "__main__":
    print(f"🚀 Rozpoczynam testy API na {API_URL}")
    test_get_endpoint()
    test_post_endpoint()