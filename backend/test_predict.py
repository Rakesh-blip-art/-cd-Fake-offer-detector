import requests

url = "http://127.0.0.1:5000/api/predict"


data = {
    "title": "Smartphone Offer - 90% OFF!",
    "description": "Limited time deal. Hurry!",
    "current_price": 499,
    "original_price": 9999,
    "category": "Electronics",
    "seller": "FakeSeller123",
    "rating": 1.2,
    "brand": "NoBrand"
}

response = requests.post(url, json=data)
print("Status Code:", response.status_code)
print("Response JSON:", response.json())
