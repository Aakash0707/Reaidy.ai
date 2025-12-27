import requests

url = "http://localhost:8000/predict"

data = {
    "features": [6.7, 3.1, 4.7, 1.5]
}

r = requests.post(url, json=data)
print(r.json())
