from flask import Flask, request, jsonify
import pickle
import numpy as np
from pathlib import Path

# загружаем модель из файла
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'model.pkl'

with open(MODEL_PATH, 'rb') as pkl_file:
    model = pickle.load(pkl_file)

# создаём приложение
app = Flask(__name__)

@app.route('/')
def index():
    msg = "Test message. The server is running"
    return msg

@app.route('/predict', methods=['POST'])
def predict():
    features = np.array(request.json)
    features = features.reshape(1, 4)
    prediction = model.predict(features)
    return  jsonify({'prediction': prediction[0]})  

if __name__ == '__main__':
    app.run(host='localhost', port=5000)