# Importing essential libraries and modules
from pathlib import Path

from flask import Flask, jsonify, render_template, request, redirect
from markupsafe import Markup
import numpy as np
import pandas as pd
from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
import requests
import io
import torch
from torchvision import transforms
from PIL import Image
from utils.model import ResNet9
from utils.crop_model import train_crop_recommendation_model

APP_DIR = Path(__file__).resolve().parent

# -------------------------LOADING THE TRAINED MODELS -----------------------------------------------

disease_classes = ['Apple___Apple_scab',
                   'Apple___Black_rot',
                   'Apple___Cedar_apple_rust',
                   'Apple___healthy',
                   'Blueberry___healthy',
                   'Cherry_(including_sour)___Powdery_mildew',
                   'Cherry_(including_sour)___healthy',
                   'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
                   'Corn_(maize)___Common_rust_',
                   'Corn_(maize)___Northern_Leaf_Blight',
                   'Corn_(maize)___healthy',
                   'Grape___Black_rot',
                   'Grape___Esca_(Black_Measles)',
                   'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
                   'Grape___healthy',
                   'Orange___Haunglongbing_(Citrus_greening)',
                   'Peach___Bacterial_spot',
                   'Peach___healthy',
                   'Pepper,_bell___Bacterial_spot',
                   'Pepper,_bell___healthy',
                   'Potato___Early_blight',
                   'Potato___Late_blight',
                   'Potato___healthy',
                   'Raspberry___healthy',
                   'Soybean___healthy',
                   'Squash___Powdery_mildew',
                   'Strawberry___Leaf_scorch',
                   'Strawberry___healthy',
                   'Tomato___Bacterial_spot',
                   'Tomato___Early_blight',
                   'Tomato___Late_blight',
                   'Tomato___Leaf_Mold',
                   'Tomato___Septoria_leaf_spot',
                   'Tomato___Spider_mites Two-spotted_spider_mite',
                   'Tomato___Target_Spot',
                   'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
                   'Tomato___Tomato_mosaic_virus',
                   'Tomato___healthy']

disease_model_path = APP_DIR / 'models' / 'plant_disease_model.pth'
disease_model = ResNet9(3, len(disease_classes))
disease_model.load_state_dict(torch.load(
    disease_model_path, map_location=torch.device('cpu')))
disease_model.eval()

# Fail during startup if the disease model cannot execute inference.
with torch.inference_mode():
    disease_smoke_output = disease_model(torch.zeros(1, 3, 256, 256))
if tuple(disease_smoke_output.shape) != (1, len(disease_classes)):
    raise RuntimeError('Plant disease model returned an unexpected output shape')

# Retrain the small crop classifier from its checked-in source dataset. This
# avoids loading a pickle created by scikit-learn 0.23.2 with a newer runtime.
crop_dataset_path = APP_DIR.parent / 'Data-processed' / 'crop_recommendation.csv'
crop_recommendation_model = train_crop_recommendation_model(crop_dataset_path)


def weather_fetch(city_name):
    """Return current temperature (Celsius) and relative humidity without an API key."""
    if not city_name:
        return None

    try:
        geocoding_response = requests.get(
            'https://geocoding-api.open-meteo.com/v1/search',
            params={'name': city_name, 'count': 1, 'language': 'en', 'format': 'json'},
            timeout=10,
        )
        geocoding_response.raise_for_status()
        locations = geocoding_response.json().get('results') or []
        if not locations:
            return None

        location = locations[0]
        weather_response = requests.get(
            'https://api.open-meteo.com/v1/forecast',
            params={
                'latitude': location['latitude'],
                'longitude': location['longitude'],
                'current': 'temperature_2m,relative_humidity_2m',
            },
            timeout=10,
        )
        weather_response.raise_for_status()
        current = weather_response.json().get('current') or {}
        temperature = current.get('temperature_2m')
        humidity = current.get('relative_humidity_2m')
        if temperature is None or humidity is None:
            return None
        return float(temperature), float(humidity)
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return None


def predict_image(img, model=disease_model):
    """Transform an uploaded image and return its predicted disease class."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.ToTensor(),
    ])
    image = Image.open(io.BytesIO(img)).convert('RGB')
    image_tensor = transform(image)
    batch = torch.unsqueeze(image_tensor, 0)

    with torch.inference_mode():
        predictions = model(batch)
        _, predicted_index = torch.max(predictions, dim=1)

    return disease_classes[predicted_index[0].item()]


app = Flask(__name__)


@app.route('/healthz')
def healthz():
    return jsonify(status='ok')


@app.route('/')
def home():
    return render_template('index.html', title='AgroVision - Home')


@app.route('/crop-recommend')
def crop_recommend():
    return render_template('crop.html', title='AgroVision - Crop Recommendation')


@app.route('/fertilizer')
def fertilizer_recommendation():
    return render_template('fertilizer.html', title='AgroVision - Fertilizer Suggestion')


@app.route('/crop-predict', methods=['POST'])
def crop_prediction():
    title = 'AgroVision - Crop Recommendation'
    nitrogen = int(request.form['nitrogen'])
    phosphorus = int(request.form['phosphorous'])
    potassium = int(request.form['pottasium'])
    ph = float(request.form['ph'])
    rainfall = float(request.form['rainfall'])
    city = request.form.get('city')

    weather = weather_fetch(city)
    if weather is None:
        return render_template('try_again.html', title=title)

    temperature, humidity = weather
    data = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]])
    prediction = crop_recommendation_model.predict(data)[0]
    return render_template('crop-result.html', prediction=prediction, title=title)


@app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = 'AgroVision - Fertilizer Suggestion'
    crop_name = str(request.form['cropname'])
    nitrogen = int(request.form['nitrogen'])
    phosphorus = int(request.form['phosphorous'])
    potassium = int(request.form['pottasium'])

    fertilizer_csv = APP_DIR / 'Data' / 'fertilizer.csv'
    df = pd.read_csv(fertilizer_csv)
    crop_rows = df[df['Crop'] == crop_name]
    if crop_rows.empty:
        return render_template('try_again.html', title=title)

    required = crop_rows.iloc[0]
    differences = {
        'N': required['N'] - nitrogen,
        'P': required['P'] - phosphorus,
        'K': required['K'] - potassium,
    }
    nutrient = max(differences, key=lambda key: abs(differences[key]))
    difference = differences[nutrient]
    key = nutrient + ('High' if difference < 0 else 'low')
    recommendation = Markup(str(fertilizer_dic[key]))

    return render_template(
        'fertilizer-result.html',
        recommendation=recommendation,
        title=title,
    )


@app.route('/disease-predict', methods=['GET', 'POST'])
def disease_prediction():
    title = 'AgroVision - Disease Detection'
    if request.method == 'POST':
        uploaded_file = request.files.get('file')
        if uploaded_file is None or uploaded_file.filename == '':
            return redirect(request.url)

        try:
            prediction = predict_image(uploaded_file.read())
            recommendation = Markup(str(disease_dic[prediction]))
            return render_template(
                'disease-result.html',
                prediction=recommendation,
                title=title,
            )
        except (OSError, ValueError, KeyError):
            return render_template('disease.html', title=title), 400

    return render_template('disease.html', title=title)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
