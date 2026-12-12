"""Flask app: upload a face photo, get predicted age and gender.

Run from the project root:
    python app/main.py
Then open http://127.0.0.1:5000
"""

import base64
import io
import os
import sys

from flask import Flask, render_template, request
from PIL import Image

# So `model` package can be imported when running from project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.predict import predict

app = Flask(__name__,
            template_folder=os.path.join(os.path.dirname(__file__), '..', 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), '..', 'static'))

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), '..', 'samples')

# Sample photos from UTKFace with their true labels, so visitors can
# see how close (or far) the prediction is.
SAMPLES = [
    {'file': 'sample1.jpg', 'true_age': 8, 'true_gender': 'Female'},
    {'file': 'sample2.jpg', 'true_age': 25, 'true_gender': 'Male'},
    {'file': 'sample3.jpg', 'true_age': 45, 'true_gender': 'Female'},
    {'file': 'sample4.jpg', 'true_age': 70, 'true_gender': 'Male'},
]


def image_to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG')
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return 'data:image/jpeg;base64,' + encoded


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    image_url = None
    true_label = None
    error = None

    if request.method == 'POST':
        sample_name = request.form.get('sample')
        uploaded = request.files.get('photo')

        try:
            if sample_name:
                sample = next(s for s in SAMPLES if s['file'] == sample_name)
                image = Image.open(os.path.join(SAMPLES_DIR, sample_name))
                true_label = f"True label: {sample['true_gender']}, " \
                             f"{sample['true_age']} years"
            elif uploaded and uploaded.filename:
                image = Image.open(uploaded.stream)
            else:
                image = None
                error = 'Please choose a photo first.'

            if image is not None:
                image = image.convert('RGB')
                result = predict(image)
                image_url = image_to_data_url(image)
        except Exception:
            error = 'That file does not look like an image I can read. ' \
                    'Please try a JPG or PNG photo.'

    return render_template('index.html', samples=SAMPLES, result=result,
                           image_url=image_url, true_label=true_label,
                           error=error)


if __name__ == '__main__':
    app.run(debug=True)
