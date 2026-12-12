"""Load the trained model and predict age + gender for one photo.

Both the Flask app and the Streamlit demo use this file, so the
prediction code is written only once.
"""

import os

import torch
from PIL import Image
from torchvision import transforms

from model.model import MultiTaskCNN

# Same preprocessing as validation in training: resize to 64x64 only.
predict_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

GENDER_NAMES = ['Male', 'Female']

_model = None


def load_model(weights_path=None):
    """Load the model once and keep it in memory."""
    global _model
    if _model is None:
        if weights_path is None:
            weights_path = os.path.join(os.path.dirname(__file__),
                                        'age_gender_cnn.pth')
        model = MultiTaskCNN()
        model.load_state_dict(torch.load(weights_path, map_location='cpu'))
        model.eval()
        _model = model
    return _model


def predict(image):
    """Predict age and gender for a PIL image.

    Returns a dict like:
        {'age': 27.4, 'gender': 'Male', 'male_prob': 0.91,
         'female_prob': 0.09}

    The age is rough. On the test set the model was off by about
    10 years on average, so treat it as a guess, not a fact.
    """
    model = load_model()
    tensor = predict_transform(image.convert('RGB')).unsqueeze(0)

    with torch.no_grad():
        age_pred, gender_pred = model(tensor)

    # Age was divided by 100 during training, so multiply back.
    age = age_pred.item() * 100
    # Keep the age in a sane range, the raw output can go below 0
    # or above 100 for strange photos.
    age = max(0.0, min(100.0, age))

    probs = torch.softmax(gender_pred, dim=1)[0]
    male_prob = probs[0].item()
    female_prob = probs[1].item()
    gender = GENDER_NAMES[0] if male_prob >= female_prob else GENDER_NAMES[1]

    return {
        'age': age,
        'gender': gender,
        'male_prob': male_prob,
        'female_prob': female_prob,
    }
