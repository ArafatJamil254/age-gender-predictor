"""Streamlit demo: upload or take a face photo, get predicted age and gender.

Run from the project root:
    streamlit run streamlit_app.py
"""

import os

import streamlit as st
from PIL import Image

from model.predict import predict

SAMPLES = [
    {'file': 'sample1.jpg', 'true_age': 8, 'true_gender': 'Female'},
    {'file': 'sample2.jpg', 'true_age': 25, 'true_gender': 'Male'},
    {'file': 'sample3.jpg', 'true_age': 45, 'true_gender': 'Female'},
    {'file': 'sample4.jpg', 'true_age': 70, 'true_gender': 'Male'},
]


def show_result(image, true_label=None):
    with st.spinner('Predicting...'):
        result = predict(image)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image, width=180)
    with col2:
        st.subheader(f"About {round(result['age'])} years old")
        st.write(f"**{result['gender']}**")
        st.write('Male')
        st.progress(result['male_prob'])
        st.caption(f"{result['male_prob'] * 100:.1f}%")
        st.write('Female')
        st.progress(result['female_prob'])
        st.caption(f"{result['female_prob'] * 100:.1f}%")
        if true_label:
            st.caption(true_label)


def main():
    st.title('Age and Gender Predictor')
    st.write(
        'Upload a face photo, or take one with your camera, and my '
        "small CNN will guess the person's age and gender. It is "
        'the multitask model from my CVPR assignment: one network, '
        'two answers.'
    )
    st.info(
        'Please use a clear, cropped face photo like a passport '
        'photo. The model was trained on cropped faces, so '
        'full-body or group photos will give nonsense. Age is '
        'rough — the model is off by about 10 years on average.'
    )

    uploaded = st.file_uploader('Choose a face photo',
                                type=['jpg', 'jpeg', 'png'])
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert('RGB')
            show_result(image)
        except Exception:
            st.error('That file does not look like an image I can '
                     'read. Please try a JPG or PNG photo.')

    # Camera snapshot: click to capture one photo, prediction runs
    # automatically. This is not continuous live video — Streamlit
    # cannot stream live frames, it only takes one photo at a time.
    st.write('or take a photo with your camera')
    photo = st.camera_input('Take a photo')
    if photo is not None:
        try:
            image = Image.open(photo).convert('RGB')
            show_result(image)
        except Exception:
            st.error('I could not read that camera photo. '
                     'Please try taking it again.')
    st.caption(
        'The camera takes one snapshot when you click, it is not '
        'live video. Keep your face close and centred, like a '
        'passport photo, for the best guess.'
    )

    st.write('or try a sample photo')
    cols = st.columns(len(SAMPLES))
    for i, sample in enumerate(SAMPLES):
        if cols[i].button(f"Sample {i + 1}"):
            path = os.path.join('samples', sample['file'])
            image = Image.open(path).convert('RGB')
            true_label = (f"True label: {sample['true_gender']}, "
                          f"{sample['true_age']} years")
            show_result(image, true_label=true_label)

    st.caption(
        'Built by Md. Arafat Jamil · small CNN trained on UTKFace · '
        'gender accuracy about 90%, age off by about 10 years on '
        'average'
    )


if __name__ == '__main__':
    main()
