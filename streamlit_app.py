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


def apply_style():
    # The existing .streamlit/config.toml sets the native widget colours.
    # These few rules keep the content and photo comfortable on small screens.
    st.markdown("""
    <style>
        .stApp, [data-testid="stHeader"] {
            background-color: #faf8f5;
        }
        .main .block-container, [data-testid="stMainBlockContainer"] {
            max-width: 760px;
            padding: 3.5rem 2rem 3rem;
        }
        h1 {
            font-size: 2rem;
            line-height: 1.25;
            letter-spacing: normal;
        }
        h2, h3 {
            letter-spacing: normal;
        }
        button[kind="primary"], button[data-testid="stBaseButton-primary"] {
            background-color: #76283b;
            border-color: #76283b;
            color: #ffffff;
            border-radius: 5px;
        }
        button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
            background-color: #602031;
            border-color: #602031;
            color: #ffffff;
        }
        [data-testid="stImage"], [data-testid="stImage"] img {
            max-width: 100%;
        }
        [data-testid="stImage"] img {
            height: auto;
            max-height: 380px;
            object-fit: contain;
            object-position: left center;
        }
        [data-testid="stFileUploader"], [data-testid="stCameraInput"] {
            min-width: 0;
            max-width: 100%;
        }
        @media (max-width: 600px) {
            .main .block-container, [data-testid="stMainBlockContainer"] {
                padding: 3rem 1rem 2rem;
            }
            h1 { font-size: 1.65rem; }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
            }
            [data-testid="column"], [data-testid="stColumn"] {
                min-width: 0 !important;
                flex: 1 1 100% !important;
                width: 100% !important;
            }
        }
    </style>
    """, unsafe_allow_html=True)


def show_result(image, true_label=None):
    # Show the same image that is passed to the original prediction helper.
    st.image(image, caption='Selected photo', width=300)
    with st.spinner('Predicting...'):
        result = predict(image)

    st.divider()
    st.subheader('Prediction result')
    st.write(f"**About {round(result['age'])} years old**")
    st.write(f"Predicted gender: **{result['gender']}**")

    st.write(f"Male: {result['male_prob'] * 100:.1f}%")
    st.progress(result['male_prob'])
    st.write(f"Female: {result['female_prob'] * 100:.1f}%")
    st.progress(result['female_prob'])
    if true_label:
        st.caption(true_label)

    st.caption('These are model estimates, not confirmed age or gender identity.')


def main():
    st.set_page_config(page_title='Age and Gender Predictor', layout='centered')
    apply_style()

    st.title('Age and Gender Predictor')
    st.write('Upload a photo, take a snapshot or try a sample image.')
    st.caption('Use a clear, cropped face photo with permission. The model '
               'was trained on cropped faces, not group or full-body photos. '
               'Age is a rough estimate.')

    # Keep all three original input methods, with a separate area for each.
    upload_tab, camera_tab, sample_tab = st.tabs(['Upload', 'Camera', 'Sample photos'])

    with upload_tab:
        uploaded = st.file_uploader('Choose a face photo',
                                    type=['jpg', 'jpeg', 'png'])
        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert('RGB')
                show_result(image)
            except Exception:
                st.error('That file does not look like an image I can '
                         'read. Please try a JPG or PNG photo.')

    with camera_tab:
        # A camera snapshot still triggers prediction automatically.
        photo = st.camera_input('Take a photo')
        if photo is not None:
            try:
                image = Image.open(photo).convert('RGB')
                show_result(image)
            except Exception:
                st.error('I could not read that camera photo. '
                         'Please try taking it again.')
        st.caption('The camera takes one snapshot when you click. '
                   'It is not live video. Keep your face close and centred.')

    with sample_tab:
        st.write('Choose a sample photo to see the prediction and true label.')
        selected_sample = None
        for i, sample in enumerate(SAMPLES):
            # Two buttons per row; the rows stack in order on small screens.
            if i % 2 == 0:
                cols = st.columns(2)
            if cols[i % 2].button(f"Sample {i + 1}", type='primary',
                                  use_container_width=True):
                selected_sample = sample

        if selected_sample is not None:
            sample = selected_sample
            path = os.path.join('samples', sample['file'])
            image = Image.open(path).convert('RGB')
            true_label = (f"True label: {sample['true_gender']}, "
                          f"{sample['true_age']} years")
            show_result(image, true_label=true_label)

    st.divider()
    st.caption(
        'Built by Md. Arafat Jamil · small CNN trained on UTKFace · '
        'gender accuracy about 90%, age off by about 10 years on '
        'average'
    )


if __name__ == '__main__':
    main()
