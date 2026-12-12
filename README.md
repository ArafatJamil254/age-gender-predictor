# Age and Gender Predictor

A small web app that looks at a face photo and answers two questions
at the same time: how old is this person, and male or female?

This is the web app version of my CVPR assignment project,
[age-gender-multitask-cnn-assignment](https://github.com/ArafatJamil254/age-gender-multitask-cnn-assignment).
In that assignment I took the CNN from my mango leaf coursework and
split the last layer into two heads — one for age (regression) and
one for gender (classification) — and trained it on UTKFace. This
repo puts that model behind a simple web page so anyone can try it.

**Live demo:** https://age-gender-predictor-arafat.streamlit.app/

## The model

Same small CNN as the assignment, nothing fancy:

- 3 convolutional blocks (16 → 32 → 64 channels), 64×64 input
- one shared fully connected layer with 128 units
- `age_head` outputs one number (age divided by 100)
- `gender_head` outputs two scores (male / female)
- loss is just the two losses added: CrossEntropy + MSE

About 319k parameters, so the trained weights file is only ~1.3 MB
and is committed in `model/age_gender_cnn.pth`.

## Results

Two different trainings, so two different numbers — I want to be
clear about which is which:

- **Assignment notebook (Colab T4 GPU, 30 epochs):** test gender
  accuracy **90.36%**, age MAE **10.02 years** on 3,557 held-out
  images. Details are in the assignment repo.
- **Demo weights in this repo (my CPU, 12 epochs):** the Colab
  weights were not downloaded, so I retrained locally with fewer
  epochs to have weights for this app. Final validation numbers:
  gender accuracy **90.16%**, age MAE **11.57 years**
  (3,557 validation images). A bit worse than the Colab run, which
  is expected with less than half the epochs.

Either way: gender is learned quite well for such a small CNN, and
age is rough — off by about 10 years on average.

## How to run

```bash
pip install -r requirements.txt

# Flask version
python app/main.py
# then open http://127.0.0.1:5000

# Streamlit version
streamlit run streamlit_app.py
```

Upload a clear, cropped face photo (like a passport photo), take
one with your camera in the Streamlit demo, or try one of the
sample photos. The samples show their true label so you can see
how close the guess is. The camera is a snapshot — click to
capture one photo and the prediction runs automatically. It is
not continuous live video, because Streamlit cannot stream live
frames; it only takes one photo at a time.

To retrain the weights yourself you need the UTKFace images. The
training script reads them from the assignment project folder by
default:

```bash
python train.py --epochs 12
# or point it somewhere else:
python train.py --data /path/to/UTKFace
```

## Honest limits

- The model expects a cropped face, like the UTKFace training
  images. There is no face detector in this app, so full-body,
  group, or side-profile photos will give nonsense answers.
- Age prediction is rough. About 10 years off on average, and
  worse for children and old people because UTKFace has fewer of
  them (most people in the dataset are young adults).
- UTKFace labels are not perfect. Some ages in the dataset look
  wrong, and the model learns those mistakes too.
- Gender here means the male/female label in the dataset, nothing
  more. The model just learns to match those labels.
- This is a small CNN trained from scratch on 64×64 images. A
  pretrained model and bigger images would do much better,
  especially for age.

## TODO

- [x] Deploy the Streamlit demo
- [x] Camera capture in the Streamlit demo (snapshot, not live video)
- [ ] Try more epochs / loss weighting for the age head
- [ ] Maybe add a simple face crop before predicting

## What I learned

- One backbone can serve two tasks if you split only the last layer
  into heads. The shared features help both tasks.
- Regression and classification losses live on different scales.
  Dividing age by 100 kept the MSE small enough to train together
  with CrossEntropy without one task drowning the other.
- A model is only as good as its input format. Training on cropped
  faces means the app has to ask for cropped faces, and say so
  honestly.
