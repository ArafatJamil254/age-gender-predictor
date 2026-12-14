"""Train the multitask CNN and save the weights for the web app.

This is almost the same training code as my assignment repo
(age-gender-multitask-cnn-assignment), where the full 30-epoch run
was done on Colab GPU. Here I train on my own CPU, so I use fewer
epochs. The saved weights go to model/age_gender_cnn.pth and both
the Flask app and the Streamlit demo load them from there.

The dataset is not copied into this repo. By default the script
reads UTKFace from the assignment project folder next to this one.
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from model.dataset import UTKFaceDataset, train_transform, val_transform
from model.model import MultiTaskCNN

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)


def train_epoch(model, loader, optimizer, gender_criterion, age_criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total_age_error = 0
    total = 0

    for images, ages, genders in loader:
        images = images.to(device)
        ages = ages.to(device)
        genders = genders.to(device)

        optimizer.zero_grad()
        age_pred, gender_pred = model(images)
        loss = gender_criterion(gender_pred, genders) + 50 * age_criterion(age_pred, ages)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(gender_pred, 1)
        correct += (preds == genders).sum().item()
        total_age_error += torch.abs(age_pred - ages).sum().item() * 100
        total += genders.size(0)

    return total_loss / total, correct / total, total_age_error / total


def validate_epoch(model, loader, gender_criterion, age_criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total_age_error = 0
    total = 0

    with torch.no_grad():
        for images, ages, genders in loader:
            images = images.to(device)
            ages = ages.to(device)
            genders = genders.to(device)

            age_pred, gender_pred = model(images)
            loss = gender_criterion(gender_pred, genders) + 50 * age_criterion(age_pred, ages)

            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(gender_pred, 1)
            correct += (preds == genders).sum().item()
            total_age_error += torch.abs(age_pred - ages).sum().item() * 100
            total += genders.size(0)

    return total_loss / total, correct / total, total_age_error / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--data', default='../age-gender-multitask-cnn/data/UTKFace',
                        help='folder with the UTKFace images')
    args = parser.parse_args()

    print('Device:', device, flush=True)

    all_files = sorted(os.listdir(args.data))
    print('Total images:', len(all_files), flush=True)

    # Same split as the assignment training script: shuffle with a
    # fixed seed, 85% train / 15% validation.
    random.shuffle(all_files)
    split = int(0.85 * len(all_files))
    train_files = all_files[:split]
    val_files = all_files[split:]
    print('Train images:', len(train_files))
    print('Validation images:', len(val_files), flush=True)

    train_data = UTKFaceDataset(args.data, train_files, transform=train_transform)
    val_data = UTKFaceDataset(args.data, val_files, transform=val_transform)

    batch_size = 32
    learning_rate = 0.001

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              num_workers=2)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            num_workers=2)

    model = MultiTaskCNN().to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    gender_criterion = nn.CrossEntropyLoss()
    age_criterion = nn.MSELoss()

    print('Trainable parameters:', sum(p.numel() for p in model.parameters()),
          flush=True)

    start = time.time()
    for epoch in range(args.epochs):
        epoch_start = time.time()
        train_loss, train_gender_acc, train_age_mae = train_epoch(
            model, train_loader, optimizer, gender_criterion, age_criterion, device)
        val_loss, val_gender_acc, val_age_mae = validate_epoch(
            model, val_loader, gender_criterion, age_criterion, device)

        print(f'Epoch {epoch + 1}/{args.epochs} '
              f'({time.time() - epoch_start:.0f}s)', flush=True)
        print(f'Train Loss: {train_loss:.4f} | Gender Acc: {train_gender_acc:.4f} '
              f'| Age MAE: {train_age_mae:.2f} years', flush=True)
        print(f'Val Loss: {val_loss:.4f} | Gender Acc: {val_gender_acc:.4f} '
              f'| Age MAE: {val_age_mae:.2f} years', flush=True)

    weights_path = os.path.join('model', 'age_gender_cnn.pth')
    torch.save(model.state_dict(), weights_path)
    print(f'Saved weights to {weights_path}')
    print(f'Total training time: {(time.time() - start) / 60:.1f} minutes')


if __name__ == '__main__':
    main()
