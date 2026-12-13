import sys
print("Python:", sys.version.split()[0])

import numpy
print("NumPy:", numpy.__version__)

import cv2
print("OpenCV:", cv2.__version__)

import mediapipe as mp
print("MediaPipe:", mp.__version__)
hands = mp.solutions.hands.Hands()
print("MediaPipe Hands: OK")
hands.close()

import pandas
print("Pandas:", pandas.__version__)

import sklearn
print("Scikit-learn:", sklearn.__version__)

import matplotlib
print("Matplotlib:", matplotlib.__version__)

import seaborn
print("Seaborn:", seaborn.__version__)

import joblib
print("Joblib:", joblib.__version__)

import customtkinter
print("CustomTkinter:", customtkinter.__version__)

import pyttsx3
print("pyttsx3: OK")

import torch
print("PyTorch:", torch.__version__)

print("\nSab kuch theek hai!")
