import cv2
import numpy as np
import time

def preprocess_image(img,size=(64, 64)):

    #resize the image 
    img_resized = cv2.resize(img, size)
    #convert to grayscale

    if len(img_resized.shape) == 3 and img_resized.shape[2] == 3:
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    #normalize the image

    img_normalized = img_resized / 255.0

    #reshape to match input

    img_reshaped = img_normalized.reshape(1, size[0], size[1], 1) # Add batch and channel dimensions

    return img_reshaped
   


   
