import tensorflow as tf
import json 
import os


#load the index_to_label json

def load_model(model_path='Models/asl_model.h5'):

    model = tf.keras.models.load_model(model_path)
    
    return model    

def load_labels(label_path='Models/index_to_label.json'):
    with open(label_path,"r") as f:
        labels= json.load(f)
    
    return labels