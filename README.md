# Retinal Disease Detection Using Deep Learning on OCT Images

## Project Overview
This project uses deep learning and ResNet18 transfer learning to classify
retinal Optical Coherence Tomography (OCT) images into four categories.

## Disease Categories
- CNV – Choroidal Neovascularization
- DME – Diabetic Macular Edema
- DRUSEN
- NORMAL

## Technologies Used
- Python
- PyTorch
- Torchvision
- ResNet18
- Streamlit
- Pillow
- Pandas
- Matplotlib
- Scikit-learn

## Model Performance
The experimental model achieved 70.40% accuracy on the independent test set.

## Run the Application

1. Install the required packages:

   pip install -r requirements.txt

2. Start the Streamlit application:

   streamlit run app.py

## Model File
The trained model checkpoint is `retinal_resnet18_final.pth`.

## Disclaimer
This project is an educational and experimental prototype.
It is not clinically validated and must not be used for medical diagnosis
or treatment decisions.