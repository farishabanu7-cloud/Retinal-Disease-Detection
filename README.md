# 🩺 Retinal Disease Detection Using Deep Learning

## Deep Learning-Based Retinal Disease Detection Dashboard

This project focuses on detecting retinal abnormalities from **Optical Coherence Tomography (OCT) images** using **Deep Learning**, with an interactive web dashboard developed using **Streamlit**.

The project uses **ResNet18 Transfer Learning with PyTorch** to classify OCT images into four categories: CNV, DME, DRUSEN, and NORMAL.

## 📊 Dashboard Features

* 🩺 Retinal Disease Detection Using OCT Images
* 🧠 ResNet18 Transfer Learning
* 🖼️ OCT Image Upload and Preview
* 🔍 Automatic Retinal Disease Classification
* 📊 Prediction Confidence Scores
* 📈 Class Probability Visualization
* 📋 Prediction History
* 📉 Model Performance Analysis
* 💻 Interactive Streamlit Dashboard
* 🌙 Professional Dark-Themed User Interface

## 🛠️ Technologies Used

* Python
* PyTorch
* Torchvision
* Deep Learning
* Convolutional Neural Networks (CNN)
* ResNet18
* Transfer Learning
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Streamlit
* Pillow
* Jupyter Notebook

## 🤖 Deep Learning Model

**ResNet18 – Transfer Learning**

The project uses a pretrained ResNet18 architecture to extract important features from OCT images.

The final classification layer is modified to predict four retinal image categories.

**Four Classification Categories:**

1. CNV – Choroidal Neovascularization
2. DME – Diabetic Macular Edema
3. DRUSEN
4. NORMAL

## 📈 Model Performance

The trained ResNet18 model achieved **70.40% accuracy** on the independent test dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 70.40% |
| CNV F1-Score | 0.74 |
| DME F1-Score | 0.75 |
| DRUSEN F1-Score | 0.43 |
| NORMAL F1-Score | 0.79 |

The results show that the model can classify OCT images, although performance varies across the four categories and further improvement is needed.

## 📁 Project Files

* `app.py` – Streamlit dashboard application
* `app.ipynb` – Project development notebook
* `retinal_resnet18_final.pth` – Trained ResNet18 model
* `sample_oct.png` – Sample OCT image
* `test img/` – Sample OCT images from the four categories
* `.streamlit/config.toml` – Streamlit dashboard theme configuration
* `requirements.txt` – Required Python libraries
* `.gitignore` – Files excluded from GitHub uploads

## 📸 Dashboard Screenshots

### Project Overview
<img width="956" height="441" alt="image" src="https://github.com/user-attachments/assets/49a2baec-8ea0-4322-a74d-9827c2dd907b" />


### OCT Image Prediction
<img width="950" height="440" alt="image" src="https://github.com/user-attachments/assets/fef19b17-776e-4e9f-bfc4-f0333ff0a54a" />


### Prediction History
<img width="950" height="438" alt="image" src="https://github.com/user-attachments/assets/0e7cca9a-644c-4eb9-8eeb-ea93ba576080" />


### Model Performance
<img width="949" height="436" alt="image" src="https://github.com/user-attachments/assets/b9ddb9cd-7ba8-474a-846e-6c0c01dd750d" />


### About Project
<img width="950" height="437" alt="image" src="https://github.com/user-attachments/assets/37df7442-ff05-4ef5-b54f-4a2589ec9d33" />


## 🎯 Project Objective

The main objective of this project is to develop a deep learning-based system that can analyze OCT images and classify retinal conditions into four categories.

This project demonstrates how deep learning and computer vision can support research in medical image analysis and assist in the study of retinal abnormalities.

## 🏥 Potential Applications

* Hospitals and Eye Care Centers
* Ophthalmology Research
* Medical Image Analysis
* Retinal Disease Screening Research
* AI-Assisted Medical Imaging

## ⚠️ Disclaimer

This project is an educational and experimental prototype. It has not been clinically validated and must not be used for medical diagnosis or treatment decisions.

## 👩‍💻 Project

**Retinal Disease Detection Using Deep Learning on OCT Images**

Built as part of my **AI/ML learning journey**.
