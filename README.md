Telco Customer Churn Prediction
This project is a machine learning-based solution to predict customer churn for a telecommunications company. It involves building a robust machine learning pipeline, training a predictive model, and deploying it as an interactive web application.

The primary goals of this project are:

To identify customers at risk of churning.

To provide insights into the factors that influence customer retention.

To build a user-friendly application for real-time churn prediction.

Project Structure
The project is organized into two main Python scripts and a few key directories:

train_model.py: This script is responsible for the entire machine learning workflow. It loads the raw data, handles data preprocessing (imputation, one-hot encoding, and scaling), trains a Logistic Regression model, and saves the complete, trained pipeline as a single file.

app.py: This script powers the Streamlit web application. It loads the saved machine learning pipeline and provides an intuitive user interface for entering customer details to get a churn prediction.

artifacts/: This directory is automatically created by the train_model.py script and stores the trained model pipeline (pipeline.pkl).

customer.csv: The dataset used for this project, which must be placed in the project's root directory.

Getting Started
Prerequisites
You will need Python 3.8+ and the following libraries installed. You can install all dependencies at once using the requirements.txt file (if you create one) or with the following command:

pip install pandas scikit-learn streamlit joblib

Dataset
The project uses the Telco Customer Churn dataset, which you can download from Kaggle.

Source: Telco Customer Churn - Kaggle

Action: Download the customer.csv file and place it in the root directory of this project.

How to Run the Project
Follow these two simple steps to run the application:

Step 1: Train the Machine Learning Model
First, you need to train the model and save the pipeline. This only needs to be done once.

python train_model.py

Upon successful completion, you will see a new directory named artifacts and a file named pipeline.pkl inside it. A success message will be printed to your terminal.

# Example output
# ...
# Saved model to artifacts/pipeline.pkl

Step 2: Run the Web Application
Now that the model is trained and saved, you can launch the Streamlit application.

streamlit run app.py

Your default web browser should open automatically with the interactive Customer Churn Prediction app. You can now use the sidebar to enter different customer details and see the churn prediction in real-time.

Technical Details
Model: The primary model is a Logistic Regression classifier. It is trained with class_weight='balanced' to handle the imbalanced nature of the dataset (fewer churning customers than retained ones).

Preprocessing: The preprocessing pipeline is created using sklearn.pipeline.Pipeline and sklearn.compose.ColumnTransformer.

Numerical Features: Missing values are imputed with the median, and the features are scaled using StandardScaler.

Categorical Features: Missing values are imputed with the most frequent value, and the features are converted into a numerical format using OneHotEncoder.

Deployment: The application is built with the Streamlit framework, which allows for rapid creation of interactive data applications.