# 💳 Credit Card Fraud Detection System

### 📌 Project Overview
This project aims to detect fraudulent credit card transactions using Machine Learning. The challenge with fraud detection is that it is a highly **imbalanced dataset** (fraud cases are very rare, making up only 0.17% of data).

I built a robust pipeline that handles this imbalance using **SMOTE (Synthetic Minority Oversampling Technique)** and trains a **Random Forest Classifier** to identify fraudulent activity with high accuracy.

### 💼 Business Problem
Financial institutions lose billions of dollars annually due to credit card fraud. Traditional rule-based systems often fail to detect novel fraud patterns.
* **The Goal:** Build a model that minimizes "False Negatives" (missing a real fraud) while maintaining a reasonable "False Positive" rate (flagging legitimate transactions).

### 🛠️ Tech Stack
* **Language:** Python
* **Libraries:** Pandas, Scikit-Learn, Matplotlib, Seaborn, Imbalanced-Learn
* **Algorithm:** Random Forest Classifier (optimized with SMOTE)

### 📊 Dataset Details
* **Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* **Transactions:** 284,807
* **Frauds:** 492 (0.172%)
* **Features:** V1-V28 (PCA transformed features) + Time + Amount

### ⚙️ Key Technical Steps
1.  **Data Preprocessing:**
    * Scaled `Amount` and `Time` columns using **RobustScaler** to handle outliers.
    * Split data into Training (80%) and Testing (20%) sets.
2.  **Handling Imbalance:**
    * Applied **SMOTE** (Synthetic Minority Oversampling Technique) to the training data.
    * Increased minority class (Fraud) samples from 394 to approx. 227,000 to perfectly balance the dataset.
3.  **Model Training:**
    * Baseline Model: **Logistic Regression**.
    * Final Model: **Random Forest Classifier** (50 Estimators).

### 📈 Results
The Random Forest model outperformed the baseline Logistic Regression model significantly.

* **Recall Score (Fraud):** [INSERT YOUR RECALL SCORE HERE, e.g., 0.85]
    * *Why Recall matters:* In fraud detection, Recall is the most critical metric because we must catch as many fraud cases as possible.
* **Precision Score (Fraud):** [INSERT YOUR PRECISION SCORE HERE, e.g., 0.90]
* **Accuracy:** [INSERT ACCURACY HERE, e.g., 99.9%]

### 🚀 How to Run
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/fraud-detection-project.git](https://github.com/your-username/fraud-detection-project.git)
    ```
2.  **Install dependencies:**
    ```bash
    pip install pandas seaborn matplotlib scikit-learn imbalanced-learn
    ```
3.  **Run the analysis:**
    * Open `fraud_analysis.ipynb` in Jupyter Notebook or VS Code.
    * Run all cells to reproduce the results.

### 🔮 Future Improvements
* Implement Deep Learning (ANN) to see if performance improves.
* Create a Flask/Streamlit API to deploy the model as a web app.