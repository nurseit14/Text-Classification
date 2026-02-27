# Spam vs. Ham Text Classification: Hybrid AI System

<div align="center">
    <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/scikit--learn-0.24+-orange.svg" alt="Scikit-Learn">
    <img src="https://img.shields.io/badge/Pandas-1.3+-green.svg" alt="Pandas">
    <img src="https://img.shields.io/badge/Jupyter-Notebook-orange.svg" alt="Jupyter">
</div>

<br/>

Welcome to the **Spam/Ham Text Classification** project! This repository contains a complete, end-to-end data science pipeline for classifying SMS messages into either "Spam" or "Ham" (legitimate). 

The project begins by evaluating standard Machine Learning algorithms (Naive Bayes, Logistic Regression, Linear SVM) and culminates in the development of a unique **Hybrid AI System** that combines the predictive power of ML with strict rule-based heuristic filtering to maximize spam detection accuracy.

---

## Features

- **Automated Data Pipeline**: Seamless data loading and preprocessing.
- **Advanced Text Vectorization**: Transforms textual data into numerical features using `TfidfVectorizer` mapping both term frequencies and inverse document frequencies (with robust n-gram configurations).
- **Model Benchmarking**: Trains and evaluates **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM** side-by-side.
- **Comprehensive Evaluation**: Metrics including Accuracy, Confusion Matrix, and detailed Classification Reports.
- **Deep Error Analysis**: Granular examination of misclassified texts, including correlation with text length and other anomalies.
- **Hybrid AI Approach**: A custom-built system bridging traditional Machine Learning predictions with strict rule-based keyword triggers (`win`, `prize`, `urgent`, `free`, etc.) for an enhanced, conservative spam net.

---

## 📂 Repository Contents

* `Text_classification.ipynb`: The core Jupyter Notebook containing the entire Python data science workflow, model training, evaluation logic, and interactive visualizations.
* `AI_Project-report_1820259062.pdf`: The detailed project report outlining the technical methodology, structural experiments, and final conclusions.

> **Note on Dataset:**  
> The dataset is **not uploaded** to this repository. Instead, the notebook is configured to fetch the standard SMS Spam Collection dataset dynamically from an external, secure URL during runtime. You don't need to manually download or configure any local CSV data files!
> 
> **Note on Visuals:**  
> I intentionally **did not upload screenshots** to this repository to keep the files clean, modern, and lightweight. All mathematical plots, bar charts (e.g., *ML vs Hybrid System Accuracy*), and heatmaps (*Confusion Matrices*) will be generated interactively and beautifully when you run the notebook.

---

## Getting Started

### 1. Prerequisites
Ensure you have Python installed on your system. You will need the following libraries:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

You can install all required dependencies easily via pip:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 2. Running the Notebook
1. **Clone this repository** to your local machine:
   ```bash
   git clone https://github.com/yourusername/your-repo-name.git
   cd your-repo-name
   ```
2. **Launch Jupyter** Notebook:
   ```bash
   jupyter notebook
   ```
3. Open `Text_classification.ipynb` and simply **run all cells** sequentially! The dataset will load, the models will train, and the graphs will render automatically.

---

## Model Architecture & Results summary

The project systematically evaluates three primary algorithms before merging the absolute best performer with a handcrafted heuristic approach:

1. **Multinomial Naive Bayes** 
2. **Logistic Regression** 
3. **Linear SVM** *(Consistently robust on TF-IDF sparse features)*

**The Final Hybrid System:** 
To aggressively catch complex edge cases that standard probabilistic ML might miss, the notebook implements a `rule_based_filter` searching for high-risk spam phrasing (e.g., *free, cash, claim, guaranteed, $$$*). The final **Hybrid System** overrides the baseline ML prediction if a high-risk keyword is found, demonstrating a dynamic approach to maximizing *Recall* on malicious spam classification.

---

## Contributing
Contributions, issues, and feature requests are welcome! If you have suggestions for new ML algorithms or better heuristic rules, feel free to open a Pull Request.

## License
This project is open-source and available under the standard [MIT License](LICENSE).
