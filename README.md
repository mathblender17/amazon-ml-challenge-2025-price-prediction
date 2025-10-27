# Amazon ML Challenge 2025 – Product Price Prediction

### Team: Meghraj Patil, Aditya Vikram Singh, Mehul Mridul  

---

## 🧩 Overview

This repository contains our end-to-end solution for the **Amazon ML Challenge 2025**, where the objective was to **predict product prices** using a combination of **text** (titles and descriptions) and **image data**.  
Over 20,000 teams participated in the challenge. Our team achieved a **SMAPE score of 54**, placing us around **Rank ~1600**, after three intense days of experimentation and iteration.

---

## 🎯 Problem Statement

Given product listings containing **textual and visual data**, the goal was to design a machine learning model capable of accurately predicting the price of each product.  
The challenge emphasized **multimodal learning** — integrating text and image modalities effectively under compute and time constraints.

---

## ⚙️ Approach

We experimented through multiple versions (`Version_O`, `Version_1`, and `Version_2`), each building upon the insights from the previous iteration.

### **1️⃣ Text Data Pipeline**
- Cleaned product titles and descriptions (handled HTML tags, punctuation, and casing).
- Tokenized text and experimented with pretrained embeddings such as **TF-IDF**, **DistilBERT**, and **SBERT**.
- Fine-tuned DistilBERT for regression with custom price normalization and loss scaling.

### **2️⃣ Image Data Pipeline**
- Downsampled and resized product images for compute efficiency.
- Extracted image embeddings using **ResNet50** and **ViT (Vision Transformer)** models.
- Conducted ablation tests — found that image embeddings often introduced **noise**, validating the "less is more" principle.

### **3️⃣ Fusion Strategy**
- Combined text embeddings and image features using **late fusion** (concatenation before final dense layers).
- Trained ensemble models (LightGBM, XGBoost, Ridge Regression) on extracted embeddings.

### **4️⃣ Evaluation**
- Metric: Mean Absolute Percentage Error (MAPE)
- Baseline model: Ridge Regression (MAPE ~ 68)
- Final model: Text-only fine-tuned DistilBERT + LightGBM Ensemble (MAPE ~ 54)

---

## 📊 Results Summary

| Version | Approach Summary | MAPE Score | Remarks |
|----------|------------------|-------------|----------|
| Version_O | Text + Raw Image CNN | ~68 | Baseline |
| Version_1 | Stratified Image + Clean Text | ~60 | Improved generalization |
| Version_2 | Ver_1 + Optuna + On complete dataset | **~54** | Best performing (final) |

---

## 🧠 Key Learnings

- **Simplicity Wins:** Text data alone carried sufficient semantic signals; image features introduced unnecessary variance.
- **Iterative Refinement:** Each version progressively focused more on feature importance, dimensionality, and data quality.
- **First Principles Thinking:** Building from fundamentals, not assumptions, proved essential in identifying what truly mattered.

---

## 🧑‍🤝‍🧑 Team Reflection

> “It’s easier in hindsight to see where we went wrong — but it’s much harder to see it while you’re in the middle of it.”  

We gave our all in terms of effort, time, and compute. Though we didn’t reach the top 50, we walked away with deeper insights, stronger collaboration, and a sharper understanding of ML design trade-offs.  

---

## 🧰 Tech Stack

- **Languages:** Python  
- **Libraries:** PyTorch, Hugging Face Transformers, scikit-learn, XGBoost, LightGBM, OpenCV, Pandas, NumPy  
- **Environment:** Jupyter, Kaggle Notebooks  


---


## 🏁 Acknowledgements

Grateful to **Amazon ML Challenge 2025** organizers for providing a platform to push our technical and analytical limits.  
Congratulations to all winners and participants for the brilliant approaches and shared insights.

---

## 📎 Links

🔗 **Competition:** [Amazon ML Challenge 2025](https://www.amazonmlchallenge.in/)  
🔗 **LinkedIn Post:** [Our Reflection on the Journey](https://www.linkedin.com/posts/meghrajpatil_machinelearning-datascience-amazonmlchallenge-activity-7388583488939175936-uOqm?utm_source=share&utm_medium=member_desktop&rcm=ACoAAD3xQ6cB4pfoedNmVu365b97TKtE6GfxefI) 

---

> _“Every problem is best solved from first principles — not by analogy, bias, or assumption.”_
