# Day 8: *Machine Learning I*

## Overview
This day covers the foundations of machine learning for scientific data analysis. We explore supervised and unsupervised learning techniques, model evaluation strategies, and best practices for building robust ML pipelines:

1. **ML Fundamentals** - Supervised vs unsupervised learning, bias-variance tradeoff, data splitting
2. **Classification** - Logistic regression, decision trees, random forests, SVM, and evaluation metrics
3. **Regression** - Linear regression, regularization (Ridge, Lasso), and residual analysis
4. **Model Evaluation** - Cross-validation, learning curves, validation curves, and hyperparameter tuning
5. **Unsupervised Learning** - Clustering (K-Means, hierarchical, DBSCAN) and dimensionality reduction (PCA, t-SNE)
6. **Best Practices** - Pipelines, data leakage prevention, and ensemble methods

## Before the session
This day needs the full environment from Day 4 (scikit-learn, pandas, matplotlib, seaborn). If you have not extended it yet, run from the main course folder:
```bash
conda activate scientific-programming
conda env update -n scientific-programming -f environment.yml
```
Notebook 2 downloads the California housing data on first use, so it needs an internet connection.

## Lecture Materials
- **Slides**: Available from [this link](https://slides.com/renatocfduarte/scientific-programming-8-machinelearningi/scroll?token=L4m8m3L4&chrome=hidden)
- **PDF**: Download from [this link](pdf/day08_slides.pdf)
- **Notebooks**: Interactive demonstrations in the [`notebooks/`](notebooks/) directory
- **Detailed Handout**: [day08_handout.md](day08_handout.md), also available as [PDF](pdf/day08_handout.pdf). Comprehensive reference material covering all concepts.

## Practical Exercises
- **Exercise Set**: [day08_exercises.md](day08_exercises.md) (or [day08_exercises.pdf](pdf/day08_exercises.pdf)) - Hands-on exercises covering:
  - Breast cancer classification with multiple classifiers
  - Multi-class Iris classification with cross-validation
  - Handling imbalanced datasets
  - Diabetes regression with regularization comparison
  - Feature engineering with polynomial features
  - Residual analysis for model diagnostics
  - Cross-validation deep dive and learning curves
  - Clustering analysis (K-Means, hierarchical, DBSCAN)
  - Dimensionality reduction (PCA vs t-SNE)
  - Building complete ML pipelines
  - Hyperparameter tuning with Grid Search and Random Search
  - Detecting and fixing data leakage

## Solutions
Complete solutions for every exercise (3.1 to 7.3) and challenge (8.1 to 8.4) are in the [`solutions/`](solutions/) directory, one script per exercise. Each runs on its own: `python solutions/exercise_3_1_breast_cancer_classification.py`.

## Learning Objectives

By the end of this day, you will be able to:
- Understand the difference between supervised and unsupervised learning
- Implement classification models and evaluate them with appropriate metrics
- Build regression models with regularization to prevent overfitting
- Use cross-validation for robust model evaluation
- Interpret learning curves to diagnose model issues
- Apply clustering algorithms and evaluate cluster quality
- Use PCA and t-SNE for dimensionality reduction and visualization
- Build scikit-learn pipelines to prevent data leakage
- Perform hyperparameter tuning with Grid Search and Random Search
- Handle imbalanced datasets and high-dimensional data
- Build ensemble models for improved performance

## Session Structure
The day combines theoretical foundations with extensive hands-on practice. Work through the handout material first, then complete the exercises to reinforce your understanding. All solutions are available in the [`solutions/`](solutions/) directory.
