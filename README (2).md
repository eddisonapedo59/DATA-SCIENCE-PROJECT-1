# Titanic Survival Analysis

A data science project analysing the Kaggle Titanic dataset, built for **BCS 404 — Introduction to Data Science with Python**, Accra Technical University (2025/2026 Second Semester).

**Author:** Eddison Papanii Apedo
**Student ID:** 01250641B
**Lecturer:** Dr. Joseph Dadzie

## Overview

Rather than treating `Age`, `Fare`, `Pclass`, and `Sex` as isolated columns, the analysis is organised around two linked questions:

1. **Social structure** — did a passenger's title (Mr/Mrs/Miss/Master/Rare) and family arrangement (travelling alone vs. with relatives) shape their odds of survival, independent of sex?
2. **Economic footprint** — does the fare a passenger *actually paid per person* (rather than the raw ticket fare, which is shared across a family) and the deck they were housed on (recovered from the cabin code) tell a sharper story than `Pclass` alone?

Two engineered feature groups — `Title` / `FamilySize` / `IsAlone` and `Deck` / `FarePerPerson` — are carried through cleaning, visualisation, statistics, and modelling, and both a **Logistic Regression** and a **Decision Tree** classifier are trained so their behaviour can be compared directly.

## Dataset

[Titanic — Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/competitions/titanic/data)

Download `train.csv` from the link above and place it in the same folder as the notebook before running.

- 891 rows × 12 columns
- Target variable: `Survived` (0 = did not survive, 1 = survived)

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Project Structure

1. **Data Acquisition** — load `train.csv`, inspect shape and column types
2. **Data Cleaning** — group-aware missing-value handling (median age per class, mode for `Embarked`, `"U"` placeholder for `Cabin`), duplicate check
3. **Feature Engineering** — `Title`, `FamilySize`, `IsAlone` from `Name`/`SibSp`/`Parch`; `Deck`, `FarePerPerson` from `Cabin`/`Fare`
4. **Data Visualisation** — age histogram, class distribution, age-by-class boxplot, age-vs-fare scatter, correlation heatmap, pairplot
5. **Statistical Analysis** — descriptive statistics, frequency distributions, correlation analysis
6. **Machine Learning** — Logistic Regression (required baseline) and Decision Tree (comparison), with confusion matrices and feature importance
7. **Discussion and Conclusion** — findings, limitations, and recommendations

## Key Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 81.01% |
| Decision Tree | 79.33% |

- Strongest correlates of survival: `Pclass` (−0.338), `Fare` (+0.257), `FarePerPerson` (+0.222)
- Survival rate by sex: female 74.2%, male 18.9%
- Survival rate by title: Mrs 79.4%, Miss 70.3%, Master 57.5%, Rare 34.8%, Mr 15.7%
- Top Decision Tree feature importances: `Sex` (0.551), `FarePerPerson` (0.139), `Pclass` (0.137), `Age` (0.115)

## Report

A full formatted write-up of this analysis, including all charts and tables, is available in `Titanic_Survival_Analysis_Report.docx`.

## Limitations

- ~77% of `Cabin` values were missing, limiting the reliability of the `Deck` feature
- Findings are specific to this historical dataset and should not be generalised
- Only two model families were compared; no cross-validation or hyperparameter tuning was performed
