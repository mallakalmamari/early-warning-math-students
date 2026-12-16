# Early Warning for Math Students

Predicting final math grades before term grades are known.
Mallak Almamari (ID 160112), COMP6601, Sultan Qaboos University, Fall 2026. Supervisor: Dr. Hamza Zidoum.

## What it does

Compares four ways of predicting a student's final grade (G3, out of 20):

- **Baseline**: every student gets the class average
- **Model A**: background and habits only (start of year)
- **Model B**: Model A plus the first term grade (G1)
- **Model C**: Model A plus both term grades (G1, G2)

Models are linear, fitted with `np.linalg.lstsq`, and tested on 20 random 80/20 splits (seeds 0 to 19). The script reports RMSE, MAE, R², the share of failing students caught, and the share of false alarms. It runs everything twice: with all students, and without the 38 students whose final grade is 0.

## Run it

```
pip install numpy pandas
python early_warning_analysis.py student-mat.csv
```

## Data

`student-mat.csv` comes from the UCI Machine Learning Repository, Student Performance dataset (P. Cortez, 2014), licensed CC BY 4.0:
https://archive.ics.uci.edu/dataset/320/student+performance

Original study: P. Cortez and A. Silva, "Using data mining to predict secondary school student performance," FUBUTEC 2008.
