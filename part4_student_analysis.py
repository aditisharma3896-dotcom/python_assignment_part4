# ============================================
# Part 4 - Data Visualization & Machine Learning
# Theme: Student Performance Analysis & Prediction
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("students.csv")

subject_cols = ['math', 'science', 'english', 'history', 'pe']

print("=" * 60)
print("TASK 1 - DATA EXPLORATION WITH PANDAS")
print("=" * 60)

# 1. First 5 rows
print("\nFirst 5 rows:")
print(df.head())

# 2. Shape and dtypes
print("\nShape of dataset:")
print(df.shape)

print("\nData types:")
print(df.dtypes)

# 3. Summary statistics
print("\nSummary statistics:")
print(df.describe())

# 4. Passed / failed count
print("\nPass/Fail counts:")
print(df['passed'].value_counts())

# 5. Average subject scores for passing and failing students
pass_means = df[df['passed'] == 1][subject_cols].mean()
fail_means = df[df['passed'] == 0][subject_cols].mean()

print("\nAverage subject scores for passing students:")
print(pass_means)

print("\nAverage subject scores for failing students:")
print(fail_means)

# 6. Student with highest overall average
df['overall_average'] = df[subject_cols].mean(axis=1)
top_student = df.loc[df['overall_average'].idxmax()]

print("\nStudent with highest overall average:")
print(f"{top_student['name']} -> {top_student['overall_average']:.2f}")

# -----------------------------
# Task 2 - Matplotlib
# -----------------------------
print("\n" + "=" * 60)
print("TASK 2 - DATA VISUALIZATION WITH MATPLOTLIB")
print("=" * 60)

df['avg_score'] = df[subject_cols].mean(axis=1)

# Plot 1 - Bar chart
subject_averages = df[subject_cols].mean()

plt.figure(figsize=(8, 5))
plt.bar(subject_averages.index, subject_averages.values, label="Average Score")
plt.title("Average Score per Subject")
plt.xlabel("Subject")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig("plot1_bar.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Plot 2 - Histogram
mean_math = df['math'].mean()

plt.figure(figsize=(8, 5))
plt.hist(df['math'], bins=5, edgecolor='black', label="Math Scores")
plt.axvline(mean_math, linestyle='--', label=f"Mean = {mean_math:.2f}")
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("plot2_histogram.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Plot 3 - Scatter plot
pass_df = df[df['passed'] == 1]
fail_df = df[df['passed'] == 0]

plt.figure(figsize=(8, 5))
plt.scatter(pass_df['study_hours_per_day'], pass_df['avg_score'], label="Pass")
plt.scatter(fail_df['study_hours_per_day'], fail_df['avg_score'], label="Fail")
plt.title("Study Hours vs Average Score")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig("plot3_scatter.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Plot 4 - Box plot
pass_attendance = df[df['passed'] == 1]['attendance_pct'].tolist()
fail_attendance = df[df['passed'] == 0]['attendance_pct'].tolist()

plt.figure(figsize=(8, 5))
plt.boxplot([pass_attendance, fail_attendance], labels=['Pass', 'Fail'])
plt.title("Attendance Distribution: Pass vs Fail")
plt.xlabel("Result")
plt.ylabel("Attendance Percentage")
plt.tight_layout()
plt.savefig("plot4_boxplot.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Plot 5 - Line plot
plt.figure(figsize=(10, 5))
plt.plot(df['name'], df['math'], marker='o', linestyle='-', label='Math')
plt.plot(df['name'], df['science'], marker='s', linestyle='--', label='Science')
plt.title("Math and Science Scores by Student")
plt.xlabel("Student Name")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("plot5_line.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# -----------------------------
# Task 3 - Seaborn
# -----------------------------
print("\n" + "=" * 60)
print("TASK 3 - DATA VISUALIZATION WITH SEABORN")
print("=" * 60)

# Seaborn Plot 1 - Bar plots with subplot
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

sns.barplot(data=df, x='passed', y='math', ax=axes[0])
axes[0].set_title("Average Math Score by Pass/Fail")
axes[0].set_xlabel("Passed (0 = Fail, 1 = Pass)")
axes[0].set_ylabel("Math Score")

sns.barplot(data=df, x='passed', y='science', ax=axes[1])
axes[1].set_title("Average Science Score by Pass/Fail")
axes[1].set_xlabel("Passed (0 = Fail, 1 = Pass)")
axes[1].set_ylabel("Science Score")

plt.tight_layout()
plt.savefig("seaborn_plot1_bar.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Seaborn Plot 2 - Scatter + regplot
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='attendance_pct', y='avg_score', hue='passed')
sns.regplot(data=df[df['passed'] == 1], x='attendance_pct', y='avg_score', scatter=False, label='Pass Trend')
sns.regplot(data=df[df['passed'] == 0], x='attendance_pct', y='avg_score', scatter=False, label='Fail Trend')
plt.title("Attendance vs Average Score")
plt.xlabel("Attendance Percentage")
plt.ylabel("Average Score")
plt.legend()
plt.tight_layout()
plt.savefig("seaborn_plot2_scatter.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Comparison comment:
# Matplotlib gave more manual control over each chart and formatting.
# Seaborn made statistical plots like barplots and regression-based scatter plots easier and cleaner.
# For simple custom chart styling, Matplotlib needed more code, while Seaborn was quicker for analysis-focused visuals.

# -----------------------------
# Task 4 - Machine Learning
# -----------------------------
print("\n" + "=" * 60)
print("TASK 4 - MACHINE LEARNING WITH SCIKIT-LEARN")
print("=" * 60)

feature_cols = ['math', 'science', 'english', 'history', 'pe', 'attendance_pct', 'study_hours_per_day']

X = df[feature_cols]
y = df['passed']

# Keep names for later
names = df['name']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model training
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

train_pred = model.predict(X_train_scaled)
train_accuracy = accuracy_score(y_train, train_pred)
print(f"\nTraining Accuracy: {train_accuracy:.2f}")

# Test evaluation
y_pred = model.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {test_accuracy:.2f}")

print("\nPredictions on test set:")
test_names = df.loc[X_test.index, 'name']

for idx, actual, predicted in zip(test_names, y_test, y_pred):
    status = "✅ correct" if actual == predicted else "❌ wrong"
    actual_label = "Pass" if actual == 1 else "Fail"
    predicted_label = "Pass" if predicted == 1 else "Fail"
    print(f"{idx}: Actual = {actual_label}, Predicted = {predicted_label} -> {status}")

# Feature importance
coefficients = model.coef_[0]
coef_df = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': coefficients
})

coef_df['abs_coefficient'] = coef_df['coefficient'].abs()
coef_df = coef_df.sort_values(by='abs_coefficient', ascending=False)

print("\nFeature coefficients sorted by absolute value:")
print(coef_df[['feature', 'coefficient']])

# Horizontal bar chart
colors = ['green' if coef > 0 else 'red' for coef in coef_df['coefficient']]

plt.figure(figsize=(10, 6))
plt.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
plt.title("Feature Importance (Logistic Regression Coefficients)")
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Bonus - New student prediction
new_student = [[75, 70, 68, 65, 80, 82, 3.2]]
new_student_scaled = scaler.transform(new_student)

new_prediction = model.predict(new_student_scaled)[0]
new_probability = model.predict_proba(new_student_scaled)[0]

predicted_label = "Pass" if new_prediction == 1 else "Fail"

print("\nBonus - New Student Prediction")
print(f"Prediction: {predicted_label}")
print(f"Probability of Fail: {new_probability[0]:.4f}")
print(f"Probability of Pass: {new_probability[1]:.4f}")
