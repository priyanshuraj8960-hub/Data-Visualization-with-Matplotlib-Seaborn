import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid", palette="muted")

# 1. Load & Clean Dataset (Titanic)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin'])

# Map numeric values to readable labels for clearer chart axes
df['Survival_Status'] = df['Survived'].map({0: 'Did Not Survive', 1: 'Survived'})
df['Passenger_Class'] = df['Pclass'].map({1: '1st Class', 2: '2nd Class', 3: '3rd Class'})

# ==========================================
# 2. Create Multi-Chart Dashboard Figure
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
fig.suptitle("Titanic Dataset: Exploratory Data Visualization Dashboard", fontsize=16, fontweight='bold', y=0.98)

# Plot 1: Bar Chart — Survival Count by Passenger Class and Gender
sns.barplot(
    data=df,
    x='Passenger_Class',
    y='Survived',
    hue='Sex',
    errorbar=None,
    ax=axes[0, 0]
)
axes[0, 0].set_title("Survival Rate by Passenger Class & Gender", fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel("Passenger Class")
axes[0, 0].set_ylabel("Survival Rate (Proportion)")
axes[0, 0].set_ylim(0, 1.05)

# Plot 2: Histogram & KDE — Passenger Age Distribution by Survival Status
sns.histplot(
    data=df,
    x='Age',
    hue='Survival_Status',
    bins=25,
    kde=True,
    element='step',
    ax=axes[0, 1]
)
axes[0, 1].set_title("Age Distribution by Survival Outcome", fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel("Age (Years)")
axes[0, 1].set_ylabel("Passenger Count")

# Plot 3: Box Plot — Fare Distribution Across Passenger Classes
sns.boxplot(
    data=df,
    x='Passenger_Class',
    y='Fare',
    hue='Survival_Status',
    ax=axes[1, 0]
)
axes[1, 0].set_title("Ticket Fare Distribution by Class & Survival", fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel("Passenger Class")
axes[1, 0].set_ylabel("Ticket Fare ($)")
axes[1, 0].set_ylim(0, 300)  # Capped at 300 to keep boxes readable despite extreme $512 outliers

# Plot 4: Correlation Heatmap — Numerical Feature Relationships
numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
corr_matrix = df[numeric_cols].corr()

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    ax=axes[1, 1]
)
axes[1, 1].set_title("Feature Correlation Heatmap", fontsize=12, fontweight='bold')

# Adjust layout and save high-resolution output
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("project_02_visualizations.png", dpi=300)
plt.show()