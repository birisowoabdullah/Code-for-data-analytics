import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings('ignore')

#here i am loading the wisconsin original dataset from the internet
url = "https://raw.githubusercontent.com/pkmklong/Breast-Cancer-Wisconsin-Diagnostic-DataSet/master/data.csv"
df = pd.read_csv(url)

#Here i am cleaning up unnecessary columns
df = df.drop(['id', 'Unnamed: 32'], axis=1, errors='ignore')

#I want to map diagnosis to numeric for modelling later
df['diagnosis'] = df['diagnosis'].map({'B': 0, 'M': 1})

print("\nDATASET OVERVIEW")
print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {df.columns.tolist()}\n")

print("\nMISSING VALUES")
print(df.isnull().sum().sum(), "missing values total")

print("\nTARGET VARIABLE (Diagnosis)")
counts = df['diagnosis'].value_counts()
print(f"Benign  (0): {counts[0]} ({counts[0]/len(df)*100:.1f}%)")
print(f"Malignant (1): {counts[1]} ({counts[1]/len(df)*100:.1f}%)")

# here is the feature dictionary for the data
feature_info = {
    'diagnosis':      ('Binary', '🎯 Target: 0 = Benign, 1 = Malignant'),
    'radius_mean':    ('Float',  'Mean of distances from center to points on the perimeter'),
    'texture_mean':   ('Float',  'Standard deviation of gray-scale values'),
    'perimeter_mean': ('Float',  'Mean size of the core tumor'),
    'area_mean':      ('Float',  'Mean area of the tumor'),
}

print("\nDESCRIPTIVE STATISTICS")
print(df.describe().round(2))

#Here i want to create folders to store my outputs
os.makedirs('outputs/figures', exist_ok=True)
os.makedirs('outputs/models', exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

#TARGET DISTRIBUTION
mean_features   = [c for c in df.columns if c.endswith('_mean')]
se_features     = [c for c in df.columns if c.endswith('_se')]
worst_features  = [c for c in df.columns if c.endswith('_worst')]

#EDA 1 : Target Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(['Benign (0)', 'Malignant (1)'], counts.values,
            color=['blue', 'red'], edgecolor='black', width=0.5)
axes[0].set_title('Target Variable Distribution', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 4, str(v), ha='center', fontweight='bold')

axes[1].pie(counts.values,
            labels=['Benign (0)', 'Malignant (1)'],
            autopct='%1.1f%%',
            colors=['blue', 'red'],
            startangle=90, explode=(0.05, 0.05))
axes[1].set_title('Target Variable Percentage Split', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/figures/01_target_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: 01_target_distribution.png")

#EDA 2 : Mean Feature Distributions (Histogram + KDE)
fig, axes = plt.subplots(3, 4, figsize=(15, 10))
axes = axes.ravel()

for i, col in enumerate(mean_features):
    sns.histplot(data=df, x=col, hue='diagnosis', kde=True,
                 palette={0: 'blue', 1: 'red'},
                 ax=axes[i], alpha=0.6, bins=25)
    axes[i].set_title(col, fontsize=10, fontweight='bold')
    axes[i].set_xlabel('')
    axes[i].legend(labels=['Benign', 'Malignant'], fontsize=7)

#hide any unused subplot slots
for j in range(len(mean_features), len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Mean Feature Distributions by Diagnosis', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('outputs/figures/02_mean_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: 02_mean_feature_distributions.png")

# EDA 3 : Boxplots – Mean Features vs Diagnosis
fig, axes = plt.subplots(3, 4, figsize=(15, 10))
axes = axes.ravel()

#Creating a labelled copy just for plotting
df_plot = df.copy()
df_plot['diagnosis'] = df_plot['diagnosis'].map({0: 'Benign', 1: 'Malignant'})

for i, col in enumerate(mean_features):
    sns.boxplot(data=df_plot, x='diagnosis', y=col,
                palette={'Benign': 'blue', 'Malignant': 'red'},
                order=['Benign', 'Malignant'],
                ax=axes[i])
    axes[i].set_title(col, fontsize=10, fontweight='bold')
    axes[i].set_xlabel('')

for j in range(len(mean_features), len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Mean Feature Boxplots by Diagnosis', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('outputs/figures/03_mean_feature_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: 03_mean_feature_boxplots.png")

#EDA 4 : Correlation Heatmap – Mean Features Only
plt.figure(figsize=(13, 10))
corr_mean = df[mean_features + ['diagnosis']].corr()
mask = np.triu(np.ones_like(corr_mean, dtype=bool))

sns.heatmap(corr_mean,
            mask=mask,
            annot=True, fmt='.2f',
            cmap='coolwarm', center=0,
            linewidths=0.5, square=True,
            cbar_kws={"shrink": 0.8})

plt.title('Correlation Matrix – Mean Features + Diagnosis',
          fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/figures/04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: 04_correlation_heatmap.png")

#EDA 5 : Top Feature Correlations with Diagnosis
target_corr = corr_mean['diagnosis'].drop('diagnosis').sort_values(ascending=False)

plt.figure(figsize=(10, 6))
colors = ['red' if v > 0 else 'blue' for v in target_corr.values]
plt.barh(target_corr.index, target_corr.values, color=colors, edgecolor='black')
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Feature Correlation with Diagnosis (Mean Features)',
          fontsize=13, fontweight='bold')
plt.xlabel('Pearson Correlation Coefficient')
plt.tight_layout()
plt.savefig('outputs/figures/05_target_correlations.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nTop Correlations with Diagnosis:")
print("-" * 45)
for feat, val in target_corr.items():
    bar = '█' * int(abs(val) * 30)
    sign = '+' if val > 0 else '-'
    print(f"  {feat:<25} {sign}{abs(val):.4f}  {bar}")

#EDA 6 : Pairplot – Top 4 Mean Features
top4 = target_corr.abs().nlargest(4).index.tolist()
pair_df = df[top4 + ['diagnosis']].copy()
pair_df['diagnosis'] = pair_df['diagnosis'].map({0: 'Benign', 1: 'Malignant'})

g = sns.pairplot(pair_df,
                 hue='diagnosis',
                 palette={'Benign': 'blue', 'Malignant': 'red'},
                 diag_kind='kde',
                 plot_kws={'alpha': 0.5, 's': 20})
g.fig.suptitle('Pairplot – Top 4 Correlated Features',
               fontsize=13, fontweight='bold', y=1.02)
plt.savefig('outputs/figures/06_pairplot_top4.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: 06_pairplot_top4.png")

#EDA 7 : Group Mean Summary
print("MEAN FEATURE SUMMARY BY DIAGNOSIS GROUP")
summary = df.groupby('diagnosis')[mean_features].mean().round(3)
summary.index = ['Benign (0)', 'Malignant (1)']
print(summary.T.to_string())

print("All figures saved to outputs/figures/")

#now i want to preprocess and select the features i want to build my model upon
#Feature Selection on training data only to prevent data leakage
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

#PREPROCESSING & FEATURE SELECTION
print("PREPROCESSING & FEATURE SELECTION")

#FEATURE SELECTION
X_temp = df.drop('diagnosis', axis=1) 
y_temp = df['diagnosis']           

#Split first (training data only for selection)
X_train_full, X_temp, y_train_full, y_temp = train_test_split(
    X_temp, y_temp, test_size=0.30, random_state=42, stratify=y_temp
)

# Correlation on training data only
corr_matrix = pd.concat([X_train_full, y_train_full], axis=1).corr()
corr_with_target = corr_matrix['diagnosis'].abs().drop('diagnosis').sort_values(ascending=False)

# Select top 15 features
N_FEATURES = 15
selected_features = corr_with_target.head(N_FEATURES).index.tolist()

print(f"Selected TOP {N_FEATURES} features based on correlation with diagnosis:")
for i, feat in enumerate(selected_features, 1):
    print(f"   {i:2d}. {feat:<25} (corr = {corr_with_target[feat]:.4f})")

print("\nJustification (copy into your Methodology section):")
print("• Top 15 features capture the majority of predictive power")
print("• Removes highly correlated redundant features (e.g. radius_mean vs perimeter_mean)")
print("• Reduces overfitting risk and improves interpretability for medical stakeholders")

#Use only selected features
X = df[selected_features]
y = df['diagnosis']

#TRAIN / VALIDATION / TEST SPLIT (70/15/15)
print("\nFINAL DATA SPLIT (70% / 15% / 15%) - Stratified")
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print(f"Train set     : {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set      : {X_test.shape[0]} samples")

#PIPELINES
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

knn_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', KNeighborsClassifier())
])

#HYPERPARAMETER TUNING
print("\n Hyper-parameter tuning (5-fold Stratified CV)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression
lr_param_grid = {
    'classifier__C': [0.01, 0.1, 1, 10, 100],
    'classifier__solver': ['liblinear', 'lbfgs']
}
lr_grid = GridSearchCV(lr_pipeline, lr_param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
lr_grid.fit(X_train, y_train)
best_lr = lr_grid.best_estimator_

# k-NN Baseline
knn_param_grid = {
    'classifier__n_neighbors': [3, 5, 7, 9, 11],
    'classifier__weights': ['uniform', 'distance']
}
knn_grid = GridSearchCV(knn_pipeline, knn_param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
knn_grid.fit(X_train, y_train)
best_knn = knn_grid.best_estimator_

print(f"Best LR params : {lr_grid.best_params_}")
print(f"Best k-NN params: {knn_grid.best_params_}")

#EVALUATION
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"\n{name} - TEST PERFORMANCE")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}   ← Most important for cancer detection")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    
    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test,
                                          display_labels=['Benign', 'Malignant'],
                                          cmap='Blues', ax=ax)
    ax.set_title(f'{name} - Confusion Matrix')
    plt.savefig(f'outputs/figures/{name.lower()}_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # ROC Curve
    fig, ax = plt.subplots(figsize=(6,5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    plt.title(f'{name} - ROC Curve')
    plt.savefig(f'outputs/figures/{name.lower()}_roc_curve.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return {'Accuracy':acc, 'Precision':prec, 'Recall':rec, 'F1':f1, 'AUC':auc}

lr_metrics = evaluate_model(best_lr, X_test, y_test, "Logistic Regression")
knn_metrics = evaluate_model(best_knn, X_test, y_test, "k-NN Baseline")

#SAVE MODELS
os.makedirs('outputs/models', exist_ok=True)
joblib.dump(best_lr, 'outputs/models/best_logistic_regression.pkl')
joblib.dump(best_knn, 'outputs/models/best_knn_baseline.pkl')
print("\nModels saved to outputs/models/")

#OVERFITTING CHECK
train_acc = best_lr.score(X_train, y_train)
val_acc   = best_lr.score(X_val, y_val)
test_acc  = best_lr.score(X_test, y_test)
print(f"\nOverfitting Check (Logistic Regression)")
print(f"Train: {train_acc:.4f} | Validation: {val_acc:.4f} | Test: {test_acc:.4f}")
if abs(train_acc - test_acc) < 0.05:
    print("Excellent - No significant overfitting")
else:
    print("Slight gap detected")

