import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score
from imblearn.over_sampling import SMOTE
import sys
import os
sys.path.append('../scripts')
from backtesting import backtest_signals

def load_data(file_path, exclude_cols):
    df = pd.read_csv(file_path)
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]
    return df, feature_cols

def train_model(X, y):
    X = X.fillna(X.mean())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    X_train = X_train.fillna(X_train.mean())
    X_test = X_test.fillna(X_test.mean())
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    clf = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    clf.fit(X_res, y_res)
    return clf, X_test, y_test

def save_model(model, path):
    with open(path, 'wb') as f:
        pickle.dump(model, f)

def kfold_evaluate(X, y, k=5):
    X = X.fillna(X.mean())
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    f1_list, recall_list, precision_list = [], [], []
    for fold, (train_idx, test_idx) in enumerate(kf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        X_train = X_train.fillna(X_train.mean())
        X_test = X_test.fillna(X_test.mean())
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        clf = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
        clf.fit(X_res, y_res)
        y_pred = clf.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
        recall = recall_score(y_test, y_pred, average='binary', zero_division=0)
        precision = precision_score(y_test, y_pred, average='binary', zero_division=0)
        f1_list.append(f1)
        recall_list.append(recall)
        precision_list.append(precision)
        print(f"Fold {fold}: F1={f1:.4f}, Recall={recall:.4f}, Precision={precision:.4f}")
    print(f"\nK-fold 平均 F1-score: {np.mean(f1_list):.4f}")
    print(f"K-fold 平均 Recall: {np.mean(recall_list):.4f}")
    print(f"K-fold 平均 Precision: {np.mean(precision_list):.4f}")

def main():
    file_path = 'data/data_features.csv'
    exclude_cols = ['Date', 'swing_high', 'swing_low']
    df, feature_cols = load_data(file_path, exclude_cols)
    # 訓練並儲存 swing_high 模型
    print("\n=== swing_high 模型訓練與評估 ===")
    clf_high, X_test_high, y_test_high = train_model(df[feature_cols], df['swing_high'])
    save_model(clf_high, 'models/model_high.pkl')
    print(confusion_matrix(y_test_high, clf_high.predict(X_test_high)))
    print(classification_report(y_test_high, clf_high.predict(X_test_high), digits=4))
    kfold_evaluate(df[feature_cols], df['swing_high'], k=5)
    # 訓練並儲存 swing_low 模型
    print("\n=== swing_low 模型訓練與評估 ===")
    clf_low, X_test_low, y_test_low = train_model(df[feature_cols], df['swing_low'])
    save_model(clf_low, 'models/model_low.pkl')
    print(confusion_matrix(y_test_low, clf_low.predict(X_test_low)))
    print(classification_report(y_test_low, clf_low.predict(X_test_low), digits=4))
    kfold_evaluate(df[feature_cols], df['swing_low'], k=5)
    # 測試集預測與回測
    pred_high = clf_high.predict(X_test_high)
    pred_low = clf_low.predict(X_test_low)
    backtest_signals(df, X_test_high.index, pred_high, pred_low, close_col=feature_cols[0], open_col='Open', initial_capital=100000)

if __name__ == '__main__':
    main()
