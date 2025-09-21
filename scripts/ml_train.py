import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score, roc_curve, auc, precision_recall_curve
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 全局 log 文件
log_file = None

def log_message(message):
    """將消息寫入 log 文件"""
    if log_file:
        log_file.write(message + '\n')

def load_data(file_path, exclude_cols):
    df = pd.read_csv(file_path)
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]
    return df, feature_cols

def train_model(X, y, use_smote=True):
    """訓練隨機森林分類器，使用時序 k 折交叉驗證"""
    X = X.fillna(X.mean())

    log_message(f"原始數據類別分佈: {y.value_counts().to_dict()}")

    # 標準化特徵
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    # 使用時序分割
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []

    log_message("開始時序 5 折交叉驗證...")

    for fold, (train_index, test_index) in enumerate(tscv.split(X_scaled)):
        X_train_fold, X_test_fold = X_scaled.iloc[train_index], X_scaled.iloc[test_index]
        y_train_fold, y_test_fold = y.iloc[train_index], y.iloc[test_index]

        log_message(f"折疊 {fold + 1}: 訓練集大小 {len(X_train_fold)}, 測試集大小 {len(X_test_fold)}")
        log_message(f"訓練集類別分佈: {y_train_fold.value_counts().to_dict()}")

        # 處理類別不平衡
        if use_smote and y_train_fold.sum() > 0:
            try:
                k_neighbors = min(5, y_train_fold.sum() - 1)
                if k_neighbors >= 1:
                    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_fold, y_train_fold)
                    log_message(f"SMOTE後訓練集類別分佈: {pd.Series(y_train_resampled).value_counts().to_dict()}")
                else:
                    log_message("正樣本數量太少，跳過SMOTE")
                    X_train_resampled, y_train_resampled = X_train_fold, y_train_fold
            except Exception as e:
                log_message(f"SMOTE失敗: {e}, 使用原始數據")
                X_train_resampled, y_train_resampled = X_train_fold, y_train_fold
        else:
            X_train_resampled, y_train_resampled = X_train_fold, y_train_fold

        # 訓練模型
        clf = RandomForestClassifier(
            n_estimators=256,
            max_depth=8,
            min_samples_split=8,
            min_samples_leaf=4,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        clf.fit(X_train_resampled, y_train_resampled)

        # 評估
        y_pred_fold = clf.predict(X_test_fold)
        f1 = f1_score(y_test_fold, y_pred_fold, average='weighted')
        cv_scores.append(f1)
        log_message(f"折疊 {fold + 1} F1 分數: {f1:.4f}")

    log_message(f"交叉驗證 F1 分數: {cv_scores}")
    log_message(f"平均 F1 分數: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores) * 2:.4f})")

    # 使用最後一個折疊作為最終訓練集
    train_index, test_index = list(tscv.split(X_scaled))[-1]
    X_train, X_test = X_scaled.iloc[train_index], X_scaled.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # 最終訓練
    if use_smote and y_train.sum() > 0:
        try:
            k_neighbors = min(5, y_train.sum() - 1)
            if k_neighbors >= 1:
                smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            else:
                X_train_resampled, y_train_resampled = X_train, y_train
        except Exception as e:
            X_train_resampled, y_train_resampled = X_train, y_train
    else:
        X_train_resampled, y_train_resampled = X_train, y_train

    clf = RandomForestClassifier(
        n_estimators=256,
        max_depth=8,
        min_samples_split=8,
        min_samples_leaf=4,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    clf.fit(X_train_resampled, y_train_resampled)

    return clf, scaler, X_test, y_test

def analyze_feature_importance(model, feature_cols, model_name):
    """分析並顯示特徵重要性"""
    log_message(f"\n=== {model_name} 特徵重要性分析 ===")

    # 獲取特徵重要性
    feature_importance = model.feature_importances_

    # 創建特徵重要性DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': feature_importance
    })

    # 按重要性排序
    importance_df = importance_df.sort_values('importance', ascending=False)

    # 顯示前20個最重要的特徵
    log_message("前20個最重要的特徵:")
    for idx, row in importance_df.head(20).iterrows():
        log_message(f"{row['feature']}: {row['importance']:.6f}")

    # 顯示重要性統計
    log_message(f"\n特徵重要性統計:")
    log_message(f"平均重要性: {importance_df['importance'].mean():.6f}")
    log_message(f"中位數重要性: {importance_df['importance'].median():.6f}")
    log_message(f"最大重要性: {importance_df['importance'].max():.6f}")
    log_message(f"最小重要性: {importance_df['importance'].min():.6f}")

    # 計算累計重要性
    importance_df['cumulative_importance'] = importance_df['importance'].cumsum()
    top_features_80 = (importance_df['cumulative_importance'] <= 0.8).sum()
    log_message(f"前 {top_features_80} 個特徵覆蓋了80%的總重要性")

    # 保存特徵重要性到CSV文件
    importance_df.to_csv(f'feature_importance_{model_name.lower()}.csv', index=False)
    log_message(f"特徵重要性已保存到 feature_importance_{model_name.lower()}.csv")

    return importance_df

def plot_feature_importance(importance_df, model_name, top_n=20):
    """繪製特徵重要性圖表"""
    plt.figure(figsize=(12, 8))

    # 選擇前N個最重要的特徵
    top_features = importance_df.head(top_n)

    # 創建水平條形圖
    bars = plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Feature Importance - {model_name}')
    plt.gca().invert_yaxis()  # 最重要的特徵在頂部

    # 添加數值標籤
    for i, (idx, row) in enumerate(top_features.iterrows()):
        plt.text(row['importance'] + 0.001, i, f"{row['importance']:.4f}", va='center')

    plt.tight_layout()
    plt.savefig(f'feature_importance_{model_name.lower()}_plot.png', dpi=300, bbox_inches='tight')
    plt.show()

    log_message(f"特徵重要性圖表已保存到 feature_importance_{model_name.lower()}_plot.png")

def save_model(model, scaler, path):
    """保存模型和標準化器"""
    with open(path, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)


def backtest_signals(df, test_idx, pred_high, pred_low, close_col='Close', open_col='Open', initial_capital=100000):
    capital = initial_capital
    position = 0
    trade_log = []
    for i, idx in enumerate(test_idx):
        # 買進訊號
        if pred_low[i] == 1 and position == 0:
            if idx + 1 < len(df):
                next_open = df.iloc[idx+1][open_col]
                position = capital // next_open
                capital -= position * next_open
                trade_log.append(f"{df.iloc[idx+1]['Date']} 買入 {position} 股 @ {next_open}")
        # 賣出訊號
        elif pred_high[i] == 1 and position > 0:
            if idx + 1 < len(df):
                next_open = df.iloc[idx+1][open_col]
                capital += position * next_open
                trade_log.append(f"{df.iloc[idx+1]['Date']} 賣出 {position} 股 @ {next_open}")
                position = 0
    # 最後一天結算
    if position > 0:
        capital += position * df.iloc[test_idx[-1]][close_col]
        trade_log.append(f"{df.iloc[test_idx[-1]]['Date']} 結算 {position} 股 @ {df.iloc[test_idx[-1]][close_col]}")
        position = 0
    log_message("\n測試集預測訊號回測結果：")
    for log in trade_log:
        log_message(log)
    log_message(f"最終資金：{capital}")

def predict_with_threshold(model, scaler, X, threshold=0.5):
    """使用自定義閾值進行預測，減少 false positives"""
    X_scaled = scaler.transform(X)
    # 確保 X_scaled 是 DataFrame 以匹配訓練時的格式
    if hasattr(X, 'columns'):
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    proba = model.predict_proba(X_scaled)[:, 1]  # 正類概率

    # 調試信息
    log_message(f"預測概率統計: min={proba.min():.4f}, max={proba.max():.4f}, mean={proba.mean():.4f}")
    log_message(f"概率 > 0.5 的樣本數: {(proba > 0.5).sum()}")
    log_message(f"概率 > {threshold} 的樣本數: {(proba > threshold).sum()}")

    return proba, (proba >= threshold).astype(int)

def plot_evaluation_curves(y_test_high, proba_high, y_test_low, proba_low):
    """畫 ROC 和 Precision-Recall 曲線"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # swing_high ROC
    fpr_high, tpr_high, _ = roc_curve(y_test_high, proba_high)
    roc_auc_high = auc(fpr_high, tpr_high)
    axes[0, 0].plot(fpr_high, tpr_high, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc_high:.2f})')
    axes[0, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0, 0].set_xlim([0.0, 1.0])
    axes[0, 0].set_ylim([0.0, 1.05])
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('Swing High ROC Curve')
    axes[0, 0].legend(loc="lower right")

    # swing_high Precision-Recall
    precision_high, recall_high, _ = precision_recall_curve(y_test_high, proba_high)
    pr_auc_high = auc(recall_high, precision_high)
    axes[0, 1].plot(recall_high, precision_high, color='blue', lw=2, label=f'PR curve (area = {pr_auc_high:.2f})')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Swing High Precision-Recall Curve')
    axes[0, 1].legend(loc="lower left")

    # swing_low ROC
    fpr_low, tpr_low, _ = roc_curve(y_test_low, proba_low)
    roc_auc_low = auc(fpr_low, tpr_low)
    axes[1, 0].plot(fpr_low, tpr_low, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc_low:.2f})')
    axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1, 0].set_xlim([0.0, 1.0])
    axes[1, 0].set_ylim([0.0, 1.05])
    axes[1, 0].set_xlabel('False Positive Rate')
    axes[1, 0].set_ylabel('True Positive Rate')
    axes[1, 0].set_title('Swing Low ROC Curve')
    axes[1, 0].legend(loc="lower right")

    # swing_low Precision-Recall
    precision_low, recall_low, _ = precision_recall_curve(y_test_low, proba_low)
    pr_auc_low = auc(recall_low, precision_low)
    axes[1, 1].plot(recall_low, precision_low, color='blue', lw=2, label=f'PR curve (area = {pr_auc_low:.2f})')
    axes[1, 1].set_xlim([0.0, 1.0])
    axes[1, 1].set_ylim([0.0, 1.05])
    axes[1, 1].set_xlabel('Recall')
    axes[1, 1].set_ylabel('Precision')
    axes[1, 1].set_title('Swing Low Precision-Recall Curve')
    axes[1, 1].legend(loc="lower left")

    plt.tight_layout()
    plt.savefig('evaluation_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    global log_file
    log_file = open('ml_train_log.txt', 'w', encoding='utf-8')

    file_path = 'data/data_final.csv'
    exclude_cols = ['Date', 'swing_high', 'swing_low']
    df, feature_cols = load_data(file_path, exclude_cols)

    # 訓練並儲存 swing_high 模型
    log_message("\n=== swing_high 模型訓練與評估 ===")
    clf_high, scaler_high, X_test_high, y_test_high = train_model(df[feature_cols], df['swing_high'])

    # 使用較低閾值來平衡 precision 和 recall
    threshold_high = 0.12  # 降低閾值以檢測更多訊號
    proba_high, y_pred_high = predict_with_threshold(clf_high, scaler_high, X_test_high, threshold_high)

    log_message(f"使用閾值 {threshold_high} 的預測結果:")
    log_message(str(confusion_matrix(y_test_high, y_pred_high)))
    log_message(classification_report(y_test_high, y_pred_high, digits=4))

    # 保存模型和scaler
    save_model(clf_high, scaler_high, 'models/model_high.pkl')

    # 分析特徵重要性
    importance_df_high = analyze_feature_importance(clf_high, feature_cols, "Swing_High")

    # 繪製特徵重要性圖表
    plot_feature_importance(importance_df_high, "Swing_High")

    # 訓練並儲存 swing_low 模型
    log_message("\n=== swing_low 模型訓練與評估 ===")
    clf_low, scaler_low, X_test_low, y_test_low = train_model(df[feature_cols], df['swing_low'])

    threshold_low = 0.12  # 降低閾值以檢測更多訊號
    proba_low, y_pred_low = predict_with_threshold(clf_low, scaler_low, X_test_low, threshold_low)

    log_message(f"使用閾值 {threshold_low} 的預測結果:")
    log_message(str(confusion_matrix(y_test_low, y_pred_low)))
    log_message(classification_report(y_test_low, y_pred_low, digits=4))

    # 保存模型和scaler
    save_model(clf_low, scaler_low, 'models/model_low.pkl')

    # 分析特徵重要性
    importance_df_low = analyze_feature_importance(clf_low, feature_cols, "Swing_Low")

    # 繪製特徵重要性圖表
    plot_feature_importance(importance_df_low, "Swing_Low")

    # 畫評估曲線
    plot_evaluation_curves(y_test_high, proba_high, y_test_low, proba_low)

    # 測試集預測與回測
    _, pred_high = predict_with_threshold(clf_high, scaler_high, X_test_high, threshold_high)
    _, pred_low = predict_with_threshold(clf_low, scaler_low, X_test_low, threshold_low)

    backtest_signals(df, X_test_high.index, pred_high, pred_low, close_col=feature_cols[0], open_col='Open', initial_capital=100000)

    log_file.close()
    print("訓練完成，詳細輸出已保存到 ml_train_log.txt")

if __name__ == '__main__':
    main()
