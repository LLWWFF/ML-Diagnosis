import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle 

# 加载数据集并进行标签编码，将 'FF' 映射为 0，'F' 映射为 1
data = pd.read_csv('/Users/lwf/Downloads/ML-Diagnosis-main/ML-Diagnosis-main/data/data-shuff.csv')
data['label'] = data['label'].map({'FF': 0, 'F': 1})

# 提取标签向量 y 和特征矩阵 X
y = data['label'].values.reshape(-1, 1)
features = data[['sum_PMC', 'sum_MM*', 'degree', 'ratio_PMC', 'ratio_MM*', 'diff_PMC', 'diff_MM*']]
X = features

# 划分训练集和验证集，比例为 8:2
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 对特征进行标准化处理，仅使用训练集拟合 scaler，避免数据泄露
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# 为训练集和验证集添加偏置项（全1列），以便在矩阵运算中同时处理截距
X_train_final = np.hstack((np.ones((X_train_scaled.shape[0], 1)), X_train_scaled))
X_val_final = np.hstack((np.ones((X_val_scaled.shape[0], 1)), X_val_scaled))

# 初始化模型参数：权重向量 w，学习率及迭代次数
np.random.seed(42)
w = np.random.randn(X_train_final.shape[1], 1)
learning_rate = 0.1
iterations = 1001

# 初始化用于记录训练过程的列表
train_losses = []
val_losses = []
iterations_list = []

# 执行梯度下降算法进行逻辑回归模型训练
for i in range(1,iterations):
    # 前向传播：计算线性组合 z 和 sigmoid 激活值 h
    z = np.dot(X_train_final, w)
    h = 1 / (1 + np.exp(-z))
    
    # 计算交叉熵损失函数
    loss = -np.mean(y_train * np.log(h) + (1 - y_train) * np.log(1 - h))
    
    # 计算梯度并更新权重
    gradient = np.dot(X_train_final.T, (h - y_train)) / len(y_train)
    w -= learning_rate * gradient
    
    # 每隔20次迭代或首次迭代时，评估验证集性能并记录日志
    if i % 20 == 0 or i == 1:
        z_val = np.dot(X_val_final, w)
        h_val = 1 / (1 + np.exp(-z_val))
        val_loss = -np.mean(y_val * np.log(h_val) + (1 - y_val) * np.log(1 - h_val))
        
        # 根据概率阈值 0.5 生成预测标签
        y_val_pred = (h_val >= 0.5).astype(int)
        
        train_losses.append(loss)
        val_losses.append(val_loss)
        iterations_list.append(i)
        
        val_accuracy = accuracy_score(y_val, y_val_pred)
        print(f'Iteration {i}, Train Loss: {loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')

# 将训练过程中的损失数据保存为 CSV 文件
loss_df = pd.DataFrame({
    'Iteration': iterations_list,
    'Train Loss': train_losses,
    'Validation Loss': val_losses
})
loss_df.to_csv('training_loss_data.csv', index=False)

# 绘制训练损失和验证损失随迭代次数变化的曲线图
plt.figure(figsize=(10, 6))
plt.plot(iterations_list, train_losses, 'b-o', label='Train Loss')
plt.plot(iterations_list, val_losses, 'r--s', label='Val Loss')
plt.xlabel('Iterations', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training & Validation Loss Curve', fontsize=14)
plt.legend()
plt.grid(linestyle='--', alpha=0.7)
plt.show()


def predict(X_new, scaler, w):
    """
    使用训练好的逻辑回归模型对新数据进行预测。

    参数:
    X_new (array-like): 新的输入特征数据，形状为 (n_samples, n_features)。
    scaler (StandardScaler): 用于特征标准化的 scaler 对象，需与训练时一致。
    w (numpy.ndarray): 训练得到的模型权重向量，包含偏置项，形状为 (n_features + 1, 1)。

    返回:
    numpy.ndarray: 预测的类别标签数组，值为 0 或 1，形状为 (n_samples, 1)。
    """
    # 对输入数据进行标准化
    X_scaled = scaler.transform(X_new)
    
    # 添加偏置项列
    X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
    
    # 计算预测概率
    proba = 1 / (1 + np.exp(-np.dot(X_b, w)))
    
    # 根据阈值 0.5 返回整数类别标签
    return (proba >= 0.5).astype(int)

# 使用封装好的预测函数对验证集进行预测
y_val_pred = predict(X_val, scaler, w)

# 计算混淆矩阵并保存为 CSV 文件
cm = confusion_matrix(y_val, y_val_pred)
cm_df = pd.DataFrame(cm,
                    index=['True FF (0)', 'True F (1)'],
                    columns=['Predicted FF (0)', 'Predicted F (1)'])
cm_df.to_csv('confusion_matrix.csv')

# 绘制混淆矩阵的热力图
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['FF (0)', 'F (1)'],
            yticklabels=['FF (0)', 'F (1)'])
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix', fontsize=14)
plt.show()

# 分析特征重要性：基于权重的绝对值大小进行排序
feature_names = features.columns.tolist()
weights = w.ravel()[1:]  # 排除偏置项
importance = np.abs(weights)
sorted_idx = np.argsort(importance)
sorted_features = [feature_names[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

# 保存特征重要性数据到 CSV 文件
importance_df = pd.DataFrame({
    'Feature': sorted_features,
    'Absolute Importance': sorted_importance
})
importance_df.to_csv('feature_importance.csv', index=False)

# 绘制特征重要性横向条形图
plt.figure(figsize=(10, 6))
plt.barh(sorted_features, sorted_importance, color='steelblue')
plt.xlabel('Absolute Weight Importance', fontsize=12)
plt.title('Feature Importance Ranking', fontsize=14)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 计算各项分类评估指标
accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred)
recall = recall_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)

# 保存评估指标到 CSV 文件
metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Value': [accuracy, precision, recall, f1]
})
metrics_df.to_csv('performance_metrics.csv', index=False)


print('\n验证集评估指标:')
print(f'准确度 (Accuracy): {accuracy:.4f}')
print(f'精确度 (Precision): {precision:.4f}')
print(f'召回率 (Recall): {recall:.4f}')
print(f'F1值 (F1 Score): {f1:.4f}')

# 序列化保存模型权重和 scaler 对象，以便后续加载使用
model_data = {
    'weights': w,
    'scaler': scaler
}

with open('trained_logistic_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("模型已保存为 trained_logistic_model_kkkk.pkl")