from sklearn.preprocessing import LabelEncoder
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import os
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, \
    accuracy_score, auc, f1_score


def evluation(y_test, y_pred, y_pred_probabilities):
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    # 计算AUC
    f1 = 2 * (precision * recall) / (precision + recall)
    AUC = roc_auc_score(y_test, y_pred_probabilities[:, 1])
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    FPR = fp / (fp + tn)
    precision2, recall2, thresholds = precision_recall_curve(y_test, y_pred_probabilities[:, 1])
    prc_auc = auc(recall2, precision2)
    print('_____________dataset' + str(1) + '_____________')
    print("True Positives:", tp)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("F1 Score:", f1)
    print("AUC:", AUC)
    print("prc_auc:", prc_auc)
    print("Accuracy:", accuracy)
    print("precision:", precision)
    print("recall:", recall)
    print("FPR:", FPR)


data = pd.read_csv("combined-1.csv", low_memory=False)
df = data
features = ["StartTime", "Dur", "Proto", "Dir", "Sport", "Dport", "ActivityLabel"]
data = data[features]
data = data.copy()
#one-hot
non_numeric_features = ["StartTime"]
for feature in non_numeric_features:
    encoder = LabelEncoder()
    data.loc[:, feature] = encoder.fit_transform(data.loc[:, feature])
X = data.iloc[:, :-1]
y = data["ActivityLabel"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.01, random_state=42)

print('start training')

# model = MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=500)
# model = RandomForestClassifier(n_estimators=200, max_depth=10)
model = xgb.XGBClassifier(learning_rate=0.1, n_estimators=200, max_depth=10)
# model = SVC()


model.fit(X_train, y_train)
joblib.dump(model, "XGBoost_model.pkl")
print('start testing')
y_pred = model.predict(X)
y_pred_probabilities = model.predict_proba(X)
srcnodes = df['SrcAddr']
dstnodes = df['DstAddr']
all_ip = []
for i in range(len(srcnodes)):
    all_ip.append(srcnodes[i])
    all_ip.append(dstnodes[i])
all_ip = pd.Series(all_ip)
ip_mapping = {index: int(i) for i, index in enumerate(all_ip.unique())}
ActivityLabel = torch.IntTensor(data['ActivityLabel'])
ip_index = torch.FloatTensor(np.arange(len(ip_mapping)))

src_ip = [ip_mapping[index] for index in df['SrcAddr']]
dst_ip = [ip_mapping[index] for index in df['DstAddr']]
ip_label = np.zeros(len(ip_index), dtype=int)
ip_pred_label = np.zeros(len(ip_index), dtype=int)
ip_pred_probabilities = np.zeros((len(ip_index), 2), dtype=int)
for i in range(len(src_ip)):
    if ActivityLabel[i] == 1:
        ip_label[src_ip[i]] = ActivityLabel[i]
        ip_label[dst_ip[i]] = ActivityLabel[i]
    if y_pred[i] == 1:
        ip_pred_label[src_ip[i]] = y_pred[i]
        ip_pred_label[dst_ip[i]] = y_pred[i]
        ip_pred_probabilities[src_ip[i]] = y_pred_probabilities[i]
        ip_pred_probabilities[dst_ip[i]] = y_pred_probabilities[i]
evluation(y, y_pred, y_pred_probabilities)
evluation(ip_label, ip_pred_label, ip_pred_probabilities)

