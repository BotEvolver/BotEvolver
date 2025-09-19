import json
import pickle
import os

count_0 = 0
count_1 = 0

with open(os.path.join("database", "real_database_label") + ".json", 'r') as f:
    for line in f:
        try:
            obj = json.loads(line)
            value = obj.get(list(obj.keys())[0])

            if value == 0:
                count_0 += 1
            elif value == 1:
                count_1 += 1
        except json.JSONDecodeError:
            print("JSON error:", line)

total = count_0 + count_1
ratio_0 = count_0 / total
ratio_1 = count_1 / total

print("ratio0：", count_0)
print("ratio1：", count_1)


with open(os.path.join("database", 'botnetdatabase.pkl'), 'rb') as pkl_file:
    botnetdatabase = pickle.load(pkl_file)

with open(os.path.join("database", "database_label") + ".json", "r") as json_file:
    json_data = json_file.read()
    database_label = json.loads(json_data)

with open(os.path.join("database", "real_database_label") + ".json", "r") as json_file:
    json_data = json_file.read()
    real_database_label = json.loads(json_data)
print('over')