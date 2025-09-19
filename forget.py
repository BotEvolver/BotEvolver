import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from args import get_args

# read csv
args = get_args()
filename = 'result/'
datapath = filename + 'model_forget.csv'
df = pd.read_csv(datapath, header=0)
n = args.snap_num
data = df['ACC']

# Convert the data into a 10*10 matrix
matrix = data.values.reshape(n, n)
data = matrix

# Create a list of model names and a list of dataset names
model_names = ['Model {}'.format(i+1) for i in range(10)]
dataset_names = ['D {}'.format(i+1) for i in range(10)]

# Draw a heat map
plt.imshow(data, cmap='hot')


plt.xticks(np.arange(len(dataset_names)), dataset_names)
plt.yticks(np.arange(len(model_names)), model_names)

plt.colorbar()

plt.show()