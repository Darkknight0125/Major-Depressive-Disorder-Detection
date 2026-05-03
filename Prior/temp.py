from scipy.io import loadmat

data = loadmat('./EEG_128channels_resting_lanzhou_2015/EEG_128channels_resting_lanzhou_2015/02010002rest 20150416 1017..mat')

print(data.keys())  # see variables insidet

for key in data.keys():
    print("Key: " + key)
    print("Value: ")
    print(data[key])