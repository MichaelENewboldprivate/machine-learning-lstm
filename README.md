The project uses TensorFlow to implement an LSTM architecture. Which is used to train a model for the prediction of future crime waves using the City of LA crime data linked here: https://catalog.data.gov/dataset/crime-data-from-2020-to-present



A note on the performance this model preforms slightly better than naive baseline, and 90% of the time can get within plus or minus 100 crimes of the actual data point.



Another note, the python version used to preform these functions are 3.8, this is the reason why the requirements listed next cause an issue if you are using newer versions. Due to the fact that TensorFlow is using older calls that only work on the version listed and before, this program I would not consider safe to be published publicly due to it being many security updates behind in its dependencies. 


Make sure to install the dependencies using pip install 

-r requirements.txt


In order to run the program you must go to the source directory. Then find train.py, if you do not intent to change the model architecture this file is all you will need. In this file there are the following lines which you can modify to change the parameters of the architecture:
# Configuration

DATA\_PATH = 'data/raw/Crime\_Data\_from\_2020\_to\_Present.csv'

YEARS\_TO\_KEEP = None # If you make this an integer value it will grab only that amount of relevant years IE 1 = only 2024-2025

SEQUENCE\_LENGTH = 30 

LSTM\_UNITS = 128

EPOCHS = 100 

BATCH\_SIZE = 64



In order to use the covid data (2020) you must go into /src/models/fix\_data\_loading\_final.py find the year filter (line 36) and change it to include the year 2020. {This is not done by default because that data skews the model soo hard that the entire model becomes basically unusable \[If you look at the presentation provided the early data is what happens when you include that data.]}



To run the model simply run train.py, as it works as the main function of the program. It will automatically call all the sub programs required. 



If you need to change the raw data it can be found in data/raw/Crime\_Data\_from\_2020\_to\_Present.csv if you do so you will need to change the DATA\_PATH variable in train.py