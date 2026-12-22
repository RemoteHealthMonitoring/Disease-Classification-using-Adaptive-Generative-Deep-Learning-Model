import numpy as np
from keras import Sequential
from keras.layers import Bidirectional, GRU, Dropout, Dense
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_GRU(X_train, y_train, X_test, Y_test, sol=None):
    print('Model_ABGRU')
    if sol is None:
        sol = [y_train.shape[1], 5, 50]  # Ensure the output units match y_train shape
    Train_Data = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
    Test_Data = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

    # The Bidirectional GRU architecture
    regressorGRU = Sequential()

    # First Bidirectional GRU layer with Dropout regularisation
    regressorGRU.add(Bidirectional(GRU(units=10, return_sequences=True, activation='tanh'),
                                   input_shape=(1, Train_Data.shape[2])))
    regressorGRU.add(Dropout(0.2))

    # The output layer with units matching y_train's second dimension
    regressorGRU.add(Dense(y_train.shape[1]))

    # Compiling the RNN
    regressorGRU.compile(optimizer='adam', loss='mean_squared_error')

    Train_Data = np.asarray(Train_Data).astype(np.float32)
    TestX = np.asarray(Test_Data).astype(np.float32)

    regressorGRU.fit(Train_Data, y_train, epochs=5, steps_per_epoch=5, batch_size=5)

    pred = regressorGRU.predict(TestX)
    pred = np.reshape(pred, (pred.shape[0], pred.shape[2]))
    min_val = np.min(pred)
    max_val = np.max(pred)
    avg = (min_val + max_val) / 2
    pred[pred >= avg] = 1
    pred[pred < avg] = 0

    Eval = ClassificationEvaluation(pred, Y_test)

    return Eval
