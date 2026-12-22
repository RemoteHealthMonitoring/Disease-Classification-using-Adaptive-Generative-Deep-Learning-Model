import numpy as np
from keras import Input, Model
from keras.layers import (
    LSTM, GRU, Dense, Bidirectional,
    Dropout, Concatenate
)
from keras.optimizers import Adam
from keras.callbacks import ReduceLROnPlateau
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_AGenDRNN(train_data, train_target, test_data, test_target,m, sol=None):
    # sol = [Hidden Neurons, Learning Rate, Steps per Epoch]
    if sol is None:
        sol = [5, 0.01, 100]

    pred = AGenDRNN_train(train_data, train_target, test_data, sol)

    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0

    Eval = ClassificationEvaluation(test_target, pred)
    return Eval, pred


def AGenDRNN_train(trainX, trainY, testX, sol):
    trainX = np.asarray(trainX).reshape((trainX.shape[0], 1, trainX.shape[1])).astype('float32')
    testX = np.asarray(testX).reshape((testX.shape[0], 1, testX.shape[1])).astype('float32')
    feature_dim = trainX.shape[2]
    output_dim = trainY.shape[1]
    inp = Input(shape=(1, feature_dim))
    x1 = Bidirectional(LSTM(sol[0], return_sequences=True))(inp)
    x1 = Dropout(0.25)(x1)
    x2 = GRU(sol[0], return_sequences=False)(x1)
    x2 = Dropout(0.25)(x2)
    g1 = Dense(sol[0] * 2, activation='relu')(x2)
    g2 = Dense(sol[0], activation='relu')(g1)
    # Skip connection
    merged = Concatenate()([x2, g2])
    # Output layer
    out = Dense(output_dim, activation="sigmoid")(merged)
    model = Model(inputs=inp, outputs=out)
    # Optimizer with sol learning rate
    opt = Adam(learning_rate=sol[1])
    model.compile(loss="binary_crossentropy", optimizer=opt)
    # Adaptive LR scheduler
    lr_scheduler = ReduceLROnPlateau(
        monitor="loss",
        factor=0.5,
        patience=5,
        min_lr=1e-5,
        verbose=1
    )
    model.fit(
        trainX, trainY,
        epochs=30,
        batch_size=24,
        steps_per_epoch=sol[2],
        verbose=2,
        callbacks=[lr_scheduler]
    )
    # Predict
    testPredict = model.predict(testX)
    return testPredict
