import numpy as np
from keras.models import Sequential, Model
from keras.layers import Dense, Bidirectional, LSTM
from xgboost import XGBClassifier
from Classificaltion_Evaluation import ClassificationEvaluation

def BiLSTM_train(trainX, trainY, testX):
    # Reshape for LSTM/BiLSTM: (samples, timesteps, features)
    trainX = np.reshape(trainX, (trainX.shape[0], 1, trainX.shape[1]))
    testX = np.reshape(testX, (testX.shape[0], 1, testX.shape[1]))
    model = Sequential()
    model.add(Bidirectional(LSTM(64, return_sequences=False),
                            input_shape=(1, trainX.shape[2])))
    model.add(Dense(trainY.shape[1]))   # Output layer
    model.compile(loss="binary_crossentropy", optimizer="adam")
    # Train BiLSTM
    model.fit(trainX, trainY, epochs=3, verbose=0)
    # Feature extractor (output from BiLSTM layer only)
    feature_model = Model(inputs=model.input, outputs=model.layers[0].output)
    # Extract BiLSTM embeddings
    train_features = feature_model.predict(trainX)
    test_features = feature_model.predict(testX)
    return train_features, test_features, model


def Model_XGBoost_BiLSTM(train_data, train_target, test_data, test_target, Activation_Function=None):
    train_features, test_features, lstm_model = BiLSTM_train(
        train_data, train_target, test_data
    )
    xgb = XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss'
    )
    xgb.fit(train_features, np.argmax(train_target, axis=1))
    pred_prob = xgb.predict_proba(test_features)[:, 1]
    min_val = np.min(pred_prob)
    max_val = np.max(pred_prob)
    avg_th = (min_val + max_val) / 2
    pred = np.zeros_like(pred_prob)
    pred[pred_prob >= avg_th] = 1
    pred = pred.reshape(-1, 1)
    Eval = ClassificationEvaluation(test_target, pred)
    return Eval
