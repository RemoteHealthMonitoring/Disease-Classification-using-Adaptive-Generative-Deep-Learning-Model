import keras
from keras import layers, Model
import numpy as np


# Attention Block
def attention_block(x):
    score = layers.Dense(x.shape[-1], activation='softmax')(x)
    x = layers.Multiply()([x, score])
    return x


# Pyramid Encoder
def pyramid_encoder(input_layer, dims):
    x = input_layer
    encoded_layers = []
    for d in dims:
        x = layers.Dense(d, activation='relu')(x)
        encoded_layers.append(x)
    # Concatenate pyramid levels
    encoder_output = layers.Concatenate()(encoded_layers)
    return encoder_output


# Pyramid Decoder
def pyramid_decoder(encoded, dims, out_dim):
    x = encoded
    for d in dims[::-1]:
        x = layers.Dense(d, activation='relu')(x)
    decoded = layers.Dense(out_dim, activation='sigmoid')(x)
    return decoded


def PyCEA_DANet(Data, Target):
    input_dim = Data.shape[1]
    out_dim = Target.shape[1]

    Train_Data = Data.astype('float32') / 255.0

    input_layer = keras.Input(shape=(input_dim,))

    pyramid_dims = [128, 64, 32]

    encoded = pyramid_encoder(input_layer, pyramid_dims)

    attended = attention_block(encoded)

    decoded1 = pyramid_decoder(attended, pyramid_dims, out_dim)
    decoded2 = pyramid_decoder(attended, pyramid_dims, out_dim)
    decoded3 = pyramid_decoder(attended, pyramid_dims, out_dim)

    # Ensemble Fusion
    fused_output = layers.Average()([decoded1, decoded2, decoded3])
    autoencoder = Model(inputs=input_layer, outputs=fused_output)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(
        Train_Data, Target,
        epochs=50,
        batch_size=256,
        shuffle=True,
        verbose=1
    )
    encoder_model = Model(inputs=input_layer, outputs=attended)
    Features = encoder_model.predict(Train_Data)
    return Features

