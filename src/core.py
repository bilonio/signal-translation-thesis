import tensorflow as tf
from tensorflow.keras import layers, models

def downsample(filters, kernel_size, apply_batchnorm=False):
    initializer = tf.random_normal_initializer(0., 0.02)

    result = models.Sequential()
    result.add(layers.Conv1D(filters, kernel_size, strides=2, padding='same',
                             kernel_initializer=initializer, use_bias=False))
    if apply_batchnorm:
        result.add(layers.BatchNormalization())
    result.add(layers.LeakyReLU())

    return result

def upsample(filters, kernel_size, apply_dropout=False):
    initializer = tf.random_normal_initializer(0., 0.02)

    result = models.Sequential()
    result.add(layers.Conv1DTranspose(filters, kernel_size, strides=2,
                                      padding='same', kernel_initializer=initializer,
                                      use_bias=False))
    result.add(layers.BatchNormalization())
    if apply_dropout:
        result.add(layers.Dropout(0.5))
    result.add(layers.ReLU())

    return result

def build_unet(input_shape, kernel_size, output_channels=1):
    inputs = layers.Input(shape=input_shape)

    down_stack = [
        downsample(64, kernel_size, apply_batchnorm=False),  # (batch_size, 128, 64)
        downsample(128, kernel_size),                        # (batch_size, 64, 128)
        downsample(256, kernel_size),                        # (batch_size, 32, 256)
        downsample(512, kernel_size),                         # (batch_size, 16, 512)
    ]

    up_stack = [
        upsample(512, kernel_size, apply_dropout=True),      # (batch_size, 16, 512)
        upsample(256, kernel_size, apply_dropout=True),      # (batch_size, 32, 256)
        upsample(128, kernel_size),                          # (batch_size, 64, 128)
        upsample(64, kernel_size),                           # (batch_size, 128, 64)
    ]

    last = layers.Conv1DTranspose(output_channels, kernel_size, strides=2,
                                  padding='same', activation='linear')  # (batch_size, 256, output_channels)

    x = inputs
    skips = []


    for down in down_stack:
        x = down(x)
        skips.append(x)

    skips = reversed(skips[:-1])

    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = layers.Concatenate()([x, skip])

    x = last(x)

    return models.Model(inputs=inputs, outputs=x)

def build_autoencoder(input_shape, output_channels):
    inputs = layers.Input(shape=input_shape)

    down_stack = [
        downsample(64, 3, apply_batchnorm=False),  # (batch_size, 128, 64)
        downsample(128, 3),                        # (batch_size, 64, 128)
        downsample(256, 3),                        # (batch_size, 32, 256)
        downsample(512, 3),                         # (batch_size, 16, 512)
    ]

    up_stack = [
        upsample(256, 3, apply_dropout=True),      # (batch_size, 32, 256)
        upsample(128, 3),                          # (batch_size, 64, 128)
        upsample(64, 3),                           # (batch_size, 128, 64)
    ]

    last = layers.Conv1DTranspose(output_channels, 3, strides=2,
                                  padding='same', activation='linear')  # (batch_size, 256, output_channels)

    x = inputs


    for down in down_stack:
        x = down(x)

    for up in up_stack:
        x = up(x)

    x = last(x)

    return models.Model(inputs=inputs, outputs=x)