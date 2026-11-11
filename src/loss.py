import tensorflow as tf

def gradient_loss(y_true, y_pred):
    dy_true = y_true[:, 1:, :] - y_true[:, :-1, :]
    dy_pred = y_pred[:, 1:, :] - y_pred[:, :-1, :]
    return tf.reduce_mean(tf.square(dy_true - dy_pred))

def spectral_loss(y_true, y_pred):
    y_true_t = tf.transpose(y_true, perm=[0, 2, 1])
    y_pred_t = tf.transpose(y_pred, perm=[0, 2, 1])
    Y_true = tf.signal.rfft(y_true_t)
    Y_pred = tf.signal.rfft(y_pred_t)
    mag_true = tf.abs(Y_true)
    mag_pred = tf.abs(Y_pred)
    return tf.reduce_mean(tf.square(mag_true - mag_pred))

def combined_loss(y_true, y_pred, alpha=0.5, beta=0.1):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    grad = gradient_loss(y_true, y_pred)
    spec = spectral_loss(y_true, y_pred)
    return mse + alpha * grad + beta * spec 

def mae_x(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true[:, :, 0] - y_pred[:, :, 0]))

def mae_y(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true[:, :, 1] - y_pred[:, :, 1]))

def mae_z(y_true,y_pred):
    return tf.reduce_mean(tf.abs(y_true[:,:,2]-y_pred[:,:,2]))

def mse_x(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true[:,:,0]-y_pred[:,:,0]))

def mse_y(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true[:,:,1]-y_pred[:,:,1]))

def mse_z(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true[:,:,2]-y_pred[:,:,2]))