"""Small 1D-CNN for single-lead ECG windows (target: 10-30k params, < 50 KB int8)."""
from .. import config as C

CLASSES = ["Normal", "AF", "Other", "Noisy"]


def build_cnn(win_len: int = 10 * C.FS_TARGET, n_classes: int = len(CLASSES)):
    import tensorflow as tf
    from tensorflow.keras import layers as L

    inp = L.Input(shape=(win_len, 1))
    x = inp
    for f, k, s in [(8, 15, 2), (16, 9, 2), (24, 7, 2), (32, 5, 2)]:
        x = L.Conv1D(f, k, strides=s, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="cardionode_cnn")
