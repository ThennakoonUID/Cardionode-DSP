"""Post-training int8 quantization + size/accuracy report.

Usage: python -m cardionode.ml.quantize --model models/cnn_float.keras --calib models/test_split.npz
"""
import argparse
import os
import numpy as np


def main():
    import tensorflow as tf
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", default="models/cnn_int8.tflite")
    a = ap.parse_args()

    model = tf.keras.models.load_model(a.model)
    d = np.load(a.calib)
    X, y = d["X"].astype("float32"), d["y"]

    def rep():
        for i in range(min(200, len(X))):
            yield [X[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    open(a.out, "wb").write(tfl)

    it = tf.lite.Interpreter(model_content=tfl)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s, z = inp["quantization"]
    correct = 0
    for xi, yi in zip(X, y):
        it.set_tensor(inp["index"], np.clip(np.round(xi / s + z), -128, 127).astype(np.int8)[None])
        it.invoke()
        correct += int(np.argmax(it.get_tensor(out["index"])) == yi)
    print(f"int8 size: {os.path.getsize(a.out)/1024:.1f} KB | int8 accuracy: {correct/len(X):.3f}")
    print(f"float accuracy: {model.evaluate(X[..., None], y, verbose=0)[1]:.3f}")


if __name__ == "__main__":
    main()
