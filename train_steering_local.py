#!/usr/bin/env python
"""
Local steering angle prediction model trainer - no ZMQ dependency
Compatible with Python 2.7 and Keras 1.0.6
"""
from __future__ import print_function
import os
import argparse
import json
import numpy as np
import h5py
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Lambda, ELU
from keras.layers.convolutional import Convolution2D


DATA_DIR = "/home/wang-yu-xuan/video_to_scalar_regression/data/comma_ai"
CAMERA_DIR = os.path.join(DATA_DIR, "camera")
LOG_DIR = os.path.join(DATA_DIR, "log")

TRAIN_FILES = [
    "2016-01-30--11-24-51.h5",
    "2016-01-30--13-46-00.h5",
]


def load_angle_data():
    all_goods = []
    frame_counts = []

    for fname in TRAIN_FILES:
        log_path = os.path.join(LOG_DIR, fname)
        cam_path = os.path.join(CAMERA_DIR, fname)

        with h5py.File(log_path, 'r') as f_log, h5py.File(cam_path, 'r') as f_cam:
            x_shape = f_cam['X'].shape[0]
            steering_angle = f_log['steering_angle'][:]
            idxs = np.linspace(0, steering_angle.shape[0] - 1, x_shape).astype("int")
            aligned_angle = steering_angle[idxs]

            goods = np.abs(aligned_angle) <= 200
            all_goods.append(goods)
            frame_counts.append(x_shape)

    all_goods = np.concatenate(all_goods, axis=0)

    cumsum = np.cumsum(frame_counts)
    total_frames = cumsum[-1]

    valid_indices = []
    for fname_idx, fname in enumerate(TRAIN_FILES):
        start = cumsum[fname_idx] - frame_counts[fname_idx]
        end = cumsum[fname_idx]
        goods = all_goods[start:end]
        for i in np.where(goods)[0]:
            valid_indices.append(start + i)

    valid_indices = np.array(valid_indices)
    print("Total frames: %d, Valid frames (|angle|<=200): %d" % (total_frames, len(valid_indices)))

    return valid_indices, frame_counts


def split_indices(indices, train_ratio=0.7, test_ratio=0.15):
    np.random.shuffle(indices)
    n = len(indices)
    train_end = int(n * train_ratio)
    test_end = int(n * (train_ratio + test_ratio))

    train_idx = indices[:train_end]
    test_idx = indices[train_end:test_end]
    val_idx = indices[test_end:]
    return train_idx, test_idx, val_idx


def create_generator(indices, camera_files, frame_counts, time_len=1, batch_size=64, shuffle=True):
    cumsum = np.cumsum(frame_counts)
    n_samples = len(indices)
    idx_pos = 0

    while True:
        if shuffle:
            np.random.shuffle(indices)

        X_batch = np.zeros((batch_size, 3, 160, 320), dtype='uint8')
        y_batch = np.zeros((batch_size, 1), dtype='float32')

        count = 0
        while count < batch_size:
            if idx_pos >= n_samples:
                idx_pos = 0
                if shuffle:
                    np.random.shuffle(indices)
                if count == 0:
                    continue
                break

            idx = indices[idx_pos]
            idx_pos += 1

            file_idx = 0
            cs = cumsum[file_idx]
            while file_idx < len(cumsum) - 1 and idx >= cs:
                file_idx += 1
                cs = cumsum[file_idx]
            local_idx = idx - (cs - frame_counts[file_idx])

            h5_path = os.path.join(CAMERA_DIR, camera_files[file_idx])
            with h5py.File(h5_path, 'r') as f:
                if time_len == 1:
                    X_batch[count] = f['X'][local_idx]
                else:
                    X_batch[count] = f['X'][local_idx - time_len + 1:local_idx + 1][-1]

            h5_log_path = os.path.join(LOG_DIR, camera_files[file_idx])
            with h5py.File(h5_log_path, 'r') as f:
                steering_angle = f['steering_angle'][:]
                idxs = np.linspace(0, steering_angle.shape[0] - 1, frame_counts[file_idx]).astype("int")
                aligned_angle = steering_angle[idxs]
                y_batch[count] = aligned_angle[local_idx]

            count += 1

        if count > 0:
            X_batch = (X_batch / 127.5 - 1).astype('float32')
            yield X_batch, y_batch


def get_model():
    ch, row, col = 3, 160, 320

    model = Sequential()
    model.add(Lambda(lambda x: x / 127.5 - 1.,
                     input_shape=(ch, row, col),
                     output_shape=(ch, row, col)))
    model.add(Convolution2D(16, 8, 8, subsample=(4, 4), border_mode="same"))
    model.add(ELU())
    model.add(Convolution2D(32, 5, 5, subsample=(2, 2), border_mode="same"))
    model.add(ELU())
    model.add(Convolution2D(64, 5, 5, subsample=(2, 2), border_mode="same"))
    model.add(Flatten())
    model.add(Dropout(.2))
    model.add(ELU())
    model.add(Dense(512))
    model.add(Dropout(.5))
    model.add(ELU())
    model.add(Dense(1))

    return model


def rmse(y_true, y_pred):
    return np.sqrt(np.mean(np.square(y_pred - y_true)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Local steering angle model trainer')
    parser.add_argument('--batch', type=int, default=64, help='Batch size.')
    parser.add_argument('--epoch', type=int, default=10, help='Number of epochs.')
    parser.add_argument('--time_len', type=int, default=1, help='Number of frames per sample.')
    args = parser.parse_args()

    print("Loading angle data...")
    valid_indices, frame_counts = load_angle_data()

    MAX_SAMPLES = 10000
    if len(valid_indices) > MAX_SAMPLES:
        valid_indices = valid_indices[:MAX_SAMPLES]
        print("Limited to %d samples" % MAX_SAMPLES)

    print("Splitting indices...")
    train_idx, test_idx, val_idx = split_indices(valid_indices)
    print("Train: %d, Test: %d, Val: %d" % (len(train_idx), len(test_idx), len(val_idx)))

    print("Creating data generators...")
    train_gen = create_generator(train_idx.copy(), TRAIN_FILES, frame_counts, time_len=args.time_len, batch_size=args.batch)
    val_gen = create_generator(val_idx.copy(), TRAIN_FILES, frame_counts, time_len=args.time_len, batch_size=args.batch, shuffle=False)
    test_gen = create_generator(test_idx.copy(), TRAIN_FILES, frame_counts, time_len=args.time_len, batch_size=args.batch, shuffle=False)

    print("Building model...")
    model = get_model()
    model.compile(optimizer="adam", loss="mse", metrics=["mae", "mse"])

    print("Training...")
    history = model.fit_generator(
        train_gen,
        samples_per_epoch=len(train_idx),
        nb_epoch=args.epoch,
        validation_data=val_gen,
        nb_val_samples=len(val_idx),
        verbose=1
    )

    print("\nEvaluating on test set...")
    test_results = model.evaluate_generator(test_gen, len(test_idx), verbose=1)
    print("Test Loss (MSE): %.4f" % test_results[0])
    print("Test MAE: %.4f" % test_results[1])
    print("Test MSE: %.4f" % test_results[2])
    print("Test RMSE: %.4f" % np.sqrt(test_results[2]))

    print("\nEvaluating on validation set...")
    val_results = model.evaluate_generator(val_gen, len(val_idx), verbose=1)
    print("Val Loss (MSE): %.4f" % val_results[0])
    print("Val MAE: %.4f" % val_results[1])
    print("Val MSE: %.4f" % val_results[2])
    print("Val RMSE: %.4f" % np.sqrt(val_results[2]))

    best_epoch = np.argmin(history.history['val_loss'])
    best_metrics = {
        "epoch": int(best_epoch + 1),
        "train_loss": float(history.history['loss'][best_epoch]),
        "train_mae": float(history.history['mean_absolute_error'][best_epoch]),
        "train_mse": float(history.history['mean_squared_error'][best_epoch]),
        "val_loss": float(history.history['val_loss'][best_epoch]),
        "val_mae": float(history.history['val_mean_absolute_error'][best_epoch]),
        "val_mse": float(history.history['val_mean_squared_error'][best_epoch]),
    }
    print("\nBest epoch: %d (val_loss=%.4f)" % (best_metrics["epoch"], best_metrics["val_loss"]))

    training_results = {
        "epochs": args.epoch,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "best_epoch": best_metrics,
        "epoch_history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "final_test": {
            "loss": float(test_results[0]),
            "mae": float(test_results[1]),
            "mse": float(test_results[2]),
            "rmse": float(np.sqrt(test_results[2]))
        },
        "final_val": {
            "loss": float(val_results[0]),
            "mae": float(val_results[1]),
            "mse": float(val_results[2]),
            "rmse": float(np.sqrt(val_results[2]))
        }
    }

    print("\nSaving model weights and configuration file...")
    if not os.path.exists("./outputs/steering_model"):
        os.makedirs("./outputs/steering_model")

    model.save_weights("./outputs/steering_model/steering_angle.keras", True)
    with open('./outputs/steering_model/steering_angle.json', 'w') as outfile:
        json.dump(model.to_json(), outfile)

    with open('./outputs/steering_model/training_results.json', 'w') as outfile:
        json.dump(training_results, outfile, indent=2)

    print("Done!")
    print("Results saved to ./outputs/steering_model/training_results.json")