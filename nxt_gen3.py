# FLOPS Parameter count inference time

# ResNet Only ResNet+CABM ResNet+Transformer Resnet+Transformer+CABM
# Auto-generated from nxt_gen.ipynb
# Source: /home/q/Documents/ACK/nxt_gen.ipynb

# ===== Cell 0 (markdown) =====
# Colon adenocarcinoma
#
# Colon benign tissue

# ===== Cell 1 (code) =====
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
# importing libraries

import os
import importlib.util

# Default to GPU. To force CPU usage manually, run:
# NXT_GEN_DEVICE=cpu python nxt_gen.py
DEVICE_MODE = os.environ.get('NXT_GEN_DEVICE', 'gpu').lower()
if DEVICE_MODE == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_XLA_FLAGS', '--tf_xla_enable_xla_devices=false')

import tensorflow as tf
from tensorflow.keras.layers import Input, Lambda, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator,load_img
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import plot_model
import numpy as np
from glob import glob
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from IPython.display import display
except Exception:
    def display(obj):
        print(obj)

SCRIPT_PATH = Path(__file__).resolve()
OUTPUT_DIR = SCRIPT_PATH.with_suffix('')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_dataframe(df, filename, output_dir=None):
    destination_dir = OUTPUT_DIR if output_dir is None else Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    output_path = destination_dir / filename
    df.to_csv(output_path, index=False)
    print(f'Saved table: {output_path}')
    return output_path


try:
    tf.config.optimizer.set_jit(False)
except Exception as exc:
    print(f'Could not disable XLA JIT explicitly: {exc}')

if DEVICE_MODE != 'cpu':
    try:
        for gpu in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception as exc:
        print(f'Could not enable GPU memory growth: {exc}')

print(f'Execution device mode: {DEVICE_MODE}')
print(f'Visible TensorFlow GPUs: {tf.config.list_physical_devices("GPU")}')

# ===== Cell 2 (code) =====
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, roc_curve, auc, cohen_kappa_score, precision_score, recall_score, accuracy_score, confusion_matrix
from keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout, Input
from keras.models import Sequential
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
#from keras.layers.normalization import BatchNormalization
from keras.models import Model, Sequential
from keras.applications.xception import Xception
from keras.applications import *
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from PIL import Image
import random
import os
import cv2
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from keras.callbacks import EarlyStopping
import seaborn as sns
from sklearn.preprocessing import StandardScaler, label_binarize
from tqdm import tqdm
from sklearn.decomposition import PCA

# ===== Cell 3 (code) =====
image_set= '/home/q/Documents/ACK/self/nct-crc-he-100k/versions/1/NCT-CRC-HE-100K'

# ===== Cell 4 (code) =====
for i,d in enumerate([image_set]):
    filepaths=[]
    labels=[]
    classlist=os.listdir(d)
    for klass in classlist:
        classpath=os.path.join(d,klass)
        if os.path.isdir(classpath):
            flist=os.listdir(classpath)
            for f in flist:
                fpath=os.path.join(classpath,f)
                filepaths.append(fpath)
                labels.append(klass)
    Fseries= pd.Series(filepaths, name='filepaths')
    Lseries=pd.Series(labels, name='labels')
    lung_df=pd.concat([Fseries, Lseries], axis=1)
df=pd.concat([lung_df], axis =0).reset_index(drop=True)# make a combined dataframe

print(df['labels'].value_counts())

# ===== Cell 5 (code) =====
NUM_FOLDS = 5
RANDOM_STATE = 123
EPOCHS = 50

# ===== Cell 6 (code) =====
height=224
width=224
channels=3
batch_size=32
img_shape=(height, width, channels)
img_size=(height, width)
CLASS_NAMES = sorted(df['labels'].unique())
NUM_CLASSES = len(CLASS_NAMES)

print(f'Detected classes ({NUM_CLASSES}): {CLASS_NAMES}')

class_distribution = df['labels'].value_counts().rename_axis('Label').reset_index(name='Count')
class_distribution['Percentage'] = (class_distribution['Count'] / len(df) * 100).round(2)
print('\nDataset class distribution')
print(class_distribution)
save_dataframe(class_distribution, 'dataset_class_distribution.csv')


def scalar(img):
    return img/127.5-1  # scale pixel between -1 and +1


# ===== Cell 7 (code) =====
IMAGE_SIZE = [224, 224]

# ===== Cell 9 (code) =====
# importing libraries

import tensorflow as tf
from tensorflow.keras.layers import Input, Lambda, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator,load_img
from tensorflow.keras.models import Sequential
import numpy as np
from glob import glob
import matplotlib.pyplot as plt

# ===== Cell 10 (code) =====
import os, sys, math
import time
import numpy as np
from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
print("Tensorflow version " + tf.__version__)
AUTOTUNE = tf.data.AUTOTUNE

# ===== Cell 11 (markdown) =====
# tpu detection

# ===== Cell 12 (code) =====
# Increasing the image size didn't result in increasing the training accuracy
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
IMAGE_CHANNELS = 3

# ===== Cell 13 (code) =====
from tensorflow.keras.layers import (
    Dense,
    Flatten,
    BatchNormalization,
    Conv2D,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dropout,
    Input,
    Activation,
    concatenate,
)

# ===== Cell 14 (code) =====
categories = {'benign', 'adenocarcinoma'}

# ===== Cell 15 (code) =====
# ============================================================
# ADVANCED MULTI-SCALE CBAM + TRANSFORMER RESNET50V2
# COLON HISTOPATHOLOGY CLASSIFICATION
# ============================================================

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import tensorflow as tf

from tensorflow.keras.applications import ResNet50V2

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Conv2D,
    GlobalAveragePooling2D,
    GlobalMaxPooling2D,
    AveragePooling2D,
    Concatenate,
    Multiply,
    Add,
    Activation,
    Reshape,
    Lambda,
    LayerNormalization,
    MultiHeadAttention,
    Input,
    Flatten
)

from tensorflow.keras.models import Model


# ============================================================
# CHANNEL ATTENTION
# ============================================================

def channel_attention(input_feature, ratio=8):

    channel = input_feature.shape[-1]

    shared_layer_one = Dense(
        channel // ratio,
        activation='relu',
        kernel_initializer='he_normal',
        use_bias=True
    )

    shared_layer_two = Dense(
        channel,
        kernel_initializer='he_normal',
        use_bias=True
    )

    # Average Pool
    avg_pool = GlobalAveragePooling2D()(input_feature)
    avg_pool = Reshape((1, 1, channel))(avg_pool)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)

    # Max Pool
    max_pool = GlobalMaxPooling2D()(input_feature)
    max_pool = Reshape((1, 1, channel))(max_pool)
    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)

    # Merge
    cbam_feature = Add()([avg_pool, max_pool])

    cbam_feature = Activation('sigmoid')(cbam_feature)

    return Multiply()([input_feature, cbam_feature])


# ============================================================
# SPATIAL ATTENTION
# ============================================================

def spatial_attention(input_feature):

    avg_pool = Lambda(
        lambda x: tf.reduce_mean(
            x,
            axis=-1,
            keepdims=True
        )
    )(input_feature)

    max_pool = Lambda(
        lambda x: tf.reduce_max(
            x,
            axis=-1,
            keepdims=True
        )
    )(input_feature)

    concat = Concatenate(axis=-1)([
        avg_pool,
        max_pool
    ])

    cbam_feature = Conv2D(
        filters=1,
        kernel_size=7,
        strides=1,
        padding='same',
        activation='sigmoid',
        kernel_initializer='he_normal',
        use_bias=False
    )(concat)

    return Multiply()([
        input_feature,
        cbam_feature
    ])


# ============================================================
# CBAM BLOCK
# ============================================================

def cbam_block(input_feature):

    x = channel_attention(input_feature)

    x = spatial_attention(x)

    return x


# ============================================================
# LIGHTWEIGHT TRANSFORMER BLOCK
# ============================================================

def transformer_block(x, num_heads=4, key_dim=64):

    # --------------------------------------------------------
    # LAYER NORMALIZATION
    # --------------------------------------------------------

    x1 = LayerNormalization(epsilon=1e-6)(x)

    # --------------------------------------------------------
    # MULTI-HEAD SELF ATTENTION
    # --------------------------------------------------------

    attention_output = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim
    )(x1, x1)

    # --------------------------------------------------------
    # RESIDUAL CONNECTION
    # --------------------------------------------------------

    x2 = Add()([x, attention_output])

    # --------------------------------------------------------
    # FEED FORWARD NETWORK
    # --------------------------------------------------------

    x3 = LayerNormalization(epsilon=1e-6)(x2)

    x3 = Dense(256, activation='relu')(x3)

    x3 = Dropout(0.3)(x3)

    x3 = Dense(x.shape[-1])(x3)

    # --------------------------------------------------------
    # FINAL RESIDUAL
    # --------------------------------------------------------

    return Add()([x2, x3])


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_NAME = 'resnet_transformer_cbam'
MODEL_LABEL = 'ResNet + Transformer + CBAM'


def build_resnet_features(base_model):
    return base_model.get_layer('post_relu').output


def build_classification_head(x, num_classes):
    x = Dense(
        512,
        activation='relu',
        name='head_dense_512'
    )(x)
    x = Dropout(0.5, name='head_dropout_1')(x)
    x = Dense(
        256,
        activation='relu',
        name='head_dense_256'
    )(x)
    x = Dropout(0.3, name='head_dropout_2')(x)
    outputs = Dense(
        num_classes,
        activation='softmax',
        name='predictions'
    )(x)
    return outputs


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(input_shape=(224, 224, 3), num_classes=2):

    inputs = Input(shape=input_shape, name='input_image')

    base_model = ResNet50V2(
        include_top=False,
        weights='imagenet',
        input_tensor=inputs
    )

    features = build_resnet_features(base_model)
    features = cbam_block(features)

    x = Reshape((49, 2048), name='transformer_tokens')(features)
    x = transformer_block(
        x,
        num_heads=4,
        key_dim=64
    )
    x = LayerNormalization(name='transformer_norm')(x)
    x = Flatten(name='flatten_tokens')(x)

    outputs = build_classification_head(x, num_classes=num_classes)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name=MODEL_NAME
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-4
        ),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )

    return model


def count_parameters_millions(model):
    return model.count_params() / 1_000_000.0


def estimate_flops_gigaflops(model):
    try:
        concrete_fn = tf.function(
            lambda x: model(x, training=False)
        ).get_concrete_function(
            tf.TensorSpec([1] + list(model.input_shape[1:]), tf.float32)
        )
        frozen_func = convert_variables_to_constants_v2(concrete_fn)
        graph_def = frozen_func.graph.as_graph_def()

        with tf.Graph().as_default() as graph:
            tf.graph_util.import_graph_def(graph_def, name='')
            run_meta = tf.compat.v1.RunMetadata()
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            flops = tf.compat.v1.profiler.profile(
                graph=graph,
                run_meta=run_meta,
                cmd='op',
                options=opts
            )
        if flops is None:
            return np.nan
        return flops.total_float_ops / 1_000_000_000.0
    except Exception as exc:
        print(f'Could not estimate FLOPs for {model.name}: {exc}')
        return np.nan


def profile_selected_model(input_shape=(224, 224, 3), num_classes=2):
    reference_model = build_model(
        input_shape=input_shape,
        num_classes=num_classes
    )
    print(f'Selected architecture: {MODEL_LABEL}')
    reference_model.summary()

    complexity_summary = pd.DataFrame([
        {
            'Model': MODEL_LABEL,
            'Params_M': round(count_parameters_millions(reference_model), 3),
            'FLOPs_G': round(estimate_flops_gigaflops(reference_model), 3),
        }
    ])
    save_dataframe(complexity_summary, 'model_complexity.csv')
    return reference_model


reference_model = profile_selected_model(
    input_shape=(224, 224, 3),
    num_classes=NUM_CLASSES
)
tf.keras.backend.clear_session()
del reference_model


train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=scalar,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    shear_range=0.2,
    fill_mode='nearest'
)

eval_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=scalar
)


def create_generator(dataframe, datagen, shuffle):
    effective_batch_size = max(1, min(batch_size, len(dataframe)))
    return datagen.flow_from_dataframe(
        dataframe=dataframe,
        x_col='filepaths',
        y_col='labels',
        target_size=img_size,
        class_mode='categorical',
        classes=CLASS_NAMES,
        color_mode='rgb',
        shuffle=shuffle,
        batch_size=effective_batch_size,
        seed=RANDOM_STATE,
    )


def save_dual_metric_plot(train_values, val_values, title, ylabel, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_values) + 1)
    ax.plot(epochs, train_values, label='Training', color='tab:blue', linewidth=2)
    ax.plot(epochs, val_values, label='Validation', color='tab:orange', linewidth=2)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_training_curves(history, fold_dir):
    history_df = pd.DataFrame(history.history)
    history_df.insert(0, 'epoch', np.arange(1, len(history_df) + 1))
    save_dataframe(history_df, 'epoch_metrics.csv', fold_dir)

    save_dual_metric_plot(
        history.history['accuracy'],
        history.history['val_accuracy'],
        title='Training Accuracy vs Validation Accuracy',
        ylabel='Accuracy',
        output_path=fold_dir / 'training_vs_validation_accuracy.png',
    )
    save_dual_metric_plot(
        history.history['loss'],
        history.history['val_loss'],
        title='Training Loss vs Validation Loss',
        ylabel='Loss',
        output_path=fold_dir / 'training_vs_validation_loss.png',
    )


def compute_auc_score(y_true, prediction_scores):
    try:
        if NUM_CLASSES == 2:
            return float(roc_auc_score(y_true, prediction_scores[:, 1]))
        y_true_binarized = label_binarize(y_true, classes=np.arange(NUM_CLASSES))
        return float(
            roc_auc_score(
                y_true_binarized,
                prediction_scores,
                multi_class='ovr',
                average='weighted'
            )
        )
    except ValueError:
        return np.nan


def save_confusion_outputs(cm_array, fold_dir):
    cm_df = pd.DataFrame(
        data=cm_array,
        index=[f'Actual {class_name}' for class_name in CLASS_NAMES],
        columns=[f'Predicted {class_name}' for class_name in CLASS_NAMES],
    )
    save_dataframe(cm_df.reset_index().rename(columns={'index': 'Actual'}), 'confusion_matrix.csv', fold_dir)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='BuPu', ax=ax)
    ax.set_title('Confusion Matrix Heatmap')
    fig.tight_layout()
    fig.savefig(fold_dir / 'confusion_matrix_heatmap.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_roc_curve(y_true, prediction_scores, fold_dir):
    fig, ax = plt.subplots(figsize=(8, 6))

    if NUM_CLASSES == 2:
        fpr, tpr, _ = roc_curve(y_true, prediction_scores[:, 1])
        roc_auc_value = auc(fpr, tpr)
        ax.plot(fpr, tpr, color='tab:blue', linewidth=2, label=f'AUC = {roc_auc_value:.3f}')
    else:
        y_true_binarized = label_binarize(y_true, classes=np.arange(NUM_CLASSES))
        per_class_auc = []
        for class_index, class_name in enumerate(CLASS_NAMES):
            if len(np.unique(y_true_binarized[:, class_index])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true_binarized[:, class_index], prediction_scores[:, class_index])
            class_auc = auc(fpr, tpr)
            per_class_auc.append(class_auc)
            ax.plot(fpr, tpr, linewidth=2, label=f'{class_name} (AUC = {class_auc:.3f})')

        if not per_class_auc:
            plt.close(fig)
            return

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax.set_title('ROC Curve')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(fold_dir / 'roc_curve.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def evaluate_fold(model, validation_set):
    validation_set.reset()
    prediction_scores = model.predict(validation_set, verbose=1)
    y_true = validation_set.classes.copy()
    y_pred = np.argmax(prediction_scores, axis=1)
    cm_array = confusion_matrix(y_true, y_pred)

    metrics_row = {
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'Precision': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'Recall': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'F1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'AUC': compute_auc_score(y_true, prediction_scores),
    }
    return metrics_row, cm_array, y_true, prediction_scores


cv_splitter = StratifiedKFold(
    n_splits=NUM_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

fold_results = []

for fold_number, (train_indices, validation_indices) in enumerate(
    cv_splitter.split(df['filepaths'], df['labels']),
    start=1,
):
    fold_dir = OUTPUT_DIR / f'fold_{fold_number}'
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_df = df.iloc[train_indices].reset_index(drop=True)
    validation_df = df.iloc[validation_indices].reset_index(drop=True)

    print(f'\nStarting fold {fold_number}/{NUM_FOLDS}')
    print(f'Train samples: {len(train_df)} | Validation samples: {len(validation_df)}')

    fold_split_summary = pd.DataFrame([
        {'Split': 'Train', 'Count': len(train_df)},
        {'Split': 'Validation', 'Count': len(validation_df)},
    ])
    save_dataframe(fold_split_summary, 'fold_split_summary.csv', fold_dir)

    train_set = create_generator(train_df, train_datagen, shuffle=True)
    validation_set = create_generator(validation_df, eval_datagen, shuffle=False)

    tf.keras.backend.clear_session()
    model = build_model(
        input_shape=(224, 224, 3),
        num_classes=NUM_CLASSES
    )

    history = model.fit(
        train_set,
        validation_data=validation_set,
        epochs=EPOCHS,
        verbose=1,
    )

    model_path = fold_dir / 'model.keras'
    model.save(model_path)
    print(f'Saved model for fold {fold_number}: {model_path}')

    save_training_curves(history, fold_dir)

    metrics_row, cm_array, y_true, prediction_scores = evaluate_fold(model, validation_set)
    metrics_row['Fold'] = fold_number
    save_dataframe(pd.DataFrame([metrics_row]), 'fold_metrics.csv', fold_dir)
    save_confusion_outputs(cm_array, fold_dir)
    save_roc_curve(y_true, prediction_scores, fold_dir)

    fold_results.append({
        'Fold': fold_number,
        'Accuracy': metrics_row['Accuracy'],
        'Precision': metrics_row['Precision'],
        'Recall': metrics_row['Recall'],
        'F1': metrics_row['F1'],
        'AUC': metrics_row['AUC'],
    })

    tf.keras.backend.clear_session()
    del model


cv_fold_results = pd.DataFrame(fold_results)
save_dataframe(cv_fold_results, 'cv_fold_results.csv')

cv_summary = cv_fold_results.drop(columns=['Fold']).agg(['mean', 'std']).T.reset_index()
cv_summary.columns = ['Metric', 'Mean', 'Std']
save_dataframe(cv_summary, 'cv_summary.csv')

print('\nCross-validation completed successfully.')
