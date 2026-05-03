import tensorflow as tf
import numpy as np

def create_keras_ms_mddnet(input_shape=(1, 32, 500), num_classes=2):
    """
    Keras implementation of MS-MDDNet matching the exact parameter count and flow of the PyTorch version.
    """
    inputs = tf.keras.Input(shape=input_shape)
    
    # ==========================================
    # 1. Spatial Information Integration (F_pre)
    # ==========================================
    x_r = inputs[:, :, 0:16, :] 
    x_l = inputs[:, :, 16:32, :]
    
    sconv_r = tf.keras.layers.Conv2D(1, (16, 1), data_format='channels_first', name="sconv_r")(x_r)
    sconv_l = tf.keras.layers.Conv2D(1, (16, 1), data_format='channels_first', name="sconv_l")(x_l)
    o1 = tf.keras.layers.Concatenate(axis=2)([sconv_r, sconv_l]) # (B, 1, 2, 500)
    
    # ==========================================
    # 2. Spatial Analysis (F_s)
    # ==========================================
    o2 = tf.keras.layers.Conv2D(8, (2, 1), data_format='channels_first', name="fs_sconv")(o1)
    o2 = tf.keras.layers.GroupNormalization(groups=8, axis=1, name="fs_gn")(o2)
    o2 = tf.keras.layers.ReLU()(o2)
    
    # ==========================================
    # 3. Multiscale Analysis (F_MS)
    # ==========================================
    # Note: Keras Conv2D natively supports 'groups' in recent TF versions.
    dtconv_s1 = tf.keras.layers.Conv2D(16, (1, 125), groups=8, padding='same', data_format='channels_first')(o2)
    bn_s1 = tf.keras.layers.GroupNormalization(groups=4, axis=1)(dtconv_s1)
    
    dtconv_s2 = tf.keras.layers.Conv2D(16, (1, 62), groups=8, padding='same', data_format='channels_first')(o2)
    bn_s2 = tf.keras.layers.GroupNormalization(groups=4, axis=1)(dtconv_s2)
    
    dtconv_s3 = tf.keras.layers.Conv2D(16, (1, 31), groups=8, padding='same', data_format='channels_first')(o2)
    bn_s3 = tf.keras.layers.GroupNormalization(groups=4, axis=1)(dtconv_s3)
    
    # Activation & Pooling
    o3_concat = tf.keras.layers.Concatenate(axis=1)([bn_s1, bn_s2, bn_s3])
    o3 = tf.keras.layers.ReLU()(o3_concat)
    o4 = tf.keras.layers.AveragePooling2D(pool_size=(1, 4), strides=(1, 4), data_format='channels_first')(o3)
    
    # ==========================================
    # 4. High-Level Feature Learning (F_HFL)
    # ==========================================
    # phi_sep^(1)
    o_hfl = tf.keras.layers.Conv2D(96, (1, 31), groups=48, padding='same', data_format='channels_first')(o4)
    o_hfl = tf.keras.layers.GroupNormalization(groups=8, axis=1)(o_hfl)
    o_hfl = tf.keras.layers.ReLU()(o_hfl)
    
    o_hfl = tf.keras.layers.Conv2D(96, (1, 1), data_format='channels_first')(o_hfl)
    o_hfl = tf.keras.layers.GroupNormalization(groups=8, axis=1)(o_hfl)
    o_hfl = tf.keras.layers.ReLU()(o_hfl)
    
    # phi_sep^(2)
    o_hfl = tf.keras.layers.Conv2D(192, (1, 31), groups=96, padding='same', data_format='channels_first')(o_hfl)
    o_hfl = tf.keras.layers.GroupNormalization(groups=8, axis=1)(o_hfl)
    o_hfl = tf.keras.layers.ReLU()(o_hfl)
    
    o_hfl = tf.keras.layers.Conv2D(48, (1, 1), data_format='channels_first')(o_hfl)
    o_hfl = tf.keras.layers.GroupNormalization(groups=4, axis=1)(o_hfl)
    o_hfl = tf.keras.layers.ReLU()(o_hfl)
    
    # Shortcut Connection
    shortcut = tf.keras.layers.Conv2D(48, (1, 1), data_format='channels_first')(o4)
    o8 = tf.keras.layers.Add()([o_hfl, shortcut])
    
    # ==========================================
    # 5. Classifier
    # ==========================================
    features = tf.keras.layers.GlobalAveragePooling2D(data_format='channels_first')(o8)
    # The output is raw logits (no softmax) to mimic PyTorch's nn.Linear
    outputs = tf.keras.layers.Dense(num_classes, activation=None)(features)
    
    return tf.keras.Model(inputs=inputs, outputs=outputs)


class TFEnsembleClassifier:
    def __init__(self, model, chunk_size=500):
        self.model = model
        self.chunk_size = chunk_size

    def predict(self, eeg_trial):
        """
        Expects a numpy array of shape (1, 1, 32, Total_Samples) e.g. 10s = 2500
        """
        total_samples = eeg_trial.shape[-1]
        num_chunks = total_samples // self.chunk_size
        
        predictions = []
        for i in range(num_chunks):
            start = i * self.chunk_size
            end = start + self.chunk_size
            chunk = eeg_trial[:, :, :, start:end]
            
            # Predict
            logits = self.model(chunk, training=False)
            prob = tf.nn.softmax(logits, axis=1)
            pred_label = np.argmax(prob.numpy(), axis=1)[0]
            predictions.append(pred_label)
            
        hc_votes = predictions.count(0)
        mdd_votes = predictions.count(1)
        final_label = 1 if mdd_votes > hc_votes else 0
        
        return final_label, predictions