import numpy as np
import keras
from keras import layers
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def build(kind, window, units):
    keras.utils.set_random_seed(1)
    inp = keras.Input(shape=(window, 1))
    if kind == 'MLP':
        x = layers.Flatten()(inp)
        for u in units:
            x = layers.Dense(u, activation='relu')(x)
    else:
        x = layers.LSTM(units[0])(inp)
        for u in units[1:]:
            x = layers.Dense(u, activation='relu')(x)
    out = layers.Dense(1)(x)
    model = keras.Model(inp, out, name=kind + '_' + '_'.join(map(str, units)))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=1.0))
    return model


def train(model, X, y, epochs=150):
    hist = model.fit(X, y, validation_split=0.2, epochs=epochs, batch_size=16, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
    return hist.history


def predict(model, X):
    return model.predict(X, verbose=0)[:, 0]


def recursive(model, z_hist, window, steps):
    buf = list(z_hist[-window:])
    for _ in range(steps):
        x = np.array(buf[-window:], dtype='float32')[None, :, None]
        buf.append(float(model(x, training=False)[0, 0]))
    return np.array(buf[window:])


def draw(model, filename):
    rows = [('Input', str(tuple(model.input_shape[1:])), 0)]
    for layer in model.layers[1:]:
        cfg = layer.get_config()
        name = layer.__class__.__name__
        if 'units' in cfg:
            name += f" ({cfg['units']}" + (", relu)" if cfg['activation'] == 'relu' else ')')
        rows.append((name, str(tuple(layer.output.shape[1:])), layer.count_params()))
    fig, ax = plt.subplots(figsize=(5.5, 0.9 * len(rows) + 0.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-len(rows), 1)
    ax.axis('off')
    for i, (name, shape, params) in enumerate(rows):
        ax.add_patch(FancyBboxPatch((1.5, -i - 0.3), 7, 0.6, boxstyle='round,pad=0.02', fc='white', ec='black'))
        ax.text(5, -i + 0.07, name, ha='center', va='center', fontsize=10)
        ax.text(5, -i - 0.17, f'вихід {shape}, параметрів: {params}', ha='center', va='center', fontsize=8)
        if i:
            ax.annotate('', xy=(5, -i + 0.3), xytext=(5, -i + 0.7), arrowprops=dict(arrowstyle='-|>', color='black'))
    ax.set_title(f'{model.name} (параметрів: {model.count_params()})', fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
