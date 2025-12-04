# fichier: projet-deep_commented_fr.py
# Version commentée en français du notebook "projet-deep (4).ipynb"
# Chaque section reprend la logique du notebook et explique en clair ce que fait chaque ligne.

# ==============================================================
# 1) Gestion du GPU et import des bibliothèques
# ==============================================================
# On commence par importer TensorFlow et activer la croissance dynamique de la mémoire GPU
# pour éviter que TensorFlow n'alloue toute la mémoire GPU dès le démarrage.
import tensorflow as tf  # framework de deep learning

# Liste des périphériques physiques de type 'GPU'
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Pour chaque GPU détecté, on active la croissance de mémoire
        # Cela permet au processus d'utiliser progressivement la mémoire GPU
        # plutôt que d'en réserver la totalité d'emblée (prévention des OOM).
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✔ GPU memory growth enabled")
    except Exception as e:
        # En cas d'erreur, on affiche le message pour le debug
        print("GPU setup error:", e)

# ==============================================================
# 2) Définition du chemin du dataset
# ==============================================================
# On définit une variable contenant le chemin vers le dossier des images.
# Sur Kaggle l'exemple utilisait : "/kaggle/input/plantvillage-dataset/segmented"
DATASET_PATH = "/kaggle/input/plantvillage-dataset/segmented"
print("DATASET_PATH:", DATASET_PATH)

# ==============================================================
# 3) Inspection basique: lister les classes et compter les images
# ==============================================================
import os  # module standard pour manipuler les chemins et fichiers

# Récupérer la liste des sous-dossiers (chaque sous-dossier est une classe)
# os.listdir renvoie tous les noms (fichiers + dossiers), on supposera ici
# que le dataset est propre et contient des dossiers par classe.
classes = os.listdir(DATASET_PATH)
print("Nombre de classes détectées:", len(classes))
print("Exemples de classes:", classes[:10])  # afficher 10 premières classes

# Compter le nombre d'images par classe
# On parcourt chaque dossier et on compte les fichiers à l'intérieur
for cls in classes:
    class_path = os.path.join(DATASET_PATH, cls)  # chemin complet vers le dossier de la classe
    # len(os.listdir(class_path)) compte tous les fichiers; en pratique
    # on peut filtrer par extension d'image si nécessaire
    try:
        count = len([f for f in os.listdir(class_path)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    except FileNotFoundError:
        count = 0
    print(f"{cls}: {count} images")

# ==============================================================
# 4) Visualiser une image aléatoire
# ==============================================================
# Cela permet de vérifier manuellement la qualité et le format des images
import random
from PIL import Image
import matplotlib.pyplot as plt

random_class = random.choice(classes)  # choisir une classe au hasard
folder = os.path.join(DATASET_PATH, random_class)
# choisir une image aléatoire dans le dossier de la classe
random_image = random.choice([f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
img_path = os.path.join(folder, random_image)
img = Image.open(img_path)  # PIL ouvre l'image

# Afficher l'image avec matplotlib
plt.imshow(img)
plt.title(random_class)
plt.axis("off")
plt.show()

# ==============================================================
# 5) Préparation des générateurs Keras (version simple)
# ==============================================================
# ImageDataGenerator est une API simple de Keras pour charger et augmenter
# des images à la volée. Ici on montre la version basique utilisée dans le
# notebook initial.
from tensorflow.keras.preprocessing.image import ImageDataGenerator

img_size = (128, 128)  # taille à laquelle on redimmensionne toutes les images
batch_size = 32  # taille de lot utilisée pour l'entraînement

# Création d'un générateur d'entraînement avec augmentation
train_gen = ImageDataGenerator(
    rescale=1./255,           # mise à l'échelle des pixels de 0-255 -> 0-1
    validation_split=0.2,     # on utilisera 20% des images pour la validation
    rotation_range=20,        # rotation aléatoire jusqu'à ±20 degrés
    zoom_range=0.2,           # zoom aléatoire
    width_shift_range=0.1,    # translation horizontale aléatoire
    height_shift_range=0.1,   # translation verticale aléatoire
    horizontal_flip=True      # retournement horizontal aléatoire
)

# Générateur pour la validation (sans augmentation, uniquement la mise à l'échelle)
val_gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Construire les itérateurs qui lisent les images depuis le dossier
train_data = train_gen.flow_from_directory(
    DATASET_PATH,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",  # pour classification multi-classes (labels one-hot)
    subset="training"          # indique qu'on prend la partie 'training' (80%)
)

val_data = val_gen.flow_from_directory(
    DATASET_PATH,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"        # indique qu'on prend la partie 'validation' (20%)
)

# ==============================================================
# 6) Import et contexte (rappel) - utile pour la présentation
# ==============================================================
# Ici on importe les librairies utiles et on affiche la version TensorFlow
import numpy as np
import pandas as pd
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers
import cv2
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

print("✅ Libraries imported successfully")
print("TensorFlow version:", tf.__version__)

# ==============================================================
# 7) Analyse fine de la structure du dataset (fonction)
# ==============================================================
# Cette fonction parcourt le dataset et renvoie des statistiques détaillées

def analyze_dataset_structure(dataset_path):
    """Parcourt les dossiers de classes et compte les images.
    Retourne la liste des classes, les stats par classe et le total d'images.
    """
    print("🔍 Analyzing dataset structure...")

    # Récupérer toutes les classes (triées pour la reproductibilité)
    classes = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    print(f"📁 Found {len(classes)} classes:")

    # Liste qui conservera les statistiques par classe
    class_stats = []
    for class_name in classes:
        class_path = os.path.join(dataset_path, class_name)
        # Filtrer pour compter uniquement les fichiers image
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        num_images = len(image_files)
        class_stats.append({'class': class_name, 'count': num_images, 'percentage': 0})

    total_images = sum(stat['count'] for stat in class_stats)
    # Calculer le pourcentage de chaque classe
    for stat in class_stats:
        stat['percentage'] = (stat['count'] / total_images) * 100 if total_images > 0 else 0

    # Afficher résumé
    print(f"\n📈 DATASET SUMMARY:")
    print(f"   Total images: {total_images}")
    print(f"   Total classes: {len(classes)}")

    print(f"\n📋 DETAILED BREAKDOWN:")
    for stat in class_stats:
        print(f"   {stat['class']}: {stat['count']} images ({stat['percentage']:.1f}%)")

    return classes, class_stats, total_images

# Exécution de l'analyse
classes, class_stats, total_images = analyze_dataset_structure(DATASET_PATH)

# ==============================================================
# 8) Visualisation de la distribution des classes
# ==============================================================
# Cette fonction trace un histogramme et calcule le ratio d'imblance

def visualize_class_distribution(class_stats):
    plt.figure(figsize=(14, 8))
    class_names = [stat['class'] for stat in class_stats]
    counts = [stat['count'] for stat in class_stats]

    bars = plt.bar(class_names, counts, color='skyblue', edgecolor='navy')
    plt.title('Distribution des classes - PlantVillage')
    plt.xlabel('Classes')
    plt.ylabel('Nombre d\'images')
    plt.xticks(rotation=45, ha='right')

    # Ajouter le nombre exact au-dessus de chaque barre
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{count}', ha='center')

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

    max_count = max(counts) if counts else 0
    min_count = min(counts) if counts else 0
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

    print(f"Most common: {class_names[counts.index(max_count)]} ({max_count})")
    print(f"Least common: {class_names[counts.index(min_count)]} ({min_count})")
    print(f"Imbalance ratio: {imbalance_ratio:.1f}x")

visualize_class_distribution(class_stats)

# ==============================================================
# 9) Affichage d'exemples par classe (quelques images)
# ==============================================================
# Cette fonction lit 1-2 images par classe pour inspection visuelle

def display_disease_samples(dataset_path, classes, samples_per_class=2):
    print("🖼️  Displaying sample images from classes...")
    classes_to_show = classes[:8] if len(classes) > 8 else classes

    for class_name in classes_to_show:
        class_path = os.path.join(dataset_path, class_name)
        all_images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        # sélectionner aléatoirement un ou deux exemples
        sample_images = random.sample(all_images, min(samples_per_class, len(all_images)))
        print(f"Class: {class_name} -> exemples: {sample_images}")
        # on peut afficher les images si on souhaite, comme précédemment

# Appel de la fonction
display_disease_samples(DATASET_PATH, classes, samples_per_class=1)

# ==============================================================
# 10) Calcul des poids de classes (class weighting)
# ==============================================================
# On calcule un poids par classe pour compenser le déséquilibre
from collections import Counter


def calculate_class_weights(dataset_path, classes):
    print("⚖️ Calculating class weights...")
    class_counts = {}
    for i, class_name in enumerate(classes):
        class_path = os.path.join(dataset_path, class_name)
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        class_counts[class_name] = len(image_files)

    total_samples = sum(class_counts.values())
    n_classes = len(classes)
    class_weights = {}

    # La formule: weight = total_samples / (n_classes * samples_in_class)
    # Plus la classe est rare, plus le poids est grand
    for i, class_name in enumerate(classes):
        cnt = class_counts[class_name]
        if cnt > 0:
            weight = total_samples / (n_classes * cnt)
            class_weights[i] = weight
            print(f"  {class_name}: {cnt} -> weight {weight:.2f}")
    return class_weights

class_weights = calculate_class_weights(DATASET_PATH, classes)

# Remarque: ces poids peuvent être passés à model.fit(..., class_weight=class_weights)

# ==============================================================
# 11) Stratégie d'augmentation avancée
# ==============================================================
# Nous définissons un ImageDataGenerator plus riche pour la variation

def create_augmentation_strategies():
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.3,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        shear_range=0.2,
        fill_mode='nearest'
    )

    test_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.3
    )
    return train_datagen, test_datagen

train_datagen, test_datagen = create_augmentation_strategies()
print("✅ Augmentation strategies ready")

# ==============================================================
# 12) Création des générateurs avec splitting
# ==============================================================
# Fonction qui crée les itérateurs train/val/test à partir du dossier

def create_data_generators(dataset_path, img_size, batch_size):
    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    val_generator = test_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    # full_generator peut servir pour évaluer le dataset complet sans split
    full_datagen = ImageDataGenerator(rescale=1./255)
    full_generator = full_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,
        seed=42
    )

    return train_generator, val_generator, full_generator

# Exemple d'appel (à exécuter si DATASET_PATH valide dans l'environnement)
# train_gen, val_gen, full_gen = create_data_generators(DATASET_PATH, (128,128), 32)

# ==============================================================
# 13) Générateur simple personnalisé (pour éviter les OOM)
# ==============================================================
# Ce générateur lit directement les fichiers listés en entrée et renvoie
# des batches numpy prêtes à l'entraînement.

BATCH_SIZE = 8  # petit batch pour limiter l'empreinte mémoire
IMG_SIZE = (128, 128)

import numpy as np

def simple_generator(file_paths, labels, batch_size=BATCH_SIZE, augment=False):
    while True:
        idx = np.random.permutation(len(file_paths))
        file_paths_shuffled = np.array(file_paths)[idx]
        labels_shuffled = np.array(labels)[idx]

        for i in range(0, len(file_paths_shuffled), batch_size):
            batch_paths = file_paths_shuffled[i:i+batch_size]
            batch_labels = labels_shuffled[i:i+batch_size]

            images = []
            for path in batch_paths:
                img = cv2.imread(path)  # lit l'image (BGR)
                img = cv2.resize(img, IMG_SIZE)
                # conversion vers float32 et normalisation
                img = img.astype('float32') / 255.0
                # Convertir BGR -> RGB si nécessaire: img = img[..., ::-1]
                images.append(img)

            yield np.array(images), np.array(batch_labels)

# Usage: train_gen = simple_generator(train_paths, train_labels)

# ==============================================================
# 14) Pipeline tf.data + modèle CNN (extrait simplifié)
# ==============================================================
# Cet exemple montre comment construire un pipeline tf.data rapide
# puis un modèle CNN simple.

# NOTE: ce bloc est autonome et suppose que train_paths, val_paths, etc. existent.

from tensorflow.data import AUTOTUNE

IMG_SIZE = (128, 128)
BATCH_SIZE = 8

# Fonction de lecture et prétraitement d'une image pour tf.data

def load_image(path, label):
    img = tf.io.read_file(path)  # lire le fichier en binaire
    img = tf.image.decode_jpeg(img, channels=3)  # décoder JPEG en tenseur RGB
    img = tf.image.resize(img, IMG_SIZE)  # redimensionner
    img = tf.cast(img, tf.float32) / 255.0  # normaliser en [0,1]
    return img, label

# Exemple d'augmentation composée (Keras layers pour être accélérées GPU)
augment_layer = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.07),
    tf.keras.layers.RandomZoom(0.10)
])

def augment(img, label):
    return augment_layer(img), label

# Construction des datasets tf.data (exemples, doivent être appelés si chemins disponibles)
# train_ds = (
#     tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
#     .shuffle(1000)
#     .map(load_image, num_parallel_calls=AUTOTUNE)
#     .map(augment, num_parallel_calls=AUTOTUNE)
#     .batch(BATCH_SIZE)
#     .prefetch(AUTOTUNE)
# )

# ==============================================================
# 15) Définition d'un modèle CNN simple
# ==============================================================
# Modèle séquentiel: 3 blocs convolutionnels + classifieur

cnn_model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(*IMG_SIZE, 3)),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.35),
    tf.keras.layers.Dense(38, activation="softmax")  # 38 classes
])

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",  # labels entiers (int)
    metrics=["accuracy"]
)

cnn_model.summary()  # affiche l'architecture et le nombre de paramètres

# ==============================================================
# 16) Entraînement (exemple)
# ==============================================================
# history = cnn_model.fit(
#     train_ds,  # dataset tf.data ou générateur compatible
#     validation_data=val_ds,
#     epochs=20
# )

# ==============================================================
# 17) Sauvegarde du modèle
# ==============================================================
# cnn_model.save("plantvillage_model.keras")

# ==============================================================
# 18) Évaluation détaillée: matrice de confusion
# ==============================================================
# Exemple pour prédire et afficher la matrice de confusion
# y_pred = np.argmax(cnn_model.predict(test_ds), axis=1)
# y_true = np.concatenate([y for x, y in test_ds], axis=0)
# cm = confusion_matrix(y_true, y_pred)
# print(cm)

# =================================================================
# FIN - Ce fichier sert de version commentée et explicative du notebook
# =================================================================

# Si tu veux, je peux ensuite:
# - Injecter ces commentaires directement dans le notebook `.ipynb` existant,
# - Ou générer un fichier texte plus court avec les phrases à lire lors de ta présentation.
