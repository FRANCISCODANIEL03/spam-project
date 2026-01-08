import os
import email
import string
import nltk
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Backend no interactivo
import matplotlib.pyplot as plt
import io
import base64
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn import datasets
from django.conf import settings

# --- CONFIGURACIÓN ---
# Ajusta esto a donde tengas tu carpeta trec07p descomprimida
DATASET_PATH = '/home/pakoff/Escritorio/UBUNTU/PLyF/datasets/datasets/trec07p'

# Asegurar recursos de NLTK
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# --- 1. CLASE PARSER (Del Notebook) ---
class Parser:
    def __init__(self):
        self.stemmer = nltk.PorterStemmer()
        self.stopwords = set(nltk.corpus.stopwords.words('english'))
        self.punctuation = list(string.punctuation)

    def parse(self, email_path):
        """Lee y parsea un email desde un archivo."""
        if not os.path.exists(email_path):
            return None
        with open(email_path, errors='ignore') as e:
            msg = email.message_from_file(e)
        return None if not msg else self.get_email_content(msg)

    def get_email_content(self, msg):
        subject = self.tokenize(msg['Subject']) if msg['Subject'] else []
        body = self.get_email_body(msg.get_payload(), msg.get_content_type())
        return {"subject": subject, "body": body}

    def get_email_body(self, payload, content_type):
        body = []
        if type(payload) is str and content_type == 'text/plain':
            return self.tokenize(payload)
        elif type(payload) is list:
            for p in payload:
                body += self.get_email_body(p.get_payload(), p.get_content_type())
        return body

    def tokenize(self, text):
        for c in self.punctuation:
            text = text.replace(c, "")
        text = text.replace("\t", " ")
        text = text.replace("\n", " ")
        tokens = list(filter(None, text.split(" ")))
        return [self.stemmer.stem(w) for w in tokens if w not in self.stopwords]

# --- 2. FUNCIONES DE CARGA Y ENTRENAMIENTO ---

def load_and_process_data(n_emails):
    """Carga n correos, los limpia y vectoriza."""
    index_path = os.path.join(DATASET_PATH, 'full/index')
    
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No se encontró el índice en: {index_path}")

    # Leer índice
    with open(index_path) as f:
        lines = f.readlines()
    
    # Limitar cantidad
    lines = lines[:n_emails]
    
    parser = Parser()
    corpus = []
    labels = []

    for line in lines:
        label, path = line.strip().split(' ../')
        email_path = os.path.join(DATASET_PATH, path)
        
        parsed_mail = parser.parse(email_path)
        if parsed_mail:
            # Unir subject y body
            text = " ".join(parsed_mail['subject']) + " " + " ".join(parsed_mail['body'])
            corpus.append(text)
            labels.append(label)

    # Vectorizar
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(corpus)
    y = np.array(labels)
    
    return X, y, vectorizer

def train_spam_model(n_samples):
    """Flujo completo: Carga, entrena y evalúa."""
    # 1. Cargar datos
    try:
        X, y, vectorizer = load_and_process_data(n_samples)
    except FileNotFoundError as e:
        return {"error": str(e)}

    # 2. Split (80% train, 20% test para medir métricas reales)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Entrenar BernoulliNB (Como en el notebook)
    clf = BernoulliNB(alpha=1e-10)
    clf.fit(X_train, y_train)

    # 4. Predecir y Métricas
    y_pred = clf.predict(X_test)
    
    f1 = f1_score(y_test, y_pred, pos_label='spam')
    acc = accuracy_score(y_test, y_pred)
    
    # Matriz de confusión simple
    cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
    
    return {
        "metrics": {
            "f1_score": round(f1, 4),
            "accuracy": round(acc * 100, 2),
            "processed_samples": n_samples,
            "test_samples": len(y_test)
        },
        "confusion_matrix": cm.tolist()
    }

# --- 3. GENERACIÓN DE GRÁFICAS (Matplotlib) ---

def generate_iris_plot():
    """Replica la gráfica de límite de decisión con Iris del notebook."""
    iris = datasets.load_iris()
    X = iris["data"][:, (2, 3)] 
    y = (iris["target"] == 2).astype(int)

    clf = GaussianNB() # El notebook usaba Gaussian para este ejemplo visual
    clf.fit(X, y)

    # Meshgrid
    mins = X.min(axis=0) - 0.5
    maxs = X.max(axis=0) + 0.5
    xx, yy = np.meshgrid(np.linspace(mins[0], maxs[0], 71),
                         np.linspace(mins[1], maxs[1], 81))
    
    Z = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])
    Z = Z[:, 1].reshape(xx.shape)

    fig = plt.figure(figsize=(10, 6))
    ax = plt.subplot(111)
    ax.contourf(xx, yy, Z, cmap="RdBu", alpha=0.5)
    ax.contour(xx, yy, Z, [0.5], colors='k')
    ax.plot(X[:, 0][y==1], X[:, 1][y==1], 'r.', label="Clase 1 (Ej. Spam)")
    ax.plot(X[:, 0][y==0], X[:, 1][y==0], 'b.', label="Clase 0 (Ej. Ham)")
    ax.legend()
    ax.set_title("Límite de Decisión (Visualización de Concepto)")
    
    return plot_to_base64(fig)
# ... (imports anteriores se mantienen) ...
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LogisticRegression

# --- GENERACIÓN DE GRÁFICAS DEL NOTEBOOK ---

def plot_to_base64(fig):
    """Convierte una figura de Matplotlib a string Base64"""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight') # bbox_inches ajusta los márgenes
    buffer.seek(0)
    img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close(fig)
    return img_str
# ... imports anteriores ...
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB # Asegúrate de importar esto

# ... (Funciones auxiliares como plot_to_base64 se mantienen igual) ...

def get_decision_boundary_plot(model, X, y, title):
    """Función auxiliar para generar gráficas de frontera de decisión"""
    model.fit(X, y)
    
    # Crear malla
    mins = X.min(axis=0) - 0.5
    maxs = X.max(axis=0) + 0.5
    xx, yy = np.meshgrid(np.linspace(mins[0], maxs[0], 71),
                         np.linspace(mins[1], maxs[1], 81))
    
    # Predecir
    Z = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])
    Z = Z[:, 1].reshape(xx.shape)

    # Plotear
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(1, 2)
    gs.update(hspace=0.8)

    # Subplot 1: Probabilidades
    ax0 = plt.subplot(gs[0])
    ax0.contourf(xx, yy, Z, cmap="RdBu", alpha=0.5)
    ax0.scatter(X[:, 0][y==1], X[:, 1][y==1], c='r', marker='.', s=40)
    ax0.scatter(X[:, 0][y==0], X[:, 1][y==0], c='b', marker='.', s=40)
    ax0.set_title(f"{title} (Probabilidades)")

    # Subplot 2: Frontera Sólida
    ax1 = plt.subplot(gs[1])
    ax1.contour(xx, yy, Z, [0.5], colors='k', linewidths=2)
    ax1.scatter(X[:, 0][y==1], X[:, 1][y==1], c='r', marker='.', s=40)
    ax1.scatter(X[:, 0][y==0], X[:, 1][y==0], c='b', marker='.', s=40)
    ax1.set_title(f"{title} (Límite 0.5)")

    return plot_to_base64(fig)

def generate_notebook_plots():
    # 1. Cargar datos Iris (Petal length vs Petal width)
    iris = datasets.load_iris()
    X = iris["data"][:, (2, 3)]
    y = (iris["target"] == 2).astype(int)

    # --- GRÁFICA 1: SCATTER PLOT ---
    fig1 = plt.figure(figsize=(10, 5))
    plt.scatter(X[:, 0][y == 0], X[:, 1][y == 0], c="b", marker=".", label="Clase 0")
    plt.scatter(X[:, 0][y == 1], X[:, 1][y == 1], c="r", marker=".", label="Clase 1")
    plt.title("Distribución de Datos (Iris)")
    plt.legend()
    plot_scatter = plot_to_base64(fig1)

    # --- GRÁFICA 2: GAUSSIAN NAIVE BAYES (La que faltaba) ---
    # Genera curvas suaves
    plot_gnb = get_decision_boundary_plot(GaussianNB(), X, y, "Gaussian Naive Bayes")

    # --- GRÁFICA 3: REGRESIÓN LOGÍSTICA ---
    # Genera una línea recta
    plot_lr = get_decision_boundary_plot(LogisticRegression(), X, y, "Regresión Logística")

    return {
        "scatter": plot_scatter,
        "gaussian": plot_gnb,
        "logistic": plot_lr
    }