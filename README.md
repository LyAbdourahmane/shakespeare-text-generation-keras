# Shakespeare Text Generation (Keras GRU)

Projet d'exemple pour entraîner un modèle RNN (GRU) afin de générer du texte dans le style de Shakespeare à partir d'un corpus local (`shakespeare.txt`). Le pipeline principal est implémenté dans le notebook `shakespeare_text_generation.ipynb`.

**Contenu du dépôt**

- `shakespeare_text_generation.ipynb` : Notebook principal (prétraitement, construction du dataset, modèle, entraînement et génération).
- `shakespeare.txt` : Corpus texte utilisé pour l'entraînement.
- `shakespeare.keras` : Fichier de poids du modèle (généré après entraînement).

**Objectif** :

- Préparer les séquences de caractères depuis le texte de Shakespeare.
- Entraîner un modèle RNN (GRU) pour prédire le caractère suivant.
- Générer du texte à partir d'une amorce (seed).

**Prérequis**

- Python 3.10+ (recommandé)
- Pip
- Les bibliothèques Python suivantes : `numpy`, `pandas`, `matplotlib`, `tensorflow`.

Installation (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install numpy pandas matplotlib tensorflow
```

Remarques sur les chemins (Colab vs local) :

- Le notebook a été développé en partie pour Google Colab et utilise des chemins comme `/content/shakespeare.txt` et `/content/shakespeare.keras`.
- Sur votre machine locale (Windows), modifiez ces chemins dans `shakespeare_text_generation.ipynb` :
  - Remplacez `/content/shakespeare.txt` par `./shakespeare.txt` ou le chemin absolu `c:\Users\laelo\Desktop\text_gen\shakespeare.txt`
  - Remplacez `/content/shakespeare.keras` par `./shakespeare.keras` ou le chemin absolu correspondant.

Exécution (usage) :

- Ouvrir le notebook `shakespeare_text_generation.ipynb` avec JupyterLab / Jupyter Notebook ou VS Code et exécuter les cellules dans l'ordre.
- Cellule utile pour l'entraînement : celle qui appelle `model.fit(...)`. Les callbacks sauvegardent les meilleurs poids dans `shakespeare.keras`.
- Pour générer du texte après avoir chargé les poids :

```python
# Adapter les chemins si nécessaire
model = estimator(vocab_size=vocab_size, embed_dim=embed_dim, rnn_units=1024, batch_size=1)
model.load_weights('./shakespeare.keras')
model.build(tf.TensorShape([1,None]))
print(generate_txt(model, 'JULIET', gen_size=500, temp=1.0))
```

Conseils et bonnes pratiques :

- Si la RAM GPU/CPU est limitée, réduisez `rnn_units`, `batch_size` ou `seq_len` dans le notebook.
- La température (`temp`) contrôle la diversité du texte généré :
  - `temp < 1.0` -> sorties plus conservatrices
  - `temp > 1.0` -> sorties plus créatives mais parfois incohérentes
- Sauvegardez fréquemment vos poids et conservez une copie du corpus brut.
