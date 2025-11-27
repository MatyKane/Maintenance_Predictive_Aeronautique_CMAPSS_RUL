# **1. Description du projet**

**Apprendre la relation : capteurs(𝑡)  ⇒ temps restant avant panne**

**À partir de l’état actuel du moteur, estimer combien de cycles il reste au moteur.**

***

Ce projet utilise le dataset CMAPSS de la NASA pour la maintenance prédictive des moteurs à turbine d'avion. L'objectif est de prédire la **Remaining Useful Life (RUL) « durée de vie utile restante »** des moteurs à partir de données de capteurs simulées.

Dans le contexte aéronautique ou industriel, c’est **le nombre de cycles, heures ou unités de fonctionnement restant avant qu’un composant, un moteur ou un système tombe en panne ou nécessite une maintenance majeure.**

Par exemple, si un moteur d’avion a un RUL de 50 cycles, cela veut dire qu’on estime qu’il pourra encore fonctionner 50 cycles de vol avant d’atteindre une limite critique.

C’est un indicateur clé pour la maintenance prédictive : il permet de planifier les interventions avant qu’une panne n’arrive, ce qui réduit les coûts et augmente la sécurité.

Dans le dataset CMAPSS, la colonne RUL est calculée à partir du nombre de cycles restant pour chaque moteur simulé.


**Contenu:**
* Prétraitement et nettoyage des données
* Feature engineering (moyennes glissantes)
* Modélisation classique (Random Forest)
* Modélisation séquentielle (LSTM) pour séries temporelles
* Modélisation séquentielle avancée (CNN-LSTM) 
* Évaluation des modèles (MAE)
* Visualisations métier
* Explicabilité avec SHAP
* Génération d'un mini rapport PDF prêt à intégrer dans un portfolio


**2. Dataset**

Le dataset CMAPSS contient des séries temporelles de capteurs de moteurs d’avion en fonctionnement.
Chaque moteur est simulé jusqu’à la panne : mon objectif est de prédire la Remaining Useful Life (RUL) à partir des mesures capteurs.
* **Nom :** Turbofan Engine Degradation Simulation Data Set (CMAPSS)
* **Source :** NASA Prognostics Center of Excellence https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository
* **Exemple utilisé :** `train_FD001.txt - 'test_FD001.txt' - 'RUL_FD001.txt'`
* **Ce que contient chaque fichier : :**
    * **unit_number :** identifiant du moteur
    * **time : cycle :** nombre de cycles de fonctionnement
    * **op_setting_1..3 :** conditions d'opération (3 paramètres de fonctionnement)
    * **sensor_1..21 :** mesures de capteurs (~21 capteurs)
    * **RUL :** durée de vie restante (Pas de RUL dans les données brutes : il faut le calculer dans le notebook)


**3. Résultats attendus**
* MAE Random Forest : ~15-20 cycles (dépend du dataset exact et split)
* MAE LSTM : ~12-18 cycles (amélioration possible avec tuning)
* Graphiques : RUL réelle vs RUL prédite, RUL max par moteur, importance des capteurs (SHAP)


**4. Ce projet permet de :**
* Montrer une compréhension des données aéronautiques et des capteurs
* Illustrer l'application de modèles classiques et séquentiels pour la maintenance prédictive
* Fournir un mini rapport PDF professionnel pour les recruteurs
* Valoriser les compétences techniques (Python, ML, DL)

***

    train_df
      ├─ calcul RUL
      ├─ normalisation
      ├─ création séquences
      └─ entraînement modèle
              ↓
          modèle entraîné
              ↓
    test_df ──► création dernière séquence (X_test)
              ↓
          prédiction RUL (y_pred)
              ↓
    rul_df ──► comparaison → RMSE / MAE / visualisations métier

    ***

**🧑‍💻 Auteur**

**Maty KANE**

Projet réalisé dans le cadre de mes travaux personnels