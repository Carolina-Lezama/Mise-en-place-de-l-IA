# GLM-OCR
modèle ouvert GLM (General Language Model). Il s'agit d'une approche OCR multimodale spécialisée dans l'analyse et l'extraction structurée de documents (texte dense, tableaux, formules mathématiques, mises en page complexes) au format texte, Markdown ou JSON.

un modèle dédié comme GLM-OCR se situe à l'intersection de la détection de structure et du VLM:
- Rôle principal : transformer une image de document ou une page PDF rasterisée en représentation textuelle fidèle et structurée (texte brut, Markdown, HTML pour tableaux complexes, LaTeX pour équations, voire paires clé-valeur).

- Logique architecturale générale : il s'appuie sur un encodeur visuel adapté à la haute résolution (indispensable pour lire de très petits caractères sans que les patchs ne deviennent flous), couplé à un décodeur de la famille GLM entraîné massivement sur des corpus documentaires multilingues et structurés. Les pipelines spécialisés intègrent aussi souvent une étape de détection de mise en page (layout analysis) pour isoler les blocs (titres, paragraphes, tableaux, figures) et les traiter proprement dans le bon ordre de lecture.

un modèle OCR spécialisé accélère le traitement par page et limite les « bavardages » ou reformulations non souhaitées (il transcrit au lieu d'inventer).

# Qwen
Qwen est la grande famille de modèles ouverts d'Alibaba (comprenant des modèles de langage purs comme la série Qwen3, et des modèles multimodaux vision-langage comme Qwen2.5-VL ou Qwen3-VL).

- Scénario A — Qwen est utilisé comme LLM pur (ex. Qwen3-8B) : dans ce cas, le pipeline suit une approche en deux étapes (Two-Stage Pipeline). D'abord, GLM-OCR extrait fidèlement le texte et les tableaux depuis l'image. Ensuite, Qwen reçoit ce texte structuré pour accomplir des tâches cognitives : corriger les incohérences contextuelles, extraire des champs métier dans un schéma JSON strict, classifier le document, résumer, traduire ou répondre à des questions via RAG (Retrieval-Augmented Generation).

- Scénario B — Qwen est utilisé comme VLM (ex. Qwen3-VL / Qwen2.5-VL) : dans ce cas, les deux modèles peuvent être comparés (benchmarking : vitesse, précision OCR, fidélité des tableaux, coût VRAM), ou combinés (GLM-OCR pour le parsing de masse à bas coût, Qwen-VL en recours pour les pages ambiguës nécessitant du raisonnement visuel, comme interpréter un graphique ou une figure).


# De l'apprentissage automatique classique à l'IA multimodale
une fonction mathématique paramétrée apprend à minimiser une erreur sur des exemples.

En apprentissage classique, c'est toi qui fabriques les caractéristiques (feature engineering): tu crées manuellement des colonnes parlantes avant d'entraîner le modèle.

En apprentissage profond (Deep Learning), les données entrent sous forme brute (pixels d'une image, séquences de texte, audio) et des dizaines de couches de neurones artificiels apprennent automatiquement des représentations hiérarchiques: d'abord des contours ou des syllabes, puis des caractères, des mots, des tableaux, et enfin du sens.

L'outil de référence en recherche académique et pour les modèles ouverts modernes est PyTorch

## Le tenseur (Tensor):
Le tenseur (Tensor) : une généralisation multidimensionnelle d'une matrice (similaire à un tableau NumPy, mais capable d'être calculé en parallèle sur une carte graphique GPU). Une image couleur est par exemple un tenseur de forme $(C, H, W)$ : canaux (RVB), hauteur et largeur.

## Les paramètres (poids et biais) :
de nombres flottants ajustés durant l'entraînement. Quand on parle d'un modèle « 8B », il contient environ 8 x 10^9 paramètres.

## La rétropropagation (Backpropagation) :
le mécanisme mathématique (règle de dérivation en chaîne) qui calcule comment ajuster chaque paramètre pour réduire la fonction de perte (loss).

Point clé pour la mise en place : lors de l'utilisation d'un modèle déjà entraîné (inférence), on fige les poids et on coupe le calcul des gradients — c'est beaucoup moins coûteux que l'entraînement.

# Comment la machine « lit » : Tokens et Embeddings
Un réseau de neurones ne comprend ni les lettres ni les phrases : il ne manipule que des nombres.

## La tokenisation (Tokenization) : 
le texte est découpé en unités appelées tokens (mots entiers, sous-mots ou caractères). Par exemple, « implémentation » peut être découpé en deux ou trois morceaux fréquents (« implément », « ation »). Chaque token correspond à un identifiant entier dans un dictionnaire fixe.

## L'encodage vectoriel (Embedding) : 
chaque identifiant est converti en un vecteur dense de grande dimension (par exemple 1024 ou 4096 nombres). L'entraînement place les vecteurs de concepts proches géométriquement proches dans cet espace (les vecteurs de « facture » et « montant » pointeront dans des directions voisines).

# Le cœur de l'IA moderne : l'architecture Transformer
le Transformer est la brique fondatrice de presque tous les LLM (comme Qwen) et modèles vision-langage modernes (comme GLM-OCR).

Son innovation centrale est le mécanisme d'auto-attention (Self-Attention) : pour comprendre un token donné, le modèle regarde simultanément tous les autres tokens de la séquence et calcule un score d'importance entre eux.

Mathématiquement, chaque vecteur d'entrée est projeté en trois rôles via des matrices apprises : une requête (Q, Query : « que cherché-je ? »), une clé (K, Key : « quelle information ai-je ? ») et une valeur (V, Value : « quel contenu je transmets ? »). La formule d'attention à produit scalaire mis à l'échelle est:

![alt text](image.png)

Le facteur Dk empêche les produits scalaires de devenir trop grands (ce qui saturerait la fonction softmax et bloquerait l'apprentissage). Le Multi-Head Attention exécute ce mécanisme plusieurs fois en parallèle (« plusieurs têtes ») : une tête peut suivre la grammaire, une autre les références numériques dans un tableau, une autre la structure des titres.

Le schéma ci-dessous illustre l'architecture historique complète encodeur-décodeur du Transformer :

![alt text](<Captura de pantalla 2026-12-27 220556.png>)

1. Le Positional Encoding : l'attention seule ne connaît pas l'ordre des tokens (elle voit un sac de vecteurs). On ajoute donc une information de position aux Input Embeddings pour que la machine distingue « le client paie la banque » de « la banque paie le client ».

2. La pile Encoder Stack (à gauche) : elle lit toute l'entrée en une fois grâce au Multi-Head Self-Attention et en construit une représentation riche. Chaque sous-couche est entourée d'une connexion résiduelle et d'une normalisation (Add & Norm) qui stabilisent l'entraînement des réseaux très profonds

3. La pile Decoder Stack (à droite) : elle génère la sortie un token à la fois (autorégressif). Son Masked Multi-Head Self-Attention masque les tokens futurs pour éviter de « tricher », puis la couche suivante (Multi-Head Attention croisée) consulte la sortie de l'encodeur avant de passer par Feed Forward, Linear et Softmax pour calculer les Output Probabilities sur tout le vocabulaire.

À noter que la majorité des LLM modernes (comme la famille Qwen) sont dits Decoder-only : ils conservent uniquement la partie droite (avec attention masquée) pour traiter le prompt et générer la réponse dans un seul flux continu.

# De l'OCR classique à la compréhension documentaire multimodale

## Pourquoi l'OCR traditionnel atteint ses limites
La reconnaissance optique de caractères (OCR) classique (représentée par des moteurs comme Tesseract) suivait un pipeline rigide en cascade

1. Prétraitement d'image : passage en niveaux de gris, redressement d'inclinaison (deskewing), suppression du bruit et binarisation (noir et blanc pur).
2. Détection de zones et de lignes : recherche géométrique de rectangles contenant du texte.
3. Reconnaissance de caractères : des réseaux convolutifs (CNN) combinés à des réseaux récurrents (RNN/LSTM, architecture CRNN) traduisent une bandelette d'image en séquence de lettres (souvent avec la fonction de perte CTC).

Cette approche fonctionne correctement sur une page de roman propre et imprimée à plat, mais s'effondre dès que le document devient réaliste:

- Mise en page à plusieurs colonnes (l'OCR lit en travers d'une colonne à l'autre).
- Tableaux sans bordures visibles, cellules fusionnées ou hiérarchies imbriquées.
- Formules mathématiques, symboles scientifiques, exposants, indices et diagrammes.
- Documents scannés inclinés, froissés, ombrés, manuscrits ou bilingues.
- Absence totale de compréhension sémantique : il confond facilement un 0 et un O, ou un 1 et un l, car il ne raisonne pas sur le sens global de la phrase.

# Comment un modèle Vision-Langage (VLM) « regarde » une image

Pour dépasser ces limites, l'IA moderne fusionne la vision par ordinateur et les modèles de langage au sein de VLM (Vision-Language Models). La clé pour faire entrer une image dans un Transformer s'appelle le Vision Transformer (ViT) :

![alt text](image-1.png)

1. Découpage en patchs : l'image est coupée en une grille de petits carrés fixes (appelés patchs, par exemple 14x14 ou 16x16 pixels).

2. Projection linéaire (Linear Projection of Flattened Patches) : chaque carré de pixels est aplati en un long vecteur puis projeté dans la même dimension que les embeddings de texte. Ces vecteurs deviennent des tokens visuels.

3. Ajout des positions (Patch + Position Embedding) : tout comme les mots d'une phrase, chaque patch reçoit une coordonnée indiquant où il se trouvait dans la page (en haut à gauche, au milieu d'un tableau, en pied de page).

4. Passage dans le Transformer Encoder : détaillé à droite du schéma (Norm → Multi-Head Attention → Norm → MLP, répété L fois), il permet à chaque patch de communiquer avec tous les autres pour repérer les bordures globales d'un tableau ou relier une légende à son graphique.

La nuance cruciale pour un VLM / OCR moderne : dans le schéma ViT originel ci-dessus, la sortie passe dans une MLP Head pour classifier l'image entière (Bird, Ball, Car...). Dans un modèle OCR multimodal ou VLM, on retire cette tête de classification et on la remplace par un projecteur multimodal (un petit réseau de couches linéaires/MLP ou un Q-Former). Son rôle est d'aligner le « langage géométrique » des tokens visuels dans l'espace vectoriel compris par le décodeur LLM. Le LLM reçoit alors une séquence mixte :

[tokens visuels de la page] + [nstruction : « Convertis cette page en Markdown »]

Et il génère de façon autorégressive le contenu exact en préservant la structure (titres #, tableaux HTML/Markdown, formules en LaTeX, ordre de lecture naturel).

# Tes deux modèles cibles : GLM-OCR et la famille Qwen (« Qwen3.8 »)
Dans une architecture d'intelligence documentaire moderne, on ne demande pas nécessairement à un seul modèle géant de tout faire. On combine souvent un spécialiste visuel compact et un modèle généraliste puissant.

# La « mise en place de l'IA » : théorie de l'infrastructure et du déploiement

Faire tourner un modèle dans un notebook Jupyter sur trois images est très différent de mettre en place un système d'IA fiable, reproductible et rapide.

## Les deux phases de l'inférence (Prefill vs Decode)
- Le Prefill (pré-remplissage) : le modèle traite en parallèle l'intégralité de l'entrée (tous les tokens visuels de la page + ton instruction). Cette étape est limitée par la puissance de calcul (compute-bound). C'est ici que le modèle remplit une mémoire temporaire appelée KV Cache (il stocke les clés K et valeurs V déjà calculées pour ne pas tout recalculer à chaque mot généré).

- Le Decode (génération) : le modèle produit la réponse un token à la fois. À chaque nouveau token, il doit relire tous les poids du modèle depuis la VRAM. Cette étape est limitée par la bande passante mémoire (memory-bandwidth bound). Plus un modèle a de paramètres, plus la lecture de ses poids à chaque token ralentit la génération.

![alt text](image-2.png)

# La quantification (Quantization)

La quantification consiste à compresser des poids stockés en nombres décimaux (16 ou 32 bits) vers des entiers sur 8 ou 4 bits (méthode PTQ, Post-Training Quantization, sans réentraîner tout le modèle).

Attention critique en OCR : la quantification agressive (4 bits) préserve souvent bien la fluidité linguistique d'un chat, mais peut parfois dégrader la précision fine sur des chiffres serrés, des exposants mathématiques ou des petits caractères.

# Moteurs d'inférence (Serving) et architecture logicielle

En mise en place professionnelle, on distingue deux couches logicielles :

1. Prototypage expérimental : charger directement le modèle en Python avec PyTorch et la bibliothèque Hugging Face transformers. C'est idéal pour inspecter les tenseurs, tester des hyperparamètres et comprendre le code en profondeur, mais peu efficace dès qu'il faut traiter des centaines de pages en parallèle

2. Moteur d'inférence dédié (Serving Engine) : des serveurs spécialisés comme vLLM (célèbre pour son algorithme PagedAttention, qui gère la mémoire du KV Cache comme un système d'exploitation gère la RAM, et le continuous batching), SGLang, ou des outils locaux plus simples comme Ollama. Ils exposent généralement une API REST HTTP compatible avec le format OpenAI (/v1/chat/completions), ce qui découple totalement le modèle de ton application : ton code client (Python, script batch ou interface web) ne fait qu'envoyer une requête HTTP JSON.

En combinant cela avec Docker (et le NVIDIA Container Toolkit sous Linux/WSL2 pour donner au conteneur l'accès au GPU hôte), tu obtiens un déploiement reproductible : les versions de Python, PyTorch, CUDA et des bibliothèques restent verrouillées entre ton ordinateur de développement et le serveur de laboratoire.

# Feuille de route : comment implémenter le projet à partir de zéro

1. Vérifier les spécifications et l'infrastructure matérielle
2. Construire un environnement reproductible (PyTorch et Docker)
    21. Documente toutes les dépendances dès le départ dans un fichier requirements.txt ou pyproject.toml.
3. Constituer un mini-jeu de données de test représentatif: Avant de coder le pipeline final, rassemble 15 à 30 pages variées représentant ton cas d'usage réel : texte simple, document multi-colonnes, tableau complexe, formules, scan bruité, texte en français/anglais. Rédige manuellement la sortie attendue (Ground Truth en Markdown ou JSON) pour quelques pages clés afin de pouvoir mesurer objectivement la qualité.
4. Réaliser un test unitaire isolé pour chaque modèle: Déploie et teste d'abord GLM-OCR seul : convertis une page PDF en image haute résolution (par exemple via pdf2image ou PyMuPDF), soumets-la au modèle, et observe la sortie brute, le temps par page et le pic de VRAM. Fais ensuite exactement le même test isolé pour Qwen (en entrée texte si LLM pur, ou image + texte si VLM). Consigne les différences dans un carnet de suivi ou un tableau de logs.
5. Orchestrer le pipeline de mise en place en API modulaire: Passe d'un script monolithique à une architecture modulaire : un service d'inférence (ex. vLLM ou serveur compatible API OpenAI conteneurisé avec Docker) qui garde les modèles chargés en VRAM, et un orchestrateur Python qui gère : l'ingestion PDF → image, l'appel à GLM-OCR, le passage du texte structuré à Qwen avec une consigne stricte et un schéma de validation (ex. Pydantic pour garantir un JSON valide), la gestion des erreurs/reprises et la journalisation des résultats dans une base de données (PostgreSQL ou fichiers structurés).
6. Évaluer, comparer et optimiser (quantification et batching): Exécute ton mini-benchmark sur plusieurs configurations : précision native (BF16/FP16) vs quantifiée (INT8/INT4), traitement page par page vs traitement par lots (batching), GLM-OCR seul vs GLM-OCR + Qwen. Mesure à la fois la qualité documentaire et la performance système pour justifier techniquement tes choix d'architecture.

# Aperçu conceptuel de l'orchestration
0. Document PDF / Image
1. [Prétraitement]  ──► Conversion PDF -> Images (DPI adapté, ex. 200-300 DPI)
2. [Service GLM-OCR] ──► Inférence multimodale (via API ou PyTorch)
3. [Validation intermédiaire] ──► Contrôle de complétude & découpage (chunking)
4. [Service Qwen]    ──► Post-traitement sémantique, extraction JSON stricte,
5. [Validation de schéma (Pydantic) & Stockage] ──► Base SQL / JSON / Logs de métriques

# Comment évaluer scientifiquement ton système
dire « la sortie a l'air bien » ne suffit jamais : il faut des métriques quantitatives couvrant deux axes distincts.

## Axe 1 : Qualité d'extraction et de raisonnement
- CER (Character Error Rate) : Idéal pour mesurer la précision pure d'un OCR; Un CER proche de 0 indique une transcription presque parfaite (et permet de repérer rapidement si les accents français é, è, ê, ç posent problème).
- WER (Word Error Rate) : identique au CER, mais calculé au niveau des mots entiers. Très sensible aux fusions/coupures de mots dues à la mise en page.
- Fidélité structurelle (tableaux) : pour un tableau, le CER ne reflète pas si une cellule a glissé dans la mauvaise colonne. On utilise des métriques d'arborescence comme le TEDS (Tree Edit Distance-based Similarity), qui compare la structure HTML du tableau extrait à la vérité terrain.
- Exactitude d'extraction structurée (JSON) : si Qwen extrait des champs métier (date, titre, auteur, montant), mesure la précision, le rappel et le score F1 par champ, ainsi que le taux de validité JSON (pourcentage de sorties respectant strictement le schéma attendu sans erreur de syntaxe).

## Axe 2 : Performance de la mise en place (système)
- TTFT (Time To First Token) : latence perçue avant l'arrivée du premier caractère (reflète surtout le coût du Prefill et de l'encodage d'image).
- Débit (Throughput) : mesuré en tokens par seconde et surtout en pages par minute (plus parlant métier).
- Empreinte VRAM maximale : pic mémoire atteint sous charge concurrente pour garantir que le serveur ne plante jamais.

# OCR multimodale et modèles Vision-Langage (VLM)
Le mot multimodal signifie simplement que le modèle traite plusieurs types de données à la fois (modalités), ici l'image (les pixels) et le texte (le langage et la structure). Une OCR multimodale comprend à la fois ce qui est dessiné (colonnes, bordures, exposants, en-têtes, symboles) et ce que ça veut dire (sens des mots, logique d'un tableau).

On l'utilise dès que le document n'est pas un simple texte droit sur fond blanc

# Qu'est-ce qu'un modèle Vision-Langage (VLM) et quelle est la différence avec un modèle « normal » ?
- Un LLM classique ne comprend que du texte (si tu lui donnes une image brute, il ne la « voit » pas). Un modèle de vision classique (comme un CNN) ne comprend que des images et répond par une étiquette fixe (chien, voiture, facture), sans savoir rédiger une phrase ni raisonner en langage naturel.

- VLM (Vision-Language Model) : il réunit les deux mondes dans un même modèle. Tu lui montres une image et tu lui poses une question en texte (ex. « Quels sont les articles dont le prix dépasse 50 $ sur cette facture ? »), et il te répond en texte en s'appuyant sur ce qu'il voit.

En résumé : toute OCR multimodale est un type particulier de VLM, mais spécialisé et entraîné avant tout pour transcrire fidèlement la structure d'une page, plutôt que pour discuter librement d'une photo de vacances.




































































