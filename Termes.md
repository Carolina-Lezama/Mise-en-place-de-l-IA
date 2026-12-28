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

# 3. Tes deux modèles cibles : GLM-OCR et la famille Qwen (« Qwen3.8 »)
Dans une architecture d'intelligence documentaire moderne, on ne demande pas nécessairement à un seul modèle géant de tout faire. On combine souvent un spécialiste visuel compact et un modèle généraliste puissant.


























## Qwen3.8






















































douts:
cest quoi une ocr multimodale et exactement quand on en utiline une, donne moi des example dans la vie reel
cest quoi un modele multimodaux vision languages et quelle est la difference entre lui et un modele normal

jai pas bien compris qu'es ce que cest le tenseur et la retropropagation, et sois claire avec ce point cle, pourque coupe le calcul des gradients ca ne ruine pas le modele? et comment on fait ca et figer les poids

jai pa bien compris  La formule d'attention à produit scalaire mis à l'échelle pourquoi on lutilise et explique moi chaque terme dans la formule

cest quoi softmax et le facteur dk, donne moi une example reel pour exprimer comment ca fonctionne

cest quoi encodeur-décodeur du Transformer

explique limage ajoute et explieque le diagramme de flux de données

explique moi ce point la: À noter que la majorité des LLM modernes (comme la famille Qwen) sont dits Decoder-only : ils conservent uniquement la partie droite (avec attention masquée) pour traiter le prompt et générer la réponse dans un seul flux continu.

cest quoi le le Vision Transformer

tu veux dire quoi avec répété L fois? cest une cantite incertaine? o defini mais ca depends

explique bien:
La nuance cruciale pour un VLM / OCR moderne : dans le schéma ViT originel ci-dessus, la sortie passe dans une MLP Head pour classifier l'image entière (Bird, Ball, Car...). Dans un modèle OCR multimodal ou VLM, on retire cette tête de classification et on la remplace par un projecteur multimodal (un petit réseau de couches linéaires/MLP ou un Q-Former). Son rôle est d'aligner le « langage géométrique » des tokens visuels dans l'espace vectoriel compris par le décodeur LLM. Le LLM reçoit alors une séquence mixte :

$$[\text{tokens visuels de la page}] + [\text{instruction : « Convertis cette page en Markdown »}]$$


me quede en Comparaison synthétique des approches