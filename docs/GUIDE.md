# Guide d'utilisation — VoxCPM2 Voice Studio

Ce guide s'adresse à tout le monde, y compris aux personnes qui n'ont jamais utilisé Python. Les termes techniques sont expliqués la première fois qu'ils apparaissent.

## Sommaire

1. [Les mots à connaître](#1-les-mots-à-connaître)
2. [Installation pas à pas](#2-installation-pas-à-pas)
3. [Préparer une bonne voix de référence](#3-préparer-une-bonne-voix-de-référence)
4. [L'application, onglet par onglet](#4-lapplication-onglet-par-onglet)
5. [Pendant le rendu : lire le journal](#5-pendant-le-rendu--lire-le-journal)
6. [Régler la vitesse selon votre carte graphique](#6-régler-la-vitesse-selon-votre-carte-graphique)
7. [Bien préparer son texte](#7-bien-préparer-son-texte)
8. [Problèmes courants](#8-problèmes-courants)
9. [Questions fréquentes](#9-questions-fréquentes)

---

## 1. Les mots à connaître

| Terme | Signification |
|---|---|
| **Voix de référence** | Court enregistrement (10 à 30 s) de la voix à imiter. |
| **Transcription** | Le texte prononcé dans la voix de référence, mot pour mot. |
| **Modèle** | Le « cerveau » qui fabrique la voix : VoxCPM2 (2 milliards de paramètres, OpenBMB), environ 5 Go, téléchargé une seule fois. |
| **Chunk (morceau)** | Le texte est découpé en morceaux d'une phrase environ, générés séparément puis assemblés. |
| **Lot** | Groupe de morceaux confiés d'un coup au moteur, qui les répartit entre les cartes graphiques. |
| **VRAM** | La mémoire de la carte graphique. Une instance de VoxCPM2 en occupe environ 6 Go. |
| **GPU** | La carte graphique. L'application a besoin d'une carte NVIDIA pour être rapide. |
| **Whisper** | Un modèle de reconnaissance vocale : il « écoute » de l'audio et l'écrit en texte. Le studio s'en sert pour transcrire les voix de référence et vérifier les phrases générées. Téléchargé au premier usage (environ 1,6 Go). |
| **M4B** | Le format standard des livres audio : un seul fichier, avec chapitres, couverture, titre et auteur. |
| **Création de voix** | VoxCPM2 invente aussi une voix à partir d'une description écrite (« une vieille dame à la voix tremblante… »), avec le même modèle : rien de plus à télécharger. |
| **Karaoké (.ass)** | Des sous-titres où chaque mot se colore au moment où il est prononcé. |

---

## 2. Installation pas à pas

### 2.1 Télécharger l'application

1. Sur la page GitHub du projet, cliquez sur le bouton vert **Code**, puis **Download ZIP**.
2. Décompressez le fichier dans un dossier **simple et local**, par exemple `D:\voxcpm-studio`.
   - Évitez le Bureau, OneDrive, Google Drive ou Dropbox : la synchronisation de plusieurs gigaoctets de fichiers ralentit tout et peut bloquer l'installation.
   - Prévoyez **15 Go** d'espace libre.

### 2.2 Lancer l'installation

Double-cliquez sur **`installer.bat`**. Une fenêtre noire s'ouvre et affiche cinq étapes :

| Étape | Ce qui se passe | Durée |
|---|---|---|
| **1/5 Python 3.12** | Cherche Python 3.12. S'il est absent, propose de l'installer : tapez `O` pour oui. | 1 à 3 min |
| **2/5 Environnement** | Crée le dossier `voxcpm_env`, qui contient tous les composants. Il ne touche à rien d'autre sur votre ordinateur. | quelques secondes |
| **3/5 Paquets** | Télécharge PyTorch (le moteur de calcul, environ 2,5 Go) puis les autres composants. | 5 à 20 min |
| **4/5 ffmpeg** | Vérifie ffmpeg, l'outil qui fabrique les MP3 et les vidéos. Propose de l'installer s'il manque. | 1 à 2 min |
| **5/5 Modèle** | Propose de télécharger le modèle maintenant (environ 5 Go). Si vous répondez `N`, il sera téléchargé au premier rendu. | 2 à 10 min |

À la fin, une ligne doit afficher le nom de votre carte graphique, par exemple :

```
PyTorch 2.7.1+cu128 | GPU : NVIDIA GeForce RTX 4070
```

Si elle affiche **AUCUN**, consultez la section [Problèmes courants](#8-problèmes-courants).

> 💡 `installer.bat` peut être relancé sans risque : il complète ce qui manque et ne détruit rien.

### 2.3 Lancer l'application

Double-cliquez sur **`lancer_studio.bat`**. La fenêtre de l'application s'ouvre immédiatement. Le modèle n'est chargé qu'au premier rendu, ce qui prend environ une minute, puis il reste en mémoire tant que l'application est ouverte.

### 2.4 Désinstaller

Supprimez simplement le dossier de l'application. Le modèle téléchargé se trouve dans `C:\Users\<votre nom>\.cache\huggingface` : supprimez aussi ce dossier pour récupérer les 5 Go.

---

## 3. Préparer une bonne voix de référence

La qualité de la voix clonée dépend presque entièrement de cet enregistrement.

**À faire**
- ✅ **10 à 30 secondes** de parole continue. Une référence plus courte (10 à 15 s) accélère aussi chaque phrase.
- ✅ **Une seule personne**, au calme, sans musique ni écho.
- ✅ Le **ton que vous voulez obtenir** : posé pour un livre audio, vivant pour une vidéo. Le modèle reprend le ton de l'extrait.
- ✅ Un fichier **WAV** si possible. MP3 et FLAC sont aussi acceptés.
- ✅ Une **transcription exacte**, mot pour mot, avec la ponctuation, collée dans le champ prévu.

**À éviter**
- ❌ Un extrait coupé au milieu d'un mot.
- ❌ Une transcription approximative : le modèle s'en sert pour comprendre comment la voix prononce chaque son.
- ❌ La voix de quelqu'un sans son accord.

**Pas envie de taper la transcription ?** Cliquez sur **🎧 Transcrire automatiquement** : Whisper écoute l'extrait et remplit le champ en quelques secondes. Relisez quand même le résultat : un nom propre ou un mot rare peut être mal compris.

Si vous laissez la transcription vide, l'application utilise seulement l'**empreinte** de la voix. Ça fonctionne, mais le résultat est nettement moins fidèle.

---

## 4. L'application, onglet par onglet

En bas de la fenêtre, quel que soit l'onglet :
- **Aperçu du découpage** : montre comment le texte sera découpé et nettoyé, sans lancer le modèle. Utile pour repérer un problème avant un long rendu.
- **▶ Générer l'audio** : lance le rendu.
- **⏹ Arrêter** : interrompt le rendu. Ce qui a déjà été produit est enregistré avec le suffixe `-partiel`.
- **📂 Dossier** et **🔊 Lire** : ouvrent le dossier de sortie ou le dernier fichier produit.

### Onglet « Entrées »

| Champ | Explication |
|---|---|
| **Voix par défaut** | Menu des voix du dossier des voix : choisir un nom remplit le fichier de référence et sa transcription. Le bouton ⭐ *Par défaut* de l'onglet *Personnages* fait la même chose pour la voix sélectionnée. |
| **Voix de référence** | Le fichier audio de la voix à imiter. |
| **Transcription exacte** | Le texte prononcé dans cet extrait. Le bouton **🎧 Transcrire automatiquement** le remplit pour vous. |
| **Fichier texte à lire** | Votre texte : `.docx` (Word), `.md` ou `.txt`. |
| **Dossier de sortie** | Où enregistrer le résultat. Par défaut, le dossier du texte. |
| **Nom de base du rendu** | Le nom du fichier produit. Cochez **Horodater** pour ne jamais écraser un rendu précédent : la date et l'heure sont alors ajoutées au nom. |

### Onglet « Voix & Découpage »

| Réglage | Conseil |
|---|---|
| **Ton / émotion** | Sans effet avec les modèles *Base* utilisés pour le clonage : le ton vient de la voix de référence. |
| **Langue de synthèse** | La langue du texte à lire. |
| **Taille max d'un chunk** | 350 caractères est un bon compromis. Avec des phrases plus courtes, les intonations sont plus naturelles, mais le rendu est un peu plus lent. |
| **Phrases générées en parallèle (lot)** | Voir la [section 6](#6-régler-la-vitesse-selon-votre-carte-graphique). |
| **Silences** | Pauses ajoutées après une virgule, un point ou un paragraphe, en secondes. |
| **Niveau cible (dBFS)** | Volume maximal de chaque phrase. −3 est fort sans saturer. |
| **Fréquence supplémentaire** | Crée aussi une version en 44 100 Hz (standard des CD et des podcasts) ou en 48 000 Hz (standard de la vidéo). |

### Onglet « Personnages »

Cet onglet rassemble les voix des **dialogues à plusieurs voix** et permet d'en **créer de nouvelles à partir d'une simple description**.

**Dialogues à plusieurs voix**
1. Placez dans un dossier un extrait audio par personnage : `Marie.wav`, `Paul.wav`… La règle est la même que pour la voix principale : 10 à 30 s, au calme. Vous pouvez aussi les **créer par description** (voir plus bas).
2. Indiquez ce dossier dans **Dossier des voix**. La liste affiche les voix trouvées, avec leur balise.
3. Dans votre texte, commencez chaque réplique par le nom du personnage entre crochets :

   ```
   [Marie] Tu as vu l'heure ?
   [Paul] : Il est encore tôt.
   Le vent se leva sur la lande.
   ```

   La balise vaut pour **un paragraphe**. Le paragraphe suivant, s'il n'a pas de balise, revient à la voix principale (celle de l'onglet *Entrées*). La balise `[Narrateur]` désigne aussi la voix principale.
4. La transcription de chaque voix se met dans un fichier texte du même nom (`Marie.txt`). S'il manque, Whisper la crée automatiquement au premier rendu.

Sous la liste : **▶ Écouter** (ou double-clic), **📋 Copier la balise** (à coller dans votre texte), **🔀 Propositions…** et **📂 Dossier**. Le bouton **Aperçu du découpage** indique pour chaque balise si la voix a été trouvée. Une voix introuvable est remplacée par la voix principale.

**Créer une voix à partir d'une description**
1. Donnez un **nom** : ce sera la balise. `Gaspard` donne `Gaspard.wav` et s'utilise avec `[Gaspard]`.
2. Choisissez un **modèle** de description dans la liste, ou écrivez la vôtre : âge, timbre, débit, caractère. L'anglais donne les résultats les plus sûrs pour la *description* ; la voix, elle, parle la langue choisie dans *Voix & Découpage*.

   ```
   An old fisherman in his sixties with a rough, salty voice. He speaks slowly,
   with a strong, warm laugh in his tone.
   ```
3. La **phrase d'essai** est ce que la voix va prononcer. Elle devient sa transcription de référence : gardez 10 à 15 secondes de texte simple, sans chiffres ni sigles.
4. **Propositions** : le modèle tire chaque voix au hasard. Avec 3 propositions, vous obtenez trois variantes de la même description. Avec **Installer la plus fidèle**, Whisper réécoute chacune et installe celle qui lit le mieux la phrase d'essai.
5. Cliquez sur **✨ Créer la voix**.

La voix est **enregistrée automatiquement dans le dossier des voix** (`voix\` dans le dossier de l'application si aucun n'est indiqué) : `Gaspard.wav`, `Gaspard.txt` (la phrase prononcée) et `Gaspard.description.txt` (la description, pour la recréer plus tard). Toutes les propositions sont gardées dans `voix\_propositions\` : **🔀 Propositions…** permet de les écouter et d'en installer une autre. Si une voix du même nom existait, elle est rangée dans `voix\_anciennes\` : rien n'est jamais supprimé.

La voix créée s'utilise ensuite exactement comme une voix enregistrée : elle est clonée par le modèle principal, au même rythme de rendu. Elle peut aussi servir de **voix principale** : choisissez *Gaspard* dans le menu **Voix par défaut** de l'onglet *Entrées* (sa transcription se charge toute seule).

Le modèle de création (≈ 4 Go de mémoire vidéo) est déchargé après chaque création, sauf si vous cochez **Garder le modèle chargé** pour enchaîner plusieurs essais. Il est de toute façon libéré au lancement d'un rendu audio.

### Onglet « Livre & Qualité »

**Qualité**
- **Contrôle qualité automatique (Whisper)** : une fois toutes les phrases générées, Whisper les réécoute une à une et compare ce qu'il entend au texte. Une phrase trop différente (mot sauté, répétition, boucle) est **régénérée automatiquement**, deux fois au plus, et la meilleure version est gardée. Comptez 10 à 20 % de temps en plus. Les phrases encore douteuses sont listées dans le journal.
- **Créer les sous-titres (.srt)** : un fichier de sous-titres parfaitement synchronisé, à joindre à votre vidéo YouTube (*Sous-titres → Importer un fichier*).

- **Créer les sous-titres karaoké (.ass, mot à mot)** : chaque mot se colore à l'instant où il est prononcé. Après la génération, Whisper repère le moment exact de chaque mot ; le texte affiché reste celui de votre document (orthographe et ponctuation comprises). Réglez la **police**, la **taille** (pour une image de 1080 px de haut), la **couleur** des mots déjà prononcés (`#FFD700` = or) et la **position** (bas, centre, haut). Le fichier `.ass` s'ouvre dans VLC ou mpv à côté de l'audio ou de la vidéo, et peut être **incrusté dans la vidéo** (onglet *Vidéo*). Si Whisper ne peut pas horodater un passage, ses mots sont répartis d'après leur longueur : le journal l'indique.

**Livre audio**
- Cochez **Créer un livre audio M4B** : le studio découpe le livre en chapitres d'après les **titres** du document (style *Titre 1* de Word, ou ligne `#` en Markdown).
- Renseignez le **titre**, l'**auteur** et, si vous le souhaitez, une **couverture** (JPG ou PNG, carrée de préférence).
- Vous obtenez un fichier `.m4b` lisible dans Apple Livres, VLC, Smart AudioBook Player, BookPlayer… avec des chapitres navigables, et un fichier `-chapitres.txt` prêt à coller dans une description YouTube.

**Correction**
- Avec **Conserver les morceaux** coché (par défaut), chaque phrase est gardée dans un dossier `…_projet`, à côté du rendu.
- **✎ Corriger des phrases…** ouvre la liste des phrases du dernier rendu, avec leur score de contrôle qualité. Les phrases douteuses sont en rouge. Double-cliquez sur une phrase pour l'écouter, sélectionnez celles à refaire, puis cliquez sur **🔁 Régénérer la sélection**. Seules ces phrases sont recalculées, puis tous les fichiers (WAV, MP3, SRT, M4B) sont refaits en quelques secondes.
- Pour corriger un rendu plus ancien, le bouton propose d'ouvrir son fichier `projet.json`.

### Onglet « Export MP3 »

Cochez **Générer aussi un fichier MP3** pour obtenir un fichier plus léger. Le **mono** à 128 ou 192 kbit/s convient très bien à la voix. Si ffmpeg n'est pas détecté, indiquez son emplacement ou cliquez sur **🔍 Détecter ffmpeg**.

### Onglet « Vidéo »

Cet onglet fabrique une vidéo à partir d'**une image fixe** (une couverture, par exemple) et d'**une piste audio**.
- **↩ Utiliser le dernier rendu TTS** reprend automatiquement le fichier audio que vous venez de générer.
- **Enchaîner automatiquement** lance la vidéo dès que l'audio est terminé.
- **Résolution** : 1920 × 1080 pour YouTube, 1080 × 1920 pour les Shorts et les Reels.
- **Images par seconde** : pour une image fixe, 1 ou 2 suffisent, et la vidéo est beaucoup plus rapide à produire.
- **Sous-titres karaoké** : après un rendu avec l'option karaoké, le fichier `.ass` est proposé automatiquement. Cochez **Incruster dans la vidéo** pour que les mots s'illuminent directement dans l'image (YouTube n'affiche pas les fichiers `.ass`). La vidéo passe alors à 25 images par seconde au moins, pour un surlignage fluide. En 9:16 (Shorts), les lignes se replient d'elles-mêmes.

### Onglet « Fusion & Chapitres »

Cet onglet sert à **assembler plusieurs fichiers audio**, par exemple les chapitres d'un livre lus séparément.

1. **➕ Ajouter…** les fichiers, puis ordonnez-les avec **▲** et **▼**.
2. Donnez un **libellé** à chaque segment : double-cliquez dessus pour le modifier. Ce libellé devient le titre du chapitre.
3. Réglez le **silence entre segments** et la **normalisation** : « Par segment » harmonise le volume des fichiers entre eux. La cible **−16 LUFS** convient aux podcasts, **−14 LUFS** à YouTube et Spotify.
4. Cliquez sur **🔗 Fusionner**.

Le **chapitrage** est généré automatiquement : copiez-le dans la description YouTube pour obtenir des chapitres cliquables. L'application vous avertit si les règles de YouTube ne sont pas respectées : le premier chapitre doit commencer à 00:00, il faut au moins 3 chapitres, et chacun doit durer au moins 10 s. Les chapitres peuvent aussi être intégrés au fichier lui-même : ils sont alors reconnus par les lecteurs de podcasts et de livres audio.

### Onglet « Dépôt »

Le **dossier de dépôt** automatise la lecture d'une **série de textes**, par exemple les chapitres d'un roman.

1. Choisissez un **dossier de dépôt**, et si vous le souhaitez un **dossier des rendus** (par défaut, le sous-dossier `rendus` du dépôt).
2. Réglez la voix et les exports dans les autres onglets comme pour un rendu normal (voix principale, MP3, SRT, karaoké, M4B…).
3. Cliquez sur **▶ Démarrer la surveillance**, puis déposez vos fichiers `.docx`, `.md` ou `.txt` dans le dossier.

Les textes sont lus **un par un, dans l'ordre de leur nom** : `chapitre-2` passe avant `chapitre-10`. Chaque rendu porte le nom de son texte (`chapitre-03.docx` → `chapitre-03.wav`, `.mp3`, `.srt`…). Un fichier en cours de copie est attendu jusqu'à ce que sa taille ne change plus. La liste indique l'état de chaque texte : *en attente*, *en cours*, *terminé* ou *erreur*.

- **Ranger chaque texte traité** : le texte est déplacé dans `_traités` (ou `_erreurs` en cas d'échec) ; le dossier de dépôt ne contient plus que ce qui reste à lire. Un texte corrigé puis redéposé est relu.
- **Ajouter chaque rendu à « Fusion & Chapitres »** : chaque chapitre lu rejoint la liste de fusion, avec son nom en libellé. Une fois la série terminée, un clic sur **🔗 Fusionner** produit le fichier complet et son chapitrage YouTube.
- **Génération vidéo, avec chapitrage** : déposez une image **du même nom** que le texte (`chapitre-03.png` ou `chapitre-03.jpg` à côté de `chapitre-03.docx`) et le studio monte `chapitre-03.mp4` avec cette image. Les titres du document (style « Titre 1 » de Word, `#` en Markdown) deviennent des **chapitres intégrés** à la vidéo (visibles dans VLC, Plex…), et `chapitre-03-chapitres.txt` contient le chapitrage à coller dans la description YouTube (au moins 3 chapitres d'au moins 10 s, sinon YouTube l'ignore : le journal vous prévient). Format, qualité et sous-titres karaoké suivent l'onglet *Vidéo*. Sans image du même nom, pas de vidéo. L'image peut être déposée pendant le rendu audio : elle est cherchée au moment du montage.
- Sans cette case, **Enchaîner automatiquement** (onglet *Vidéo*) produit toujours une vidéo par chapitre, avec l'image choisie dans l'onglet *Vidéo*.
- **Traduction vers l'anglais** : après la version française, le texte est traduit par un modèle de langue local servi par [Ollama](https://ollama.com), puis lu **en anglais avec la même voix**. Vous obtenez `chapitre-03-en.md` (le texte traduit, à relire), `chapitre-03-en.wav`, `.mp3`, `.srt`… et `chapitre-03-en.mp4` si la génération vidéo est cochée. Les titres restent des chapitres et les balises `[Nom]` sont conservées.
  - Ollama doit être lancé, avec le modèle indiqué installé (`ollama pull qwen3.8:27b`). Le bouton **Tester** le vérifie.
  - Avec un Ollama sur la même machine, le studio **libère la mémoire vidéo** avant la traduction et demande à Ollama de libérer la sienne après : un modèle de 27 milliards de paramètres ne tient pas à côté de VoxCPM2 sur une carte de 16 Go. Le modèle vocal est rechargé pour la lecture anglaise (environ une minute).
  - Si la traduction échoue (Ollama éteint, modèle absent), la version française est livrée quand même ; la colonne *Détail* signale l'étape manquante.
  - La voix clonée garde le timbre de l'extrait de référence, et peut garder une pointe d'accent français. Pour un accent anglais naturel, utilisez une voix de référence anglaise.
- Une erreur sur un texte n'arrête pas la série : elle est notée, et le texte suivant démarre.
- **⏹ Arrêter** (barre du bas) interrompt l'étape en cours (rendu, montage ou traduction) et suspend la surveillance. Le texte interrompu sera repris depuis le début à la reprise.

La surveillance continue tant qu'elle n'est pas suspendue : vous pouvez déposer de nouveaux chapitres au fil de l'écriture.

### Onglet « Système »

| Réglage | Explication |
|---|---|
| **Identifiant du modèle** | `openbmb/VoxCPM2` par défaut. |
| **Cartes, instances, pas, compilation** | Voir la [section 6](#6-régler-la-vitesse-selon-votre-carte-graphique). |
| **Device** | `auto` choisit la carte graphique si elle est disponible. |
| **Token Hugging Face** | Inutile pour VoxCPM2, qui est public. |
| **🔍 Vérifier l'environnement** | Affiche les versions installées et la carte graphique détectée. |
| **💾 Sauver / 📁 Charger config** | Enregistre tous vos réglages dans un fichier, pour passer d'un projet à l'autre. |

Vos réglages sont aussi enregistrés automatiquement à la fermeture, dans `voxcpm_studio_config.json`.

---

## 5. Pendant le rendu : lire le journal

Le panneau **Journal** affiche en direct ce que fait l'application.

| Message | Signification |
|---|---|
| `Accélération du sous-modèle : CUDA Graph (contrôlé, 100 % de concordance)` | L'accélération maximale est active. |
| `Accélération du sous-modèle : boucle directe (…)` | L'accélération maximale n'a pas pu être activée sur votre carte. Le rendu fonctionne quand même, mais plus lentement. La raison est indiquée entre parenthèses. |
| `[  54/346] (117 car.) ¶ : …` | Le morceau 54 sur 346 est en cours. Le symbole ¶ signale une fin de paragraphe. Les numéros n'apparaissent pas dans l'ordre, c'est normal : les morceaux sont répartis entre les cartes, les plus longs d'abord. |
| `⏱ 32 phrases en 9.8 s` | La vitesse de chaque série de lots. |
| `💾 VRAM utilisée : 11.8 Go` | La mémoire de la carte graphique occupée. |
| `⚡ cuda:0 : 180 phrases, 3.2 s d'audio par seconde` | La vitesse de chaque instance du moteur, en fin de génération. |
| `[  12/346] … [Marie] : …` | Ce morceau est lu avec la voix de Marie. |
| `🔎 Contrôle qualité : 346 phrases écoutées, 4 à reprendre` | Whisper a trouvé 4 phrases différentes du texte : elles vont être régénérées. |
| `⚠ 1 phrase(s) encore douteuse(s) : n° 87` | Même après deux nouvelles tentatives, cette phrase reste différente du texte. Écoutez-la : souvent, c'est seulement un nom propre que Whisper a mal compris. |
| `🧩 Morceaux conservés pour correction` | Le dossier qui permettra de corriger des phrases plus tard. |
| `⚠ Phrase anormalement longue` | Le modèle a peut-être « bouclé » sur cette phrase. Écoutez ce passage et corrigez-le si besoin. |

Le rendu terminé, l'application indique la durée de l'audio et le temps de calcul.

---

## 6. Régler la vitesse selon votre carte graphique

VoxCPM2 génère une phrase à la fois. Le studio va plus vite de trois façons, réglables dans l'onglet **Système** (ou en tête du fichier `voxcpm_studio.py`) :

| Réglage | Effet | Par défaut |
|---|---|---|
| **Compiler le modèle** (`COMPILATION`) | Le modèle est compilé pour votre carte (torch.compile et CUDA Graphs). C'est le gain le plus important. La première fois, le préchauffage dure 1 à 3 minutes par instance ; ensuite, quelques secondes. Si la compilation échoue, le studio repart tout seul sans elle et le signale dans le journal. | activé |
| **Cartes graphiques** (`CARTES`) | `auto` utilise toutes les cartes NVIDIA qui ont au moins 7 Go libres : les phrases sont réparties entre elles. Avec deux cartes, comptez près de deux fois plus vite. | `auto` |
| **Instances par carte** (`INSTANCES_PAR_CARTE`) | Plusieurs copies du modèle sur une même carte (environ 6 Go chacune) occupent ses temps morts. Le gain dépend de la carte : mesurez-le. | 1 |
| **Pas de diffusion** (`PAS_DIFFUSION`) | Nombre d'étapes de calcul de chaque fragment de son. 10 est la qualité de référence ; 6 à 8 vont plus vite, avec une perte à vérifier à l'écoute. | 10 |

`TAILLE_LOT` ne fixe plus la mémoire utilisée : c'est seulement le nombre de phrases confiées d'un coup au moteur, qui les répartit entre les instances. 16 convient dans tous les cas.

**Pour mesurer sur votre machine**, fermez l'application et double-cliquez sur `diagnostic_vitesse.bat`. Il compare, sur le même texte et avec votre voix si vous en indiquez une :

- avec et sans compilation ;
- 1 ou 2 instances par carte ;
- toutes les cartes ou la première seule ;
- 10 et 6 pas de diffusion.

À la fin, un résumé donne la vitesse de chaque réglage (secondes d'audio produites par seconde de calcul) et le réglage le plus rapide à reporter dans l'onglet Système.

---

## 7. Bien préparer son texte

- **Les titres** mis en forme avec les styles de Word (*Titre 1*, *Titre 2*…) ou les `#` du Markdown reçoivent automatiquement un point final : ils ne sont plus lus d'un trait avec la phrase suivante. Pour un livre audio, ce sont aussi eux qui définissent les chapitres.
- **Les intertitres en simple texte** (sans style de titre) doivent se terminer par un point.
- **Les dialogues** : commencez chaque réplique par `[Nom]` pour la faire lire par une autre voix (voir l'onglet *Personnages*).
- **Les nombres** sont écrits automatiquement en toutes lettres, jusqu'à 999 999. Au-delà, mieux vaut les écrire vous-même.
- **Les abréviations** (M., Dr, etc.) sont lues telles quelles : écrivez-les en entier.
- **Les sigles** sont lus comme des mots s'ils sont prononçables. Sinon, écrivez-les avec des points (`S.N.C.F.`) ou en toutes lettres.
- Le **Markdown** (titres, gras, listes, liens) et les **emojis** sont retirés automatiquement.
- Utilisez **Aperçu du découpage** pour vérifier le résultat avant de lancer un long rendu.

---

## 8. Problèmes courants

| Symptôme | Cause probable | Solution |
|---|---|---|
| Message `Badcase detected, retrying…` | VoxCPM2 a produit une phrase anormalement longue et la refait de lui-même. | **À ignorer**, sauf s'il revient sur chaque phrase. |
| `compilation impossible … rechargement sans compilation` | triton-windows absent ou incompatible. | Le studio fonctionne, plus lentement. Relancez `installer.bat` ; sinon décochez *Compiler le modèle*. |
| `GPU : AUCUN` à l'installation, ou rendu extrêmement lent | Pas de carte NVIDIA, ou pilote trop ancien. | Mettez à jour le pilote NVIDIA (GeForce Experience ou nvidia.com), puis relancez `installer.bat`. |
| Le premier rendu reste longtemps sur « Chargement du modèle » | Le modèle (5 Go) est en cours de téléchargement, ou la compilation se fait (1 à 3 min la première fois). | Patientez. Ça n'arrive qu'une seule fois. |
| `⚠ VRAM pleine` | Trop d'instances par carte, ou un autre programme occupe la carte. | Revenez à 1 instance par carte, fermez ComfyUI ou Ollama. |
| Le rendu ralentit fortement en cours de route | Une autre application utilise la carte graphique (jeu, montage vidéo, autre IA). | Fermez-la pendant le rendu. |
| Pas de MP3 ni de vidéo | ffmpeg est introuvable. | Onglet **Export MP3** → **🔍 Détecter ffmpeg**, ou relancez `installer.bat`. |
| La voix ne ressemble pas assez | Référence bruitée, trop courte, ou transcription inexacte. | Voir la [section 3](#3-préparer-une-bonne-voix-de-référence). |
| Une phrase est répétée, étirée ou coupée | Le modèle a « bouclé » : ça arrive rarement, c'est dû au tirage aléatoire. | Relancez le rendu. Si le problème revient, reformulez ou découpez la phrase. |
| Le premier contrôle qualité ou la première transcription reste longtemps sur « Chargement de Whisper » | Whisper (1,6 Go) est en cours de téléchargement. | Patientez. Ça n'arrive qu'une seule fois. |
| Le contrôle qualité signale des phrases qui sonnent bien | Whisper a mal compris un nom propre, un mot étranger ou un terme rare. | Écoutez la phrase. Si elle est correcte, ignorez l'alerte. |
| Pas de chapitres dans le M4B | Le document n'utilise pas de styles de titre. | Dans Word, appliquez le style *Titre 1* aux titres de chapitre. En Markdown, faites-les commencer par `# `. |
| Une réplique `[Marie]` est lue avec la voix principale | `Marie.wav` est introuvable dans le dossier des voix. | Vérifiez le nom du fichier avec **Aperçu du découpage** (les majuscules ne comptent pas). |
| La création de voix reste longtemps sur « Chargement du modèle » | Le moteur n'était pas encore chargé : c'est le même que pour la lecture. | Patientez (1 à 3 min la première fois). |
| La voix créée ne correspond pas à la description | Le tirage est aléatoire, et la description trop vague. | Demandez 3 ou 4 propositions, précisez l'âge, le timbre et le débit, écrivez la description en anglais. |
| Le karaoké est décalé de quelques mots sur un passage | Whisper n'a pas pu horodater ce passage : les mots y sont répartis selon leur longueur. | Le journal l'indique. Régénérez la phrase (**✎ Corriger des phrases…**) : son horodatage est refait. |
| Les sous-titres incrustés n'apparaissent pas | La version de ffmpeg n'inclut pas libass. | Installez la version de Gyan (`winget install --id=Gyan.FFmpeg -e`), qui l'inclut. |
| Un texte du dépôt n'est jamais lu | Il est encore ouvert dans Word, ou son extension n'est pas `.docx`, `.md` ou `.txt`. | Fermez-le dans Word. Les fichiers temporaires `~$…` sont ignorés volontairement. |
| `lancer_studio.bat` affiche « L'environnement n'est pas installé » | `installer.bat` n'a pas été lancé, ou n'a pas abouti. | Lancez ou relancez `installer.bat`. |

---

## 9. Questions fréquentes

**Faut-il Internet pour s'en servir ?**
Seulement pour l'installation et le premier téléchargement du modèle. Ensuite, tout fonctionne hors ligne, et rien n'est envoyé sur Internet.

**Quelles langues sont prises en charge ?**
Français, anglais, chinois, espagnol, allemand, italien, japonais, coréen, portugais et russe. Le nettoyage automatique des nombres est prévu pour le français.

**Est-ce que ça fonctionne sur Mac ou Linux ?**
L'application est conçue et testée pour Windows. Le code Python peut fonctionner sous Linux avec une carte NVIDIA, mais les scripts d'installation `.bat` sont propres à Windows.

**Puis-je vendre les livres audio produits ?**
La licence Apache 2.0 de l'application et du modèle VoxCPM2 le permet. En revanche, vous devez avoir le **droit d'utiliser la voix** et le **droit d'exploiter le texte** : une œuvre du domaine public, la vôtre, ou une œuvre pour laquelle vous avez une autorisation.

**Comment publier mes modifications du code sur GitHub ?**
Double-cliquez sur `publier_github.bat`. La première fois, il installe GitHub CLI si besoin, vous fait valider la connexion à GitHub dans le navigateur, puis **crée le dépôt `voxcpm-studio` tout seul** s'il n'existe pas. Il installe git si besoin, raccorde le dossier au dépôt GitHub (même s'il vient d'un ZIP), affiche la liste des fichiers modifiés, demande confirmation et un message, puis envoie le tout. La première fois, une fenêtre de connexion à GitHub s'ouvre. Les voix, les rendus, l'environnement `voxcpm_env` et votre configuration (qui peut contenir votre jeton Hugging Face) ne sont jamais envoyés : ils sont exclus par `.gitignore`, et le script s'arrête s'il en détecte un.

**Pourquoi deux rendus du même texte ne sont-ils pas identiques ?**
Le modèle introduit volontairement un peu de hasard pour que la voix sonne naturelle. Chaque rendu est donc légèrement différent.
