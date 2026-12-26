<div align="center">

# 🎙️ VoxCPM2 Voice Studio

**Transformez vos textes en livres audio, avec la voix de votre choix, sur votre propre ordinateur — avec le moteur VoxCPM2.**

[![Licence Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-blue.svg)](LICENSE)
![Windows 10/11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?logo=windows&logoColor=white)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![GPU NVIDIA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)
![Langue : français](https://img.shields.io/badge/interface-fran%C3%A7ais-lightgrey)

**Audio 48 kHz** · **Plusieurs cartes graphiques** · **100 % local** · **Installation en un double-clic**

</div>

VoxCPM2 Voice Studio est la jumelle de [Qwen3-TTS Voice Studio](https://github.com/dfavre69-coder/qwen-tts-studio) : **mêmes fonctions, même interface**, mais avec [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB, 2 milliards de paramètres, licence Apache 2.0) comme moteur de synthèse vocale. Elle sert d'abord à **comparer les deux moteurs** sur vos propres textes et votre propre voix.

Ce que VoxCPM2 apporte en plus :

- 🔊 **Audio en 48 kHz**, contre 24 kHz pour Qwen3-TTS.
- 🎭 **Ton réglable sur une voix clonée** : « Chaleureux, conteur, un peu plus lent » garde le timbre de la voix et change seulement l'interprétation. Avec Qwen3-TTS, ce champ est sans effet.
- ✨ **Création de voix par description avec le même modèle** : il n'y a pas de second modèle à télécharger.
- ⚡ **Plusieurs cartes graphiques à la fois** : les phrases sont réparties entre elles (par exemple une RTX 5080 et une RTX 3060).

> ⚠️ **Ne clonez une voix qu'avec l'accord de la personne.** Imiter la voix de quelqu'un sans son consentement peut être illégal (droit à l'image et à la voix, usurpation d'identité) et nuire à cette personne.

---

## Ce que fait l'application

Exactement ce que fait Qwen3-TTS Voice Studio :

- 🎙️ **Clonage vocal** à partir d'un extrait de 10 à 30 secondes, transcrit automatiquement par Whisper si besoin.
- ⭐ **Voix par défaut** choisie dans un menu parmi les voix du dossier des voix, avec sa transcription.
- 🎭 **Dialogues à plusieurs voix** : un paragraphe qui commence par `[Marie]` est lu avec la voix de Marie.
- ✨ **Création de voix par description**, enregistrée dans le dossier des voix et utilisable aussitôt avec sa balise `[Nom]`.
- 📄 **Lecture de documents** `.docx`, `.md` et `.txt`, avec nettoyage automatique (Markdown, emojis, nombres et chiffres romains en toutes lettres).
- 🎚️ **Exports** WAV et MP3.
- 🎬 **Vidéo** : une image fixe et la piste audio deviennent une vidéo MP4 prête pour YouTube.
- 🔎 **Contrôle qualité** : Whisper réécoute chaque phrase et fait refaire celles qui ne correspondent pas au texte.
- 📖 **Livre audio M4B** chapitré, avec couverture, titre et auteur.
- 💬 **Sous-titres** `.srt`, **karaoké** `.ass` mot à mot, et **correction** de quelques phrases sans tout relancer.
- 📥 **Dossier de dépôt** pour lire une série de chapitres, avec en option une vidéo par chapitre et une version anglaise traduite en local par Ollama.
- 📚 **Fusion et chapitres** : assemblage de plusieurs fichiers audio avec chapitrage YouTube automatique.

## Comment il va plus vite

La bibliothèque officielle de VoxCPM2 génère une phrase à la fois et ré-analyse la voix de référence à chaque phrase. Le moteur du studio (`moteur_voxcpm.py`) :

1. **compile le modèle** (torch.compile et CUDA Graphs, grâce à triton-windows). La boucle de génération ne paie plus le lancement de chaque calcul sur la carte. En cas d'échec, il repart tout seul sans compilation ;
2. **analyse chaque voix une seule fois** par instance du modèle, au lieu d'une fois par phrase ;
3. **répartit les phrases entre toutes les cartes graphiques**, les plus longues d'abord, et peut faire tourner plusieurs instances par carte ;
4. **ne charge pas le débruiteur** (environ 1 Go) et coupe la barre de progression interne, recalculée à chaque fragment de son.

`diagnostic_vitesse.bat` mesure chaque réglage sur votre machine et indique le plus rapide.

## Ce qu'il vous faut

| | Minimum | Conseillé |
|---|---|---|
| Système | Windows 10 ou 11, 64 bits | |
| Carte graphique | NVIDIA, 8 Go de mémoire vidéo | NVIDIA, 16 Go, ou deux cartes |
| Pilote | NVIDIA 570 ou plus récent (CUDA 12.8, requis pour les RTX 50xx) | |
| Espace disque | 15 Go (17 Go avec Whisper) | |
| Connexion Internet | pour l'installation et le premier téléchargement du modèle | |

## Installation en 3 étapes

1. **Téléchargez** ce dépôt (bouton vert *Code* → *Download ZIP*) et décompressez-le dans un dossier simple, par exemple `C:\github\voxcpm-studio`. Il s'installe à côté de Qwen3-TTS Voice Studio, sans le toucher.
2. **Double-cliquez sur `installer.bat`**. Il installe Python 3.12 si besoin, crée l'environnement `voxcpm_env`, PyTorch, VoxCPM2 et triton-windows, vérifie ffmpeg et propose de télécharger le modèle (environ 5 Go).
3. **Double-cliquez sur `lancer_studio.bat`**.

Le détail se trouve dans le **[guide d'utilisation](docs/GUIDE.md)**. Le dossier des voix, les réglages et les textes sont les mêmes que dans Qwen3-TTS Voice Studio : vous pouvez pointer vers le même dossier `voix`.

## Comparer avec Qwen3-TTS

1. Fermez les deux studios, puis lancez `diagnostic_vitesse.bat` en lui donnant votre voix de référence et sa transcription. Il indique la vitesse et le réglage conseillé.
2. Dans chaque studio, lisez le **même texte** (un chapitre de 5 à 10 minutes) avec la **même voix**, le contrôle qualité activé.
3. Comparez à l'écoute : naturel, prononciation des noms propres, régularité sur la durée. Comparez aussi les phrases signalées « douteuses » par Whisper et le temps de calcul affiché en fin de rendu.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `voxcpm_studio.py` | l'application |
| `moteur_voxcpm.py` | le moteur VoxCPM2 optimisé : compilation, voix analysées une fois, plusieurs cartes |
| `installer.bat` | installation complète |
| `lancer_studio.bat` | lancement de l'application |
| `diagnostic_vitesse.bat` / `.py` | mesure de la vitesse selon les réglages, extraits audio à comparer |
| `publier_github.bat` | publication sur GitHub : installe GitHub CLI si besoin et crée le dépôt automatiquement la première fois |
| `requirements*.txt` | paquets Python |
| `docs/GUIDE.md` | guide d'utilisation |

## Licence

Copyright 2026 Denis Favre. Distribué sous **licence Apache 2.0** : voir [LICENSE](LICENSE) et [NOTICE](NOTICE).

VoxCPM2 (code et modèle) est publié par OpenBMB sous licence Apache 2.0. Il n'est pas inclus dans ce dépôt : il est téléchargé à l'installation.
