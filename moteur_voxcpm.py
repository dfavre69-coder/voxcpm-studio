# -*- coding: utf-8 -*-
"""
================================================================================
  MOTEUR VOXCPM2 OPTIMISÉ  —  utilisé par voxcpm_studio.py
================================================================================

  Copyright 2026 Denis Favre
  SPDX-License-Identifier: Apache-2.0

  VoxCPM2 génère une phrase à la fois (pas de lots dans la bibliothèque
  officielle). Pour aller plus vite, ce moteur :

    1. Compile le modèle (torch.compile, mode « reduce-overhead » = CUDA
       Graphs) : la boucle autorégressive ne paie plus le coût de lancement
       de chaque noyau GPU. Si la compilation échoue (Triton absent…), le
       moteur le détecte au préchauffage et repart sans compilation.
    2. Calcule l'empreinte de chaque voix UNE SEULE FOIS par instance (la
       fonction generate() officielle ré-encode la voix de référence à
       chaque phrase).
    3. Fait tourner plusieurs instances en parallèle : une par carte
       graphique (ex. RTX 5080 + RTX 3060 sur l'OMEN), et au besoin
       plusieurs par carte, chacune sur son propre flux CUDA. Les phrases
       d'un lot sont réparties entre elles, les plus longues d'abord.
    4. Ne charge pas le débruiteur (ZipEnhancer, ~1 Go) et coupe la barre
       de progression tqdm de chaque pas de génération.

  Interface identique à celle de Qwen3TTSModel utilisée par le studio :
      create_voice_clone_prompt(ref_audio, ref_text, x_vector_only_mode)
      generate_voice_clone(text=[...], language, voice_clone_prompt=[...])
      generate_voice_design(text=[...], instruct=[...], language)
  Chaque instance vit dans SON thread (les CUDA Graphs doivent être rejoués
  par le thread qui les a enregistrés, et le cache KV du modèle n'est pas
  partageable).
================================================================================
"""

import os
import sys
import time
import queue
import threading

os.environ.setdefault("TQDM_DISABLE", "1")          # une barre par pas de 80 ms : trop coûteux

VRAM_MIN_CARTE_GO = 7.0        # carte retenue si elle a au moins cette mémoire libre
VRAM_PAR_INSTANCE_GO = 6.0     # estimation, pour plusieurs instances sur une même carte
PHRASE_PRECHAUFFAGE = "Bonjour, ceci est un essai de préchauffage du moteur."


class VoixRef:
    """Voix clonée : fichier de référence (+ sa transcription si connue)."""

    def __init__(self, audio, texte=None):
        self.audio = os.path.abspath(audio)
        self.texte = (texte or "").strip() or None
        try:
            self.cle = (self.audio, os.path.getmtime(self.audio), self.texte)
        except OSError:
            self.cle = (self.audio, 0, self.texte)

    def __repr__(self):
        return f"VoixRef({os.path.basename(self.audio)}, transcription={'oui' if self.texte else 'non'})"


class _Travail:
    __slots__ = ("texte", "voix", "consigne", "fini", "resultat", "erreur", "instance")

    def __init__(self, texte, voix=None, consigne=None):
        self.texte, self.voix, self.consigne = texte, voix, consigne
        self.fini = threading.Event()
        self.resultat = self.erreur = self.instance = None


class _Instance(threading.Thread):
    """Un modèle VoxCPM2 sur une carte, servi par un thread dédié."""

    _verrou_compilation = threading.Lock()      # Dynamo n'aime pas compiler à deux en même temps

    def __init__(self, moteur, carte, numero):
        super().__init__(daemon=True, name=f"voxcpm-{carte}-{numero}")
        self.moteur, self.carte, self.numero = moteur, carte, numero
        self.nom = f"cuda:{carte}" + (f"#{numero + 1}" if numero else "") if carte is not None else "cpu"
        self.pret = threading.Event()
        self.erreur = None
        self.compile = False
        self.modele = None
        self.voix = {}
        self.phrases = 0
        self.secondes_audio = 0.0
        self.secondes_calcul = 0.0

    # -- chargement --------------------------------------------------------------
    def _charger(self, compiler):
        import torch
        from voxcpm import VoxCPM
        m = self.moteur
        if self.carte is not None:
            torch.cuda.set_device(self.carte)        # "cuda" désigne désormais CETTE carte, pour ce thread
        vox = VoxCPM.from_pretrained(m.model_id, load_denoiser=False, optimize=compiler,
                                     device="cuda" if self.carte is not None else "cpu")
        self.modele = vox.tts_model
        self.voix = {}

    def _prechauffer(self):
        t = time.time()
        self._generer(PHRASE_PRECHAUFFAGE, None, None)
        self._generer(PHRASE_PRECHAUFFAGE, None, None)       # 2e passage : graphes CUDA enregistrés
        return time.time() - t

    def run(self):
        import torch
        m = self.moteur
        flux = None
        try:
            with self._verrou_compilation:
                self._charger(m.compiler)
                if self.carte is not None and m.instances_par_carte > 1:
                    flux = torch.cuda.Stream()
                try:
                    with torch.cuda.stream(flux) if flux is not None else _rien():
                        duree = self._prechauffer()
                    self.compile = m.compiler and self.carte is not None
                except Exception as e:  # noqa: BLE001
                    if not m.compiler:
                        raise
                    m.journal(f"   ⚠ {self.nom} : compilation impossible ({str(e).splitlines()[0][:160]}) "
                              "— rechargement sans compilation.")
                    self.modele = None
                    torch.cuda.empty_cache()
                    self._charger(False)
                    with torch.cuda.stream(flux) if flux is not None else _rien():
                        duree = self._prechauffer()
            m.journal(f"   ✓ Instance {self.nom} prête ({'compilée' if self.compile else 'non compilée'}, "
                      f"préchauffage {duree:.0f} s).")
        except Exception as e:  # noqa: BLE001
            self.erreur = e
            self.pret.set()
            return
        self.pret.set()

        while True:
            travail = m._file.get()
            if travail is None:                 # arrêt demandé
                m._file.put(None)               # pour les autres instances
                break
            try:
                t0 = time.time()
                with torch.cuda.stream(flux) if flux is not None else _rien():
                    wav = self._generer(travail.texte, travail.voix, travail.consigne)
                dt = time.time() - t0
                self.phrases += 1
                self.secondes_calcul += dt
                self.secondes_audio += len(wav) / m.sample_rate
                travail.resultat, travail.instance = wav, self.nom
            except Exception as e:  # noqa: BLE001
                travail.erreur = e
            finally:
                travail.fini.set()
        self.modele = None
        self.voix = {}
        if self.carte is not None:
            torch.cuda.empty_cache()

    # -- génération ---------------------------------------------------------------
    def _empreinte(self, voix, consigne=None):
        if voix is None:
            return None
        # Avec une consigne de ton : clonage « contrôlable » (référence seule),
        # sinon la continuation de l'extrait imposerait son propre ton.
        cle = voix.cle + (("controle",) if consigne else ())
        cache = self.voix.get(cle)
        if cache is None:
            if voix.texte and not consigne:
                # « Clonage ultime » : continuation + référence (le plus fidèle)
                cache = self.modele.build_prompt_cache(prompt_text=voix.texte, prompt_wav_path=voix.audio,
                                                       reference_wav_path=voix.audio)
            else:
                cache = self.modele.build_prompt_cache(reference_wav_path=voix.audio)
            self.voix[cle] = cache
        return cache

    def _generer(self, texte, voix, consigne):
        import torch
        from voxcpm.model.utils import next_and_close
        m = self.moteur
        cible = f"({consigne}){texte}" if consigne else texte
        with torch.inference_mode():
            res = self.modele._generate_with_prompt_cache(
                target_text=cible, prompt_cache=self._empreinte(voix, consigne),
                min_len=2, max_len=m.max_len, inference_timesteps=m.pas, cfg_value=m.cfg,
                retry_badcase=True, retry_badcase_max_times=m.reessais,
                retry_badcase_ratio_threshold=6.0, streaming=False)
            wav, _, _ = next_and_close(res)
        return wav.squeeze(0).float().cpu().numpy()


class _rien:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class MoteurVoxCPM:
    """Pool d'instances VoxCPM2, avec l'interface de Qwen3TTSModel."""

    def __init__(self, model_id="openbmb/VoxCPM2", cartes="auto", instances_par_carte=1,
                 compiler=True, pas=10, cfg=2.0, max_len=4096, reessais=3, journal=print):
        self.model_id = model_id
        self.cartes_demandees = cartes
        self.instances_par_carte = max(1, int(instances_par_carte or 1))
        self.compiler = bool(compiler)
        self.pas = max(4, int(pas or 10))
        self.cfg = float(cfg or 2.0)
        self.max_len = int(max_len)
        self.reessais = max(1, int(reessais or 1))
        self.journal = journal
        self.sample_rate = 48000
        self.instances = []
        self._file = queue.Queue()
        self.cle_config = (model_id, str(cartes), self.instances_par_carte, self.compiler)

    # -- choix des cartes ------------------------------------------------------------
    def _cartes(self):
        import torch
        if not torch.cuda.is_available() or str(self.cartes_demandees).lower() == "cpu":
            return []
        n = torch.cuda.device_count()
        demande = str(self.cartes_demandees or "auto").strip().lower()
        if demande != "auto":
            choix = []
            for x in demande.replace(";", ",").split(","):
                x = x.strip().replace("cuda:", "")
                if x.isdigit() and int(x) < n:
                    choix.append(int(x))
            return sorted(set(choix)) or [0]
        retenues = []
        for i in range(n):
            try:
                libre, total = torch.cuda.mem_get_info(i)
            except Exception:  # noqa: BLE001
                libre = total = torch.cuda.get_device_properties(i).total_memory
            nom = torch.cuda.get_device_name(i)
            if libre / 1e9 >= VRAM_MIN_CARTE_GO:
                retenues.append(i)
            else:
                self.journal(f"   Carte {i} ({nom}) ignorée : {libre / 1e9:.1f} Go libres sur {total / 1e9:.1f}.")
        return retenues or [0]

    def charger(self):
        import torch
        cartes = self._cartes()
        t0 = time.time()
        if not cartes:
            self.journal("Aucune carte NVIDIA utilisable : VoxCPM2 tournera sur le processeur (très lent).")
            self.instances = [_Instance(self, None, 0)]
        else:
            for i in cartes:
                p = torch.cuda.get_device_properties(i)
                self.journal(f"Carte {i} : {torch.cuda.get_device_name(i)} ({p.total_memory / 1e9:.1f} Go)")
            self.instances = [_Instance(self, c, k) for c in cartes for k in range(self.instances_par_carte)]
        self.journal(f"Chargement de {len(self.instances)} instance(s) de {self.model_id}"
                     f"{' avec compilation (la 1re fois : 1 à 3 min par instance)' if self.compiler and cartes else ''}…")
        for inst in self.instances:
            inst.start()
        for inst in self.instances:
            inst.pret.wait()
        ok = [i for i in self.instances if i.erreur is None]
        for inst in self.instances:
            if inst.erreur is not None:
                self.journal(f"   ❌ Instance {inst.nom} inutilisable : {inst.erreur}")
        if not ok:
            raise RuntimeError(f"aucune instance VoxCPM2 n'a pu démarrer ({self.instances[0].erreur})")
        self.instances = ok
        self.journal(f"Moteur VoxCPM2 prêt en {time.time() - t0:.0f} s : "
                     + ", ".join(f"{i.nom}{' (compilée)' if i.compile else ''}" for i in ok) + ".")
        return self

    def liberer(self):
        self._file.put(None)
        for inst in self.instances:
            inst.join(timeout=30)
        self.instances = []
        self._file = queue.Queue()
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def bilan(self):
        lignes = []
        for i in self.instances:
            if i.secondes_calcul:
                lignes.append(f"{i.nom} : {i.phrases} phrases, {i.secondes_audio / i.secondes_calcul:.2f} s "
                              f"d'audio par seconde")
        return lignes

    # -- interface Qwen3TTSModel -------------------------------------------------------
    def create_voice_clone_prompt(self, ref_audio, ref_text=None, x_vector_only_mode=False, **_):
        if not os.path.isfile(ref_audio):
            raise FileNotFoundError(ref_audio)
        return [VoixRef(ref_audio, None if x_vector_only_mode else ref_text)]

    def _executer(self, travaux):
        # Les plus longues d'abord : la dernière phrase servie n'immobilise pas les autres cartes.
        for t in sorted(travaux, key=lambda t: -len(t.texte)):
            self._file.put(t)
        for t in travaux:
            t.fini.wait()
        erreurs = [t.erreur for t in travaux if t.erreur is not None]
        if erreurs and len(erreurs) == len(travaux):
            raise erreurs[0]
        if erreurs:
            raise RuntimeError(f"{len(erreurs)} phrase(s) sur {len(travaux)} en échec : {erreurs[0]}")
        return [t.resultat for t in travaux]

    def generate_voice_clone(self, text, language=None, voice_clone_prompt=None, max_new_tokens=None,
                             instruct=None, **_):
        """instruct : consigne de ton facultative (ex. « Warm, storytelling »)."""
        textes = [text] if isinstance(text, str) else list(text)
        voix = voice_clone_prompt if isinstance(voice_clone_prompt, list) else [voice_clone_prompt] * len(textes)
        consigne = (instruct or "").strip() or None
        return self._executer([_Travail(t, v, consigne) for t, v in zip(textes, voix)]), self.sample_rate

    def generate_voice_design(self, text, instruct, language=None, max_new_tokens=None, **_):
        textes = [text] if isinstance(text, str) else list(text)
        consignes = [instruct] * len(textes) if isinstance(instruct, str) else list(instruct)
        return self._executer([_Travail(t, None, c) for t, c in zip(textes, consignes)]), self.sample_rate
