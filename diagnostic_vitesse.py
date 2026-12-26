# -*- coding: utf-8 -*-
# Copyright 2026 Denis Favre
# SPDX-License-Identifier: Apache-2.0
"""
================================================================================
  DIAGNOSTIC DE VITESSE — VoxCPM2 Voice Studio
================================================================================
  Mesure, sur VOS cartes graphiques et avec le même texte :
      1. le modèle tel quel (sans compilation), première carte
      2. le modèle compilé (torch.compile + CUDA Graphs), première carte
      3. compilé, toutes les cartes (si vous en avez plusieurs)
      4. compilé, 2 instances par carte
      5. le meilleur des réglages ci-dessus, avec 6 pas de diffusion au lieu de 10
  Chaque réglage écrit un extrait dans le dossier « diagnostic » pour
  comparer à l'écoute. Ne modifie rien d'autre.

  LANCEMENT (studio fermé) : diagnostic_vitesse.bat
     ou : voxcpm_env\\Scripts\\python.exe diagnostic_vitesse.py [--voix ma_voix.wav]
          [--transcription "texte exact de l'extrait"] [--phrases 24]

  Durée : 10 à 20 minutes (la compilation prend 1 à 3 min par instance la
  première fois). Copiez le bloc « RÉSUMÉ » final si vous voulez le partager.
================================================================================
"""

import os
import sys
import time
import argparse
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PHRASES = [
    "Il était une fois, dans un petit village de la Dombes, un curé que personne n'attendait.",
    "Le brouillard couvrait les étangs, et l'on n'entendait que le pas lent des chevaux.",
    "Chaque matin, bien avant l'aube, il traversait la place pour ouvrir l'église.",
    "Les habitants le regardaient passer sans un mot, un peu méfiants.",
    "Pourtant, au fil des années, tout allait changer.",
    "On venait de loin pour lui parler, parfois de plusieurs jours de marche.",
    "Il écoutait chacun avec une patience que rien ne semblait pouvoir lasser.",
    "Le soir, épuisé, il ne prenait qu'un peu de pain et quelques pommes de terre froides.",
    "Ses amis s'inquiétaient : comment tenait-il encore debout ?",
    "Il souriait simplement, et répondait qu'il avait encore tant à faire.",
    "La cloche sonnait midi lorsque la diligence s'arrêta devant l'auberge.",
    "Trois voyageurs en descendirent, couverts de poussière et de fatigue.",
]


def lire_args():
    p = argparse.ArgumentParser(description="Mesure la vitesse de VoxCPM2 selon les réglages.")
    p.add_argument("--voix", help="extrait WAV de la voix à cloner (sinon voix créée par le modèle)")
    p.add_argument("--transcription", default="", help="texte exact de l'extrait (clonage le plus fidèle)")
    p.add_argument("--phrases", type=int, default=24, help="nombre de phrases par mesure (24)")
    p.add_argument("--modele", default="openbmb/VoxCPM2")
    return p.parse_args()


def mesurer(nom, args, compiler, cartes, instances, pas, voix_wav, sortie):
    import torch
    import numpy as np
    import soundfile as sf
    from moteur_voxcpm import MoteurVoxCPM
    print(f"\n=== {nom} ===")
    m = MoteurVoxCPM(args.modele, cartes=cartes, instances_par_carte=instances, compiler=compiler,
                     pas=pas, journal=lambda t: print("  " + t))
    try:
        t = time.time()
        m.charger()
        chargement = time.time() - t
        cartes_vues = sorted({i.carte for i in m.instances if i.carte is not None})
        for c in cartes_vues:
            torch.cuda.reset_peak_memory_stats(c)
        textes = [PHRASES[k % len(PHRASES)] for k in range(args.phrases)]
        if voix_wav:
            voix = m.create_voice_clone_prompt(voix_wav, args.transcription or None,
                                               x_vector_only_mode=not args.transcription)[0]
            m.generate_voice_clone(textes[:len(m.instances)], voice_clone_prompt=[voix] * len(m.instances))
            t = time.time()
            wavs, sr = m.generate_voice_clone(textes, voice_clone_prompt=[voix] * len(textes))
        else:
            t = time.time()
            wavs, sr = m.generate_voice_design(textes, instruct="A calm middle-aged male narrator")
        calcul = time.time() - t
        audio = sum(len(w) for w in wavs) / sr
        vram = ", ".join(f"carte {c} : {torch.cuda.max_memory_reserved(c) / 1e9:.1f} Go" for c in cartes_vues)
        compilees = sum(1 for i in m.instances if i.compile)
        sf.write(os.path.join(sortie, f"{nom.split(' ')[0]}.wav"),
                 np.concatenate([w for w in wavs[:3]]), sr, subtype="PCM_16")
        r = {"nom": nom, "vitesse": audio / calcul, "audio": audio, "calcul": calcul, "vram": vram,
             "chargement": chargement, "instances": len(m.instances), "compilees": compilees,
             "cartes": cartes, "inst": instances, "compiler": compiler, "pas": pas}
        print(f"  → {audio:.0f} s d'audio en {calcul:.1f} s : {r['vitesse']:.2f} s d'audio par seconde "
              f"({len(m.instances)} instance(s), {compilees} compilée(s)) — {vram}")
        return r
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ Échec : {str(e).splitlines()[0][:200]}")
        return {"nom": nom, "erreur": str(e).splitlines()[0][:120]}
    finally:
        m.liberer()


def main():
    args = lire_args()
    import torch
    sortie = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagnostic")
    os.makedirs(sortie, exist_ok=True)
    if not torch.cuda.is_available():
        print("Aucune carte NVIDIA disponible : le diagnostic n'a pas de sens sur le processeur.")
        return
    n = torch.cuda.device_count()
    print("Cartes :", ", ".join(f"{i} = {torch.cuda.get_device_name(i)} "
                                f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} Go)" for i in range(n)))
    try:
        import triton
        print("triton-windows :", triton.__version__)
    except ImportError:
        print("triton-windows absent : les mesures « compilé » retomberont sur le modèle tel quel.")
    voix = args.voix if args.voix and os.path.isfile(args.voix) else None
    print("Voix :", voix or "créée par description (aucun extrait fourni)")

    res = [mesurer("1-tel-quel (carte 0)", args, False, "0", 1, 10, voix, sortie),
           mesurer("2-compile (carte 0)", args, True, "0", 1, 10, voix, sortie)]
    if n > 1:
        res.append(mesurer("3-compile (toutes les cartes)", args, True, "auto", 1, 10, voix, sortie))
    res.append(mesurer("4-compile, 2 instances par carte", args, True, "auto" if n > 1 else "0", 2, 10, voix, sortie))
    ok = [r for r in res if "vitesse" in r]
    if ok:
        best = max(ok, key=lambda r: r["vitesse"])
        res.append(mesurer("5-meilleur reglage, 6 pas", args, best["compiler"], best["cartes"],
                           best["inst"], 6, voix, sortie))

    print("\n" + "=" * 78)
    print("  RÉSUMÉ — secondes d'audio produites par seconde de calcul")
    print("=" * 78)
    for r in res:
        if "vitesse" in r:
            print(f"  {r['nom']:<36} {r['vitesse']:>5.2f}   {r['instances']} inst., "
                  f"{r['compilees']} compilée(s)   {r['vram']}")
        else:
            print(f"  {r['nom']:<36}  échec : {r['erreur']}")
    ok10 = [r for r in res if "vitesse" in r and r["pas"] == 10]
    if ok10:
        b = max(ok10, key=lambda r: r["vitesse"])
        print("-" * 78)
        print(f"  Réglage conseillé (qualité de référence) : {b['nom']}")
        print(f"     Onglet Système : Cartes = {b['cartes'] if b['cartes'] != '0' else '0'}, "
              f"Instances par carte = {b['inst']}, Compiler = {'oui' if b['compiler'] else 'non'}, Pas = 10")
        six = [r for r in res if "vitesse" in r and r["pas"] == 6]
        if six:
            print(f"  Avec 6 pas : {six[0]['vitesse']:.2f} (contre {b['vitesse']:.2f}) — comparez à l'écoute "
                  f"5-meilleur.wav et {b['nom'].split(' ')[0]}.wav")
    print(f"  Extraits audio : {sortie}")
    print("=" * 78)


if __name__ == "__main__":
    main()
