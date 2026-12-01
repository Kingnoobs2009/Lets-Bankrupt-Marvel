# LET'S BANKRUPT MARVEL

![Animierte Pixelgrafik: Loki-inspirierter Programmierer und Kaffee](../../assets/loki-pixel-motion.svg)

### CinemaRestore AI — Die Pixel schlagen zurück.

**Marvel hat Milliarden. Wir haben Python, Mathematik, KI, Kaffee und absolut keine Geduld.**

[English](../../README.md) · [فارسی](README.fa.md) · **Deutsch** · [Español](README.es.md)

**Repository-Status:** Forschungsvorschau mit zentralen Python-Modulen, Phasenkontrolle, Aufgabenplan und Berichten. Datensätze, Gewichte und das vollständige Archiv fehlen noch.

> Hollywood hat Renderfarmen. Wir haben ein Terminal, verdächtig viel Koffein und ein persönliches Problem mit unscharfen Pixeln.

Sie haben ganze Studios, Tausende Fachleute, Milliardenverträge und Supercomputer. Wir haben Python, Mathematik, KI, Kaffee, eine GPU auf der Intensivstation und Selbstvertrauen ohne jede finanzielle Rückendeckung.

Aus unserer Sicht ein völlig fairer Wettbewerb.

## Neueste Entwicklung — PLVR-Forschungsvorschau

[Robuste Fusion](../../neural/plvr_fusion.py) von bis zu 20 bereits ausgerichteten Beobachtungen und [synthetische Kontrolltests](../../benchmark/motion_inverse_controls.py) hinzugefügt. Fünf lokale Unit-Tests bestanden. [Fortschritt und offene Schritte](../PLVR_PROGRESS.md). Kein Nachweis echter 720p-Details.

**Neuer Schritt:** [Szenenlokale Evidenzauswahl und gekachelte Fusion](../../neural/plvr_evidence.py) mit Entfernung identischer Frames, maximal 20 Beobachtungen und Zuordnung zur ursprünglichen Frame-Nummer. [Fünf neue lokale Tests](../../tests/test_plvr_evidence.py) bestanden; kein Nachweis einer Qualitäts- oder VRAM-Verbesserung.

## Präzise Forschungsziele

Nicht nur die Auflösung vergrößern: belegbare Details bei 2×-Rekonstruktion, zeitliche Stabilität, selektive Restaurierung, nachvollziehbare Unsicherheit und reproduzierbare Vergleiche mit starken Baselines. [Architektur und Abnahmekriterien](../RESEARCH_GOALS.md) (Englisch). Die Animation zeigt ein Forschungsziel, keinen Live-Benchmark.

## Warum dieses Projekt?

Hollywood hat offenbar für alles ein Budget, außer für frühere Filmstarts. Wenn ein Pixel verschwindet, setzt Marvel vermutlich ein Meeting an. Wir schreiben einen weiteren Algorithmus.

Warten ist langweilig. Unscharfe Bilder können mehr Informationen enthalten, als man auf den ersten Blick erkennt. Und interessante Forschung sollte kein Milliardenbudget voraussetzen.

CinemaRestore AI erforscht die Restaurierung beschädigter Videos, einschließlich autorisierter Aufnahmen von Kinoleinwänden. Das erste Ziel ist 360p → 720p: mehr nachvollziehbare Details statt bloß schärferer Bilder. Wir wollen die Videorestaurierung voranbringen; ob daraus eine Revolution wird, entscheiden die Messungen. Der Projektname ist Satire.

## Unsere Philosophie

- Erst rekonstruieren, dann generieren. Das Original bleibt die Beweisgrundlage.
- Einzelbilder sind keine Inseln: Nachbarbilder können zusätzliche Informationen liefern.
- Übereinstimmung mehrerer Modelle ist ein Hinweis, kein Beweis.
- Nur beschädigte Bereiche verändern; verlässliche Geometrie, Farben und Bewegung erhalten.
- Beobachtete, rekonstruierte und geschätzte Details klar unterscheiden.
- Schlägt eine einfache Baseline ein komplexes Modell, wird das Modell überarbeitet.

## Hollywood gegen uns

| Ressourcen | Hollywood | Wir |
|---|---|---|
| Budget | Milliarden | Bitte nicht nach dem Kontostand fragen |
| Infrastruktur | Renderfarmen | Laptop unter Dauerstress |
| Investoren | Großkonzerne | Das Café um die Ecke |
| Geduld | Jahre | Ungefähr null |
| Plan B | Budget erhöhen | Mehr Python-Schleifen |
| Selbstvertrauen | Hoch | Finanziell nicht zu rechtfertigen |

Unsere GPU hat leider kein Stimmrecht.

## Vorgeschlagene Forschungsarchitektur

| Bereich | Ansatz |
|---|---|
| Mehrbildrekonstruktion | Bis zu 20 ausgerichtete Beobachtungen pro Region; robuste Fusion und Analyse von Abweichungen |
| Struktur | Mehrere Kantendetektoren, weicher Konsens, wechselseitige Korrektur |
| Schichten | Geometrie, Farbe, Beleuchtung und Textur getrennt behandeln |
| Referenzbilder | Auswahl und Austausch anhand messbarer Verbesserungen |
| Texturbank | Dasselbe Objekt in derselben Aufnahme bevorzugen; externen Transfer begrenzen |
| Zeitliches Gedächtnis | Bidirektionale Verarbeitung, Verdeckungsmasken, Zurücksetzen und Residuen |
| Generative Modelle | Optional und lokal in unsicheren Regionen |
| Verifikation | Erneute Degradation, Herkunft, Unsicherheit und Rücknahme fehlerhafter Ergebnisse |
| Semantische Hinweise | Lizenzierte Referenzen und öffentliche Beschreibungen als Hypothesen behandeln |

Nicht alle Teile sind implementiert. Das Diagramm steht in der [englischen Fassung](../../README.md#the-research-architecture).

## Wissenschaftliche Inspiration

[Google Multi-frame SR](https://research.google/pubs/handheld-multi-frame-super-resolution/), [BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus), [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR), [VRT](https://github.com/JingyunLiang/VRT), [SeedVR](https://github.com/ByteDance-Seed/SeedVR), [Upscale-A-Video](https://arxiv.org/abs/2312.06640), [EdgeConnect](https://github.com/knazeri/edge-connect), [SRNTT](https://github.com/ZZUTK/SRNTT) und [NVIDIA RTX Video SDK](https://developer.nvidia.com/rtx-video-sdk). Dies ist keine Liste vollständig integrierter Abhängigkeiten.

## Messwerte statt Marketing

Archivstand: 1. Dezember 2026. Detailpilot mit 20 synthetischen Testclips, 120 Frames und nativen 720p-Referenzen; Messung der Luminanz, kein kompletter Kinofilm.

| Verfahren | PSNR ↑ | SSIM ↑ | Hochfrequenzfehler ↓ | Zeitlicher Fehler ↓ |
|---|---:|---:|---:|---:|
| Bicubic | 26.062 | 0.7511 | 8.118 | 12.695 |
| Ausgerichtete Mehrbildfusion | **26.426** | **0.7853** | **7.500** | **11.637** |
| Experimentelle CNN-Fusion | 26.231 | 0.7546 | 8.113 | 12.478 |

Die ausgerichtete Fusion gewann 0,364 dB gegenüber Bicubic. Ein späteres inverses Bewegungsexperiment auf neun Clips lag 0,261 dB hinter dem vorherigen ausgerichteten Verfahren und wurde nicht für den produktiven Pfad akzeptiert. 720p-Ausgabedimensionen sind kein Beweis für tatsächlich wiedergewonnene 720p-Details. PLVR ist noch nicht vollständig integriert.

Im vorhandenen 32-Aufgaben-Plan haben T01–T04 ihre dokumentierten Kriterien erfüllt; T05 ist blockiert, T06 hat die Prüfung nicht bestanden, T07–T32 sind offen.

## Einstieg und Mitarbeit

Öffne den Repository-Ordner in VS Code. Mit Python 3.12 und den Befehlen unter [Getting started](../../README.md#getting-started) lässt sich der synthetische Kontrolltest ausführen. [Aufgabenplan](../../CinemaRestore_Neural_Restoration_Taskbook_FA.md) und [Versuchsbericht](../../README-motion-inverse.fa.md) dokumentieren die archivierten Experimente; für deren vollständige Reproduktion sind weitere Dateien nötig.

Wähle ein Problem, formuliere eine prüfbare Hypothese in einem Issue und führe einen isolierten Versuch durch. Vergleiche mit der stärksten relevanten Baseline auf denselben Testdaten; berichte auch über Fehlschläge, Laufzeit und Speicherverbrauch. Sterne sind willkommen. Belege sind besser.

## Rechte und Unabhängigkeit

Nur eigenes, autorisiertes oder passend lizenziertes Material verwenden. Keine unautorisierten Filmaufnahmen oder geleakten Inhalte hochladen oder verbreiten. Lizenzen externer Modelle, Daten und Codes prüfen. Im bereitgestellten Archiv wurde keine übergeordnete Codelizenz gefunden; vor einer Veröffentlichung als Open Source eine geeignete Lizenz hinzufügen. Keine Zugehörigkeit zu Marvel, Disney oder NVIDIA; der Name ist ein satirischer Scherz.

## Eine Nachricht an Marvel

Ihr habt Milliarden, Tausende Angestellte und ganze Renderfarmen. Wir haben GitHub, Kaffee, eine sterbende GPU und absolut nichts zu verlieren.

Ihr habt die gefährlichste Kombination des Internets unterschätzt: gelangweilte Programmierer, zu viel Freizeit und maßloses Selbstvertrauen.

**Behaltet eure Milliarden. Wir behalten unsere Algorithmen.**

**Wir sehen uns in den Benchmarks. Nicht an der Kinokasse.**

*Liebes Marvel-Team, nichts Persönliches. Euer Veröffentlichungsplan hat nur die falschen Programmierer genervt.*

**Weniger warten. Mehr forschen. Weniger unscharfe Pixel. Hollywood, keine Sorge: Unsere GPU glüht schon.**