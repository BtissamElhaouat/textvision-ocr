# ICDAR 2015 — Challenge 4, Task 4.1

Les données proviennent des deux archives téléchargées manuellement depuis le portail Robust Reading et extraites pour ce projet : `ch4_training_localization_transcription_gt.zip` (344 624 octets) et `Y29tPWRvd25sb2FkcyZhY3Rpb249ZG93bmxvYWQmZmlsZT1jaDRfdHJhaW5pbmdfaW1hZ2VzLnppcA==.zip` (90 667 586 octets). Les fichiers originaux sont conservés sans renommage : `images/img_<id>.jpg` et `annotations/gt_img_<id>.txt`.

- 1 000 images JPG ; 1 000 fichiers texte d’annotations.
- Toutes les images ont été décodées avec OpenCV après extraction.
- Les identifiants 1 à 1000 ont chacun une annotation associée.
- Les régions `###` sont des zones à ignorer selon les annotations.

Consulter les conditions du portail/dataset avant de redistribuer les fichiers. Les archives d’origine restent dans le dossier Téléchargements de l’utilisateur et ne sont pas copiées dans le dépôt.

## Dépôt Git

Les dossiers `images/` et `annotations/` ne sont pas versionnés (voir `.gitignore`). Pour reproduire les évaluations, télécharge les archives `ch4_training_images.zip` et `ch4_training_localization_transcription_gt.zip` de la tâche 4.1 sur le portail Robust Reading (https://rrc.cvc.uab.es/?ch=4, inscription requise), puis extrais-les dans `data/icdar/images/` et `data/icdar/annotations/`. Les listes de réglage, de validation et de test (`*.txt`, `split_*.json`) sont versionnées.
